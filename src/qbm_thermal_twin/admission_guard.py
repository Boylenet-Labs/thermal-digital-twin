"""Predictive thermal admission and progressive recovery controller.

STRICTLY OFFLINE SIMULATION (pure Python stdlib + the existing 2-node RC thermal model). The
module reads no sensors and writes no actuators: it turns caller-supplied telemetry into
advisory per-host concurrency caps, tagged ``simulation_only = True`` and
``live_actuator_writes = 0``.

Fail-closed rules:

- **Fresh telemetry gate:** missing, non-finite, implausible, stale, future-dated (negative
  age) or out-of-order samples admit zero slots (``HOLD_STALE_TELEMETRY``).
- **Forward-horizon guard:** the exact 2-node RC solution is evaluated over ``horizon_s`` at
  the candidate concurrency. A predicted die peak above ``hard_ceiling_c - safety_margin_c``
  is refused (``DENY_PREDICTED_CEILING``). ``hard_ceiling_c`` can never exceed ``85.0 C``.
- **Progressive recovery:** concurrency rises by one slot at a time, only after ``soak_s`` of
  fresh samples with both die and chassis at or below the re-arm temperatures. A ceiling
  approach or telemetry fault rolls the host back to zero (``COOLDOWN_SHED``).

Model assumptions: package power is ``idle_power_w + slots * per_slot_power_w``; ambient and
the observed fan RPM are held constant (no credit is taken for fans speeding up). A plan only
certifies the configured horizon, so callers must re-plan on every new sample.

All times are seconds on one caller-chosen monotonic clock. Never uses ``assert``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

from .cadence_hysteresis import (
    CALIBRATED_REFERENCE_TWO_NODE_PARAMS,
    MAX_PLAUSIBLE_TEMP_C,
    MIN_PLAUSIBLE_TEMP_C,
)
from .model import TwoNodeParams, analytical_two_node_step
from .safety import (
    HARD_STOP_CEILING_C,
    SIMULATION_LABEL,
    ThermalSafetyError,
    require_finite,
    require_freshness_abort_ceiling,
    require_hard_stop_ceiling,
    require_non_negative,
    require_positive,
    require_rpm,
    tag_simulated,
)

LIVE_ACTUATOR_WRITES: int = 0
MAX_PLAUSIBLE_RPM: float = 30_000.0

# Recovery states.
RECONTAINED: str = "RECONTAINED"
CANARY_1: str = "CANARY_1"
STEP_2: str = "STEP_2"
STEADY: str = "STEADY"
COOLDOWN_SHED: str = "COOLDOWN_SHED"

# Admission verdicts and reason codes.
ADMIT: str = "ADMIT"
ADMIT_ZERO: str = "ADMIT_ZERO"
STEP_UP: str = "STEP_UP"
HOLD_SOAK: str = "HOLD_SOAK"
HOLD_COOLDOWN: str = "HOLD_COOLDOWN"
HOLD_AT_MAX: str = "HOLD_AT_MAX"
HOLD_STALE_TELEMETRY: str = "HOLD_STALE_TELEMETRY"
DENY_PREDICTED_CEILING: str = "DENY_PREDICTED_CEILING"
DENY_OBSERVED_CEILING: str = "DENY_OBSERVED_CEILING"

_TIME_EPS_S: float = 1e-9


def _require_slots(value: int, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ThermalSafetyError(f"{name} must be an int >= {minimum}, got {value!r}")
    return value


def _require_host_id(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ThermalSafetyError("host_id must be a non-empty string")
    return value


def _state_for_slots(slots: int) -> str:
    """Recovery state for a host that has been stepped up to ``slots`` (>= 1)."""
    if slots == 1:
        return CANARY_1
    if slots == 2:
        return STEP_2
    return STEADY


@dataclass(frozen=True)
class AdmissionGuardConfig:
    """Safety envelope and recovery pacing. ``hard_ceiling_c`` cannot exceed ``85.0 C``."""

    hard_ceiling_c: float = HARD_STOP_CEILING_C
    safety_margin_c: float = 5.0
    horizon_s: float = 300.0
    max_telemetry_age_s: float = 90.0
    soak_s: float = 120.0
    rearm_die_c: float = 70.0
    rearm_chassis_c: float = 65.0

    def __post_init__(self) -> None:
        require_hard_stop_ceiling(self.hard_ceiling_c)
        require_positive(self.safety_margin_c, "safety_margin_c")
        require_positive(self.horizon_s, "horizon_s")
        require_freshness_abort_ceiling(self.max_telemetry_age_s)
        require_positive(self.soak_s, "soak_s")
        limit = require_positive(self.admission_limit_c, "admission_limit_c")
        for name, value in (
            ("rearm_die_c", self.rearm_die_c),
            ("rearm_chassis_c", self.rearm_chassis_c),
        ):
            if require_positive(value, name) >= limit:
                raise ThermalSafetyError(f"{name} ({value}) must be below the limit ({limit})")

    @property
    def admission_limit_c(self) -> float:
        """Highest die temperature the guard will admit work against."""
        return self.hard_ceiling_c - self.safety_margin_c


@dataclass(frozen=True)
class HostThermalProfile:
    """Calibrated RC parameters and linear power-per-slot model for one host."""

    host_id: str
    params: TwoNodeParams = CALIBRATED_REFERENCE_TWO_NODE_PARAMS
    idle_power_w: float = 11.5
    per_slot_power_w: float = 5.0
    max_slots: int = 4

    def __post_init__(self) -> None:
        _require_host_id(self.host_id)
        if not isinstance(self.params, TwoNodeParams):
            raise ThermalSafetyError("params must be TwoNodeParams")
        require_non_negative(self.idle_power_w, "idle_power_w")
        require_positive(self.per_slot_power_w, "per_slot_power_w")
        _require_slots(self.max_slots, "max_slots", minimum=1)

    def power_w(self, slots: int) -> float:
        return self.idle_power_w + _require_slots(slots, "slots") * self.per_slot_power_w


@dataclass(frozen=True)
class HostTelemetry:
    """One raw sample. Deliberately unvalidated: the freshness gate judges it fail-closed.

    ``age_s`` is how old the sample is at planning time; negative means clock skew.
    """

    host_id: str
    age_s: float | None
    t_die_c: float | None
    t_chassis_c: float | None
    t_amb_c: float | None
    rpm: float | None


@dataclass(frozen=True)
class HostRecoveryState:
    """Immutable recovery state carried between planning cycles.

    ``changed_at_s`` is when the cap last changed: only samples taken strictly after it can
    count towards the next soak.
    """

    host_id: str
    state: str = RECONTAINED
    slots: int = 0
    soak_started_s: float | None = None
    last_sample_s: float | None = None
    last_now_s: float | None = None
    changed_at_s: float | None = None

    def __post_init__(self) -> None:
        _require_host_id(self.host_id)
        _require_slots(self.slots, "slots")
        if self.slots == 0:
            if self.state not in (RECONTAINED, COOLDOWN_SHED):
                raise ThermalSafetyError(f"state {self.state!r} is inconsistent with 0 slots")
        elif self.state != _state_for_slots(self.slots):
            raise ThermalSafetyError(
                f"state {self.state!r} is inconsistent with {self.slots} slots"
            )
        for name, value in (
            ("soak_started_s", self.soak_started_s),
            ("last_sample_s", self.last_sample_s),
            ("last_now_s", self.last_now_s),
            ("changed_at_s", self.changed_at_s),
        ):
            if value is not None:
                require_finite(value, name)
        if self.soak_started_s is not None and (
            self.last_sample_s is None or self.soak_started_s > self.last_sample_s
        ):
            raise ThermalSafetyError("soak_started_s requires a later or equal last_sample_s")
        if (
            self.changed_at_s is not None
            and self.soak_started_s is not None
            and self.soak_started_s <= self.changed_at_s + _TIME_EPS_S
        ):
            raise ThermalSafetyError(
                "soak_started_s must be strictly greater than changed_at_s"
            )


@dataclass(frozen=True)
class HostAdmissionDecision:
    """Advisory cap for one host plus the evidence behind it.

    ``predicted_peak_die_c`` and ``headroom_c`` describe ``admitted_slots``;
    ``candidate_*`` describe the concurrency that was evaluated (and possibly refused).
    """

    host_id: str
    admission: str
    reason: str
    previous_slots: int
    admitted_slots: int
    max_slots: int
    candidate_slots: int | None
    candidate_peak_die_c: float | None
    predicted_peak_die_c: float | None
    headroom_c: float | None
    rollback_triggers: tuple[str, ...]
    next_state: HostRecoveryState

    def to_dict(self) -> dict[str, Any]:
        doc = asdict(self)
        doc["rollback_triggers"] = list(self.rollback_triggers)
        return doc


@dataclass(frozen=True)
class ProgressiveRecoveryPlan:
    """Deterministic fleet plan, ordered by ``host_id``. Never actuates anything."""

    now_s: float
    config: AdmissionGuardConfig
    decisions: tuple[HostAdmissionDecision, ...]
    simulation_only: bool = True
    live_actuator_writes: int = LIVE_ACTUATOR_WRITES
    live_clearance_granted: bool = False

    def __post_init__(self) -> None:
        require_finite(self.now_s, "now_s")
        if self.simulation_only is not True:
            raise ThermalSafetyError("ProgressiveRecoveryPlan requires simulation_only=True")
        if (
            isinstance(self.live_actuator_writes, bool)
            or not isinstance(self.live_actuator_writes, int)
            or self.live_actuator_writes != LIVE_ACTUATOR_WRITES
        ):
            raise ThermalSafetyError(
                f"ProgressiveRecoveryPlan requires live_actuator_writes == {LIVE_ACTUATOR_WRITES}"
            )
        if self.live_clearance_granted is not False:
            raise ThermalSafetyError(
                "ProgressiveRecoveryPlan requires live_clearance_granted=False"
            )

    def concurrency_caps(self) -> dict[str, int]:
        return {d.host_id: d.admitted_slots for d in self.decisions}

    def next_states(self) -> dict[str, HostRecoveryState]:
        return {d.host_id: d.next_state for d in self.decisions}

    def to_dict(self) -> dict[str, Any]:
        return tag_simulated(
            {
                "schema": "boylenet.qbm1250.predictive_admission_plan.v1",
                "simulation_only": self.simulation_only,
                "live_actuator_writes": self.live_actuator_writes,
                "now_s": self.now_s,
                "admission_limit_c": self.config.admission_limit_c,
                "config": asdict(self.config),
                "hosts": [d.to_dict() for d in self.decisions],
            }
        )


def _segment_peak_c(
    params: TwoNodeParams,
    duration_s: float,
    t_die_c: float,
    t_ch_c: float,
    power_w: float,
    rpm: float,
    t_amb_c: float,
) -> tuple[float, float, float]:
    """Exact ``(peak_die, end_die, end_chassis)`` for constant inputs.

    The die response is a sum of two exponentials, so it has at most one interior stationary
    point; the peak is the largest of both endpoints and that point. No time step to miss it.
    """

    def _at(t_s: float) -> tuple[float, float]:
        return analytical_two_node_step(params, t_s, t_die_c, t_ch_c, power_w, rpm, t_amb_c)

    end_die, end_ch = _at(duration_s)
    peak = max(t_die_c, end_die)

    lam_fast, lam_slow = params.eigenvalues(rpm)
    die_ss, _ = params.steady_state_temps(power_w, rpm, t_amb_c)
    offset = t_die_c - die_ss
    slope = (
        power_w - (t_die_c - t_ch_c) / params.r_dc - (t_die_c - t_amb_c) / params.r_da(rpm)
    ) / params.c_die
    coef_fast = (slope - lam_slow * offset) / (lam_fast - lam_slow)
    coef_slow = offset - coef_fast
    if coef_fast != 0.0:
        ratio = -(coef_slow * lam_slow) / (coef_fast * lam_fast)
        if ratio > 0.0:
            t_star = math.log(ratio) / (lam_fast - lam_slow)
            if 0.0 < t_star < duration_s:
                peak = max(peak, _at(t_star)[0])
    return (
        require_finite(peak, "predicted_peak_die_c"),
        require_finite(end_die, "predicted_die_c"),
        require_finite(end_ch, "predicted_chassis_c"),
    )


def predict_peak_die_c(
    profile: HostThermalProfile,
    *,
    t_die_c: float,
    t_chassis_c: float,
    t_amb_c: float,
    rpm: float,
    slots: int,
    horizon_s: float,
    lead_s: float = 0.0,
    lead_slots: int = 0,
) -> float:
    """Peak die temperature [C] if ``slots`` run for ``horizon_s`` from this sample.

    The sample is first aged by ``lead_s`` under the larger of ``lead_slots`` and ``slots``,
    so work already running since the sample was taken is not ignored.
    """
    die = require_finite(t_die_c, "t_die_c")
    chassis = require_finite(t_chassis_c, "t_chassis_c")
    ambient = require_finite(t_amb_c, "t_amb_c")
    fan = require_rpm(rpm)
    if fan > MAX_PLAUSIBLE_RPM:
        raise ThermalSafetyError(
            f"rpm={fan:.4g} exceeds physically plausible bound {MAX_PLAUSIBLE_RPM:.1f}"
        )
    horizon = require_positive(horizon_s, "horizon_s")
    lead = require_non_negative(lead_s, "lead_s")

    lead_power = profile.power_w(max(slots, _require_slots(lead_slots, "lead_slots")))
    lead_peak, die, chassis = _segment_peak_c(
        profile.params, lead, die, chassis, lead_power, fan, ambient
    )
    peak, _, _ = _segment_peak_c(
        profile.params, horizon, die, chassis, profile.power_w(slots), fan, ambient
    )
    return max(lead_peak, peak)


@dataclass(frozen=True)
class _Sample:
    age_s: float
    t_die_c: float
    t_chassis_c: float
    t_amb_c: float
    rpm: float


def _fresh_sample(
    telemetry: HostTelemetry | None, config: AdmissionGuardConfig
) -> _Sample | None:
    """Return a validated sample, or ``None`` if it must not be trusted."""
    if telemetry is None:
        return None
    raw = (
        telemetry.age_s,
        telemetry.t_die_c,
        telemetry.t_chassis_c,
        telemetry.t_amb_c,
        telemetry.rpm,
    )
    values: list[float] = []
    for value in raw:
        if value is None:
            return None
        try:
            values.append(require_finite(value, "telemetry"))
        except (ThermalSafetyError, OverflowError):
            return None
    sample = _Sample(*values)
    if (
        not 0.0 <= sample.age_s <= config.max_telemetry_age_s
        or not 0.0 < sample.rpm <= MAX_PLAUSIBLE_RPM
    ):
        return None
    for temp in (sample.t_die_c, sample.t_chassis_c, sample.t_amb_c):
        if not MIN_PLAUSIBLE_TEMP_C <= temp <= MAX_PLAUSIBLE_TEMP_C:
            return None
    return sample


def _rollback_triggers(config: AdmissionGuardConfig) -> tuple[str, ...]:
    limit = f"{config.admission_limit_c:g}"
    return (
        f"telemetry missing, non-finite, implausible or rpm not in (0, {MAX_PLAUSIBLE_RPM:g}]",
        f"telemetry age_s < 0 or > {config.max_telemetry_age_s:g}",
        "sample or planning clock moved backwards",
        f"observed t_die_c >= {limit}",
        f"observed t_chassis_c >= {limit}",
        f"predicted_peak_die_c > {limit}",
    )


def _decide_host(
    profile: HostThermalProfile,
    telemetry: HostTelemetry | None,
    state: HostRecoveryState,
    now_s: float,
    config: AdmissionGuardConfig,
) -> HostAdmissionDecision:
    limit = config.admission_limit_c
    current = state.slots
    watermark_now = now_s if state.last_now_s is None else max(now_s, state.last_now_s)

    def _decision(
        slots: int,
        reason: str,
        next_state: HostRecoveryState,
        *,
        candidate: int | None = None,
        candidate_peak: float | None = None,
        peak: float | None = None,
    ) -> HostAdmissionDecision:
        return HostAdmissionDecision(
            host_id=profile.host_id,
            admission=ADMIT if slots > 0 else ADMIT_ZERO,
            reason=reason,
            previous_slots=current,
            admitted_slots=slots,
            max_slots=profile.max_slots,
            candidate_slots=candidate,
            candidate_peak_die_c=candidate_peak,
            predicted_peak_die_c=peak,
            headroom_c=None if peak is None else limit - peak,
            rollback_triggers=_rollback_triggers(config),
            next_state=next_state,
        )

    def _shed(
        reason: str,
        sample_s: float | None,
        *,
        candidate_peak: float | None = None,
    ) -> HostAdmissionDecision:
        return _decision(
            0,
            reason,
            HostRecoveryState(
                profile.host_id,
                COOLDOWN_SHED,
                0,
                last_sample_s=sample_s,
                last_now_s=watermark_now,
                changed_at_s=watermark_now,
            ),
            candidate=current,
            candidate_peak=candidate_peak,
        )

    sample = _fresh_sample(telemetry, config)
    if sample is None or (state.last_now_s is not None and now_s < state.last_now_s):
        return _shed(HOLD_STALE_TELEMETRY, state.last_sample_s)
    sample_s = now_s - sample.age_s
    previous_s = state.last_sample_s
    if previous_s is not None and sample_s < previous_s - _TIME_EPS_S:
        return _shed(HOLD_STALE_TELEMETRY, previous_s)
    if previous_s is not None:
        sample_s = max(sample_s, previous_s)

    def _predict(slots: int) -> float:
        return predict_peak_die_c(
            profile,
            t_die_c=sample.t_die_c,
            t_chassis_c=sample.t_chassis_c,
            t_amb_c=sample.t_amb_c,
            rpm=sample.rpm,
            slots=slots,
            horizon_s=config.horizon_s,
            lead_s=sample.age_s,
            lead_slots=current,
        )

    peak = _predict(current)
    if sample.t_die_c >= limit or sample.t_chassis_c >= limit:
        return _shed(DENY_OBSERVED_CEILING, sample_s, candidate_peak=peak)
    if peak > limit:
        return _shed(DENY_PREDICTED_CEILING, sample_s, candidate_peak=peak)

    cooled = (
        sample.t_die_c <= config.rearm_die_c and sample.t_chassis_c <= config.rearm_chassis_c
    )
    # Soak is measured between sample timestamps, so a frozen collector earns nothing and a
    # blind gap longer than the freshness window restarts it.
    after_change = (
        state.changed_at_s is None or sample_s > state.changed_at_s + _TIME_EPS_S
    )
    soak_start: float | None = None
    if cooled and after_change:
        continuous = (
            previous_s is not None and sample_s - previous_s <= config.max_telemetry_age_s
        )
        prior_soak_valid = state.soak_started_s is not None and (
            state.changed_at_s is None
            or state.soak_started_s > state.changed_at_s + _TIME_EPS_S
        )
        soak_start = state.soak_started_s if (continuous and prior_soak_valid) else None
        if soak_start is None:
            soak_start = sample_s

    def _hold(
        reason: str,
        *,
        soak: float | None,
        candidate: int | None = None,
        candidate_peak: float | None = None,
    ) -> HostAdmissionDecision:
        return _decision(
            current,
            reason,
            HostRecoveryState(
                profile.host_id,
                state.state,
                current,
                soak,
                sample_s,
                watermark_now,
                state.changed_at_s,
            ),
            candidate=candidate,
            candidate_peak=candidate_peak,
            peak=peak,
        )

    if not cooled:
        return _hold(HOLD_COOLDOWN, soak=None)
    if current >= profile.max_slots:
        return _hold(HOLD_AT_MAX, soak=soak_start)
    if soak_start is None or sample_s - soak_start < config.soak_s - _TIME_EPS_S:
        return _hold(HOLD_SOAK, soak=soak_start)

    candidate = current + 1
    candidate_peak = _predict(candidate)
    if candidate_peak > limit:
        return _hold(
            DENY_PREDICTED_CEILING,
            soak=soak_start,
            candidate=candidate,
            candidate_peak=candidate_peak,
        )
    return _decision(
        candidate,
        STEP_UP,
        HostRecoveryState(
            profile.host_id,
            _state_for_slots(candidate),
            candidate,
            last_sample_s=sample_s,
            last_now_s=watermark_now,
            changed_at_s=watermark_now,
        ),
        candidate=candidate,
        candidate_peak=candidate_peak,
        peak=candidate_peak,
    )


def plan_progressive_recovery(
    profiles: Sequence[HostThermalProfile],
    telemetry: Sequence[HostTelemetry],
    *,
    now_s: float,
    states: Sequence[HostRecoveryState] = (),
    config: AdmissionGuardConfig | None = None,
) -> ProgressiveRecoveryPlan:
    """Compute one bounded recovery step (at most ``+1`` slot per host) for a fleet.

    A pure function: feed ``plan.next_states()`` back in on the next cycle. A host with no
    telemetry admits zero; a host with no state starts ``RECONTAINED``. Duplicate or unknown
    host IDs are configuration errors and raise ``ThermalSafetyError``.
    """
    now = require_finite(now_s, "now_s")
    active = config or AdmissionGuardConfig()

    by_host: dict[str, HostThermalProfile] = {}
    for profile in profiles:
        if profile.host_id in by_host:
            raise ThermalSafetyError(f"Duplicate profile for host {profile.host_id!r}")
        by_host[profile.host_id] = profile
    if not by_host:
        raise ThermalSafetyError("At least one HostThermalProfile is required")

    samples: dict[str, HostTelemetry] = {}
    for sample in telemetry:
        if sample.host_id not in by_host or sample.host_id in samples:
            raise ThermalSafetyError(f"Unknown or duplicate telemetry host {sample.host_id!r}")
        samples[sample.host_id] = sample

    previous: dict[str, HostRecoveryState] = {}
    for state in states:
        if state.host_id not in by_host or state.host_id in previous:
            raise ThermalSafetyError(f"Unknown or duplicate state host {state.host_id!r}")
        if state.slots > by_host[state.host_id].max_slots:
            raise ThermalSafetyError(f"State for {state.host_id!r} exceeds max_slots")
        previous[state.host_id] = state

    decisions = tuple(
        _decide_host(
            by_host[host_id],
            samples.get(host_id),
            previous.get(host_id) or HostRecoveryState(host_id),
            now,
            active,
        )
        for host_id in sorted(by_host)
    )
    return ProgressiveRecoveryPlan(now_s=now, config=active, decisions=decisions)


def simulate_progressive_recovery(
    *,
    cycles: int = 20,
    tick_s: float = 60.0,
    config: AdmissionGuardConfig | None = None,
) -> dict[str, Any]:
    """Closed-loop demo on four synthetic hosts, advancing each plant at its admitted cap.

    ``host-a`` is nominal, ``host-b`` has 30% worse thermal resistance, ``host-c`` starts with
    a cool die inside a heat-soaked chassis and ``host-d`` loses telemetry halfway through.
    """
    total = _require_slots(cycles, "cycles", minimum=1)
    tick = require_positive(tick_s, "tick_s")
    active = config or AdmissionGuardConfig()
    ref = CALIBRATED_REFERENCE_TWO_NODE_PARAMS
    degraded = TwoNodeParams(
        c_die=ref.c_die,
        c_ch=ref.c_ch,
        r_dc=ref.r_dc * 1.3,
        r_da_inf=ref.r_da_inf * 1.3,
        r_da_0=ref.r_da_0 * 1.3,
        r_ca_inf=ref.r_ca_inf * 1.3,
        r_ca_0=ref.r_ca_0 * 1.3,
        alpha=ref.alpha,
    )
    profiles = (
        HostThermalProfile("host-a"),
        HostThermalProfile("host-b", params=degraded),
        HostThermalProfile("host-c"),
        HostThermalProfile("host-d"),
    )
    ambient_c, rpm = 24.0, 5600.0
    plant: dict[str, tuple[float, float]] = {
        p.host_id: p.params.steady_state_temps(p.idle_power_w, rpm, ambient_c) for p in profiles
    }
    plant["host-c"] = (45.0, 78.0)

    states: dict[str, HostRecoveryState] = {}
    history: list[dict[str, Any]] = []
    plan: ProgressiveRecoveryPlan | None = None
    for cycle in range(total):
        now = cycle * tick
        telemetry = [
            HostTelemetry(p.host_id, 0.0, *plant[p.host_id], ambient_c, rpm)
            for p in profiles
            if not (p.host_id == "host-d" and cycle >= (total + 1) // 2)
        ]
        plan = plan_progressive_recovery(
            profiles, telemetry, now_s=now, states=tuple(states.values()), config=active
        )
        states = plan.next_states()
        history.append(
            {
                "now_s": now,
                "slots": plan.concurrency_caps(),
                "reasons": {d.host_id: d.reason for d in plan.decisions},
                "t_die_c": {h: round(temps[0], 2) for h, temps in sorted(plant.items())},
            }
        )
        for p in profiles:
            die, chassis = plant[p.host_id]
            plant[p.host_id] = analytical_two_node_step(
                p.params,
                tick,
                die,
                chassis,
                p.power_w(states[p.host_id].slots),
                rpm,
                ambient_c,
            )
    if plan is None:
        raise ThermalSafetyError("Simulation produced no plan")
    return {
        "schema": "boylenet.qbm1250.predictive_admission_sim.v1",
        "simulation_provenance": SIMULATION_LABEL,
        "live_clearance_granted": False,
        "simulation_only": True,
        "live_actuator_writes": LIVE_ACTUATOR_WRITES,
        "cycles": total,
        "tick_s": tick,
        "history": history,
        "final_plan": plan.to_dict(),
    }
