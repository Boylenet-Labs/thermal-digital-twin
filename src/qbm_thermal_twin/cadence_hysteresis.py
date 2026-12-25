"""60 s vs 120 s telemetry cadence and progressive concurrency (24 -> 28 -> 32) thermal
hysteresis simulator.

STRICTLY OFFLINE SIMULATION (pure Python stdlib + existing 2-node RC thermal model):
- Every simulated result carries ``simulation_provenance = "SIMULATED_OFFLINE_NO_LIVE_CLEARANCE"``
  and ``live_clearance_granted = False``.
- The ``240.0 s`` telemetry freshness abort ceiling (``FRESHNESS_ABORT_CEILING_S``) and the
  ``85.0 C`` hardware thermal stop ceiling (``HARD_STOP_CEILING_C``) are immutable and
  enforced fail-closed (never via ``assert``, so ``python3 -O`` preserves every invariant).
- Uses only generic pseudonymized identifiers: compute nodes ``qbm-01``..``qbm-08`` and
  hypervisor rack-inlet probes ``hv-01``..``hv-04``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .model import TwoNodeParams
from .safety import (
    ELECTRICAL_CLEARANCE_STATUS,
    FRESHNESS_ABORT_CEILING_S,
    HARD_STOP_CEILING_C,
    LIVE_MUTATIONS,
    SIMULATION_LABEL,
    ThermalSafetyError,
    require_finite,
    require_freshness_abort_ceiling,
    require_hard_stop_ceiling,
    require_non_negative,
    require_positive,
    require_rpm,
)
from .scenarios import AutoEcFanCurve
from .telemetry import QBM_HOSTS

DEFAULT_COMPUTE_NODES: tuple[str, ...] = QBM_HOSTS
DEFAULT_HYPERVISOR_INLETS: tuple[str, ...] = ("hv-01", "hv-02", "hv-03", "hv-04")
DEFAULT_FAULTY_HV_INLET: str = "hv-01"
DEFAULT_CONCURRENCY_LADDER: tuple[int, ...] = (24, 28, 32)
MIN_PLAUSIBLE_TEMP_C: float = -50.0
MAX_PLAUSIBLE_TEMP_C: float = 300.0
MAX_RK4_SUBSTEP_S: float = 0.25

# Calibrated 2-node RC reference parameters from the bundled QBM1250 snapshot.
CALIBRATED_REFERENCE_TWO_NODE_PARAMS = TwoNodeParams(
    c_die=4.04481,
    c_ch=1002.51895,
    r_dc=0.62162,
    r_da_inf=1.43835,
    r_da_0=0.75048,
    r_ca_inf=9.99265,
    r_ca_0=1.21150,
    alpha=0.96150,
)


def _require_int(value: int, name: str, *, minimum: int = 0) -> int:
    """Validate an integer fail-closed (rejects bool and values below ``minimum``)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ThermalSafetyError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ThermalSafetyError(f"{name} must be >= {minimum}, got {value!r}")
    return value


def _require_non_empty_label(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ThermalSafetyError(f"{name} must be a non-empty string")
    return value


def _require_plausible_temp(value: float, name: str) -> float:
    """Validate that a computed temperature is finite and within physically plausible bounds."""
    val = require_finite(value, name)
    if not (MIN_PLAUSIBLE_TEMP_C <= val <= MAX_PLAUSIBLE_TEMP_C):
        raise ThermalSafetyError(
            f"{name}={val:.4g} C is outside physically plausible bounds "
            f"[{MIN_PLAUSIBLE_TEMP_C:.1f}, {MAX_PLAUSIBLE_TEMP_C:.1f}] C; aborting fail-closed"
        )
    return val


def _node_max_rk4_substep_s(
    params: TwoNodeParams,
    rpm: float,
    fan_mode: str,
    fan_curve: AutoEcFanCurve,
    rpm_scale: float,
) -> float:
    """Return a guaranteed-stable RK4 sub-step [s] bounded by ``min(0.25, tau_min / 8.0)``."""
    rpm_max = max(require_rpm(rpm, "rpm"), params.rpm_min)
    if fan_mode == "auto_ec":
        rpm_max = max(rpm_max, fan_curve.rpm_high * rpm_scale)
    elif fan_mode == "locked_1680":
        rpm_max = max(rpm_max, 1680.0 * rpm_scale)
    elif fan_mode == "locked_4500":
        rpm_max = max(rpm_max, 4500.0 * rpm_scale)
    elif fan_mode == "locked_5600":
        rpm_max = max(rpm_max, 5600.0 * rpm_scale)
    else:
        raise ThermalSafetyError(f"Unsupported fan_mode: {fan_mode!r}")

    tau_fast_s, tau_slow_s = params.time_constants_s(rpm_max)
    tau_min_s = min(tau_fast_s, tau_slow_s)
    if fan_mode == "auto_ec":
        tau_min_s = min(tau_min_s, fan_curve.tau_fan_s)
    return require_positive(min(MAX_RK4_SUBSTEP_S, tau_min_s / 8.0), "sub_dt")


def _pwl3(v0: float, vm: float, v1: float, s: float) -> float:
    """Overshoot-free piecewise-linear interpolation through ``(0, v0), (0.5, vm), (1, v1)``."""
    if s <= 0.5:
        return v0 + (2.0 * s) * (vm - v0)
    return vm + (2.0 * (s - 0.5)) * (v1 - vm)


@dataclass(frozen=True)
class ComputeNodeProfile:
    """Synthetic per-node thermal profile for one compute host in the 8-host fleet."""

    host: str
    ambient_offset_c: float = 0.0
    resistance_scale: float = 1.0
    rpm_scale: float = 1.0
    idle_power_w: float = 11.5

    def __post_init__(self) -> None:
        _require_non_empty_label(self.host, "host")
        require_finite(self.ambient_offset_c, "ambient_offset_c")
        require_positive(self.resistance_scale, "resistance_scale")
        require_positive(self.rpm_scale, "rpm_scale")
        require_non_negative(self.idle_power_w, "idle_power_w")

    def scaled_params(self, base: TwoNodeParams) -> TwoNodeParams:
        """Apply per-node convective/conductive resistance scaling to ``base``."""
        s = self.resistance_scale
        return TwoNodeParams(
            c_die=base.c_die,
            c_ch=base.c_ch,
            r_dc=base.r_dc * s,
            r_da_inf=base.r_da_inf * s,
            r_da_0=base.r_da_0 * s,
            r_ca_inf=base.r_ca_inf * s,
            r_ca_0=base.r_ca_0 * s,
            alpha=base.alpha,
            rpm_ref=base.rpm_ref,
            rpm_min=base.rpm_min,
        )


def default_compute_node_profiles() -> tuple[ComputeNodeProfile, ...]:
    """Deterministic 8-host synthetic fleet (``qbm-01``..``qbm-08``) with mild thermal spread."""
    offsets_c = (-0.4, 0.2, -0.2, 0.6, 1.2, 0.8, 0.0, 0.4)
    r_scales = (0.98, 1.00, 0.99, 1.02, 1.04, 1.02, 0.99, 1.01)
    rpm_scales = (1.01, 1.00, 1.00, 0.99, 0.98, 0.99, 1.00, 0.99)
    return tuple(
        ComputeNodeProfile(
            host=host,
            ambient_offset_c=off,
            resistance_scale=rs,
            rpm_scale=rpms,
            idle_power_w=11.5,
        )
        for host, off, rs, rpms in zip(
            DEFAULT_COMPUTE_NODES, offsets_c, r_scales, rpm_scales, strict=True
        )
    )


@dataclass(frozen=True)
class RackInletReading:
    """Single hypervisor rack-inlet probe reading (``hv-01``..``hv-04``)."""

    sensor_id: str
    temp_c: float
    quarantined: bool = False

    def __post_init__(self) -> None:
        _require_non_empty_label(self.sensor_id, "sensor_id")
        require_finite(self.temp_c, "temp_c")
        if not isinstance(self.quarantined, bool):
            raise ThermalSafetyError("quarantined must be a bool")


def default_rack_inlet_readings() -> tuple[RackInletReading, ...]:
    """Default 4-probe hypervisor rack inlet vector (``hv-01`` faulty probe quarantined)."""
    return (
        RackInletReading(sensor_id="hv-01", temp_c=-3.0, quarantined=True),
        RackInletReading(sensor_id="hv-02", temp_c=23.0, quarantined=False),
        RackInletReading(sensor_id="hv-03", temp_c=25.0, quarantined=False),
        RackInletReading(sensor_id="hv-04", temp_c=26.0, quarantined=False),
    )


def resolve_valid_rack_ambient_c(
    inlets: Sequence[RackInletReading],
    *,
    min_valid_c: float = 5.0,
    max_valid_c: float = 55.0,
) -> tuple[float, tuple[str, ...]]:
    """Compute mean rack intake ambient [C] while quarantining faulty probes fail-closed."""
    if not inlets:
        raise ThermalSafetyError("At least one rack inlet sensor reading is required")
    lo = require_finite(min_valid_c, "min_valid_c")
    hi = require_finite(max_valid_c, "max_valid_c")
    if lo >= hi:
        raise ThermalSafetyError("min_valid_c must be strictly below max_valid_c")

    seen: set[str] = set()
    valid_temps: list[float] = []
    quarantined_ids: list[str] = []
    for probe in inlets:
        if probe.sensor_id in seen:
            raise ThermalSafetyError(f"Duplicate rack inlet sensor_id: {probe.sensor_id!r}")
        seen.add(probe.sensor_id)
        if probe.quarantined:
            quarantined_ids.append(probe.sensor_id)
            continue
        if not (lo <= probe.temp_c <= hi):
            raise ThermalSafetyError(
                f"Unquarantined rack inlet probe {probe.sensor_id!r} reported out-of-range "
                f"temperature {probe.temp_c:.2f} C (valid [{lo:.1f}, {hi:.1f}] C); fail-closed"
            )
        valid_temps.append(probe.temp_c)

    if not valid_temps:
        raise ThermalSafetyError("All rack inlet probes are quarantined; no valid ambient proxy")
    return sum(valid_temps) / len(valid_temps), tuple(quarantined_ids)


@dataclass(frozen=True)
class SlowPollFault:
    """Injected slow-poll or timeout fault on a specific 1-indexed telemetry poll cycle."""

    poll_index: int
    duration_s: float
    timed_out: bool = True
    label: str = "slow_poll_timeout"

    def __post_init__(self) -> None:
        _require_int(self.poll_index, "poll_index", minimum=1)
        require_positive(self.duration_s, "duration_s")
        if not isinstance(self.timed_out, bool):
            raise ThermalSafetyError("timed_out must be a bool")
        _require_non_empty_label(self.label, "label")


def make_back_to_back_slow_poll_faults(
    *,
    start_poll_index: int = 1,
    count: int = 2,
    duration_s: float = 68.0,
    timed_out: bool = True,
    label: str = "slow_poll_68s_timeout",
) -> tuple[SlowPollFault, ...]:
    """Construct ``count`` consecutive slow-poll timeout faults starting at ``start_poll_index``."""
    start = _require_int(start_poll_index, "start_poll_index", minimum=1)
    n = _require_int(count, "count", minimum=0)
    dur = require_positive(duration_s, "duration_s")
    return tuple(
        SlowPollFault(
            poll_index=start + i,
            duration_s=dur,
            timed_out=timed_out,
            label=label,
        )
        for i in range(n)
    )


@dataclass(frozen=True)
class TelemetryCadenceConfig:
    """Periodic fixed-rate telemetry poller and freshness abort guard configuration.

    Scheduling semantics match a standard non-overlapping fixed-rate daemon loop:
        ``next_poll_start = max(prev_poll_start + cadence_s, prev_poll_end)``

    The ``240.0 s`` freshness abort ceiling is immutable (values ``> 240.0 s`` fail closed).
    """

    cadence_s: float
    freshness_abort_s: float = FRESHNESS_ABORT_CEILING_S
    nominal_poll_duration_s: float = 4.0
    collector_outage_start_s: float | None = None
    faults: tuple[SlowPollFault, ...] = ()

    def __post_init__(self) -> None:
        cad = require_positive(self.cadence_s, "cadence_s")
        abort_s = require_freshness_abort_ceiling(self.freshness_abort_s)
        nom = require_positive(self.nominal_poll_duration_s, "nominal_poll_duration_s")
        if nom >= abort_s:
            raise ThermalSafetyError(
                f"nominal_poll_duration_s ({nom}) must be < freshness_abort_s ({abort_s})"
            )
        if cad >= abort_s:
            raise ThermalSafetyError(
                f"cadence_s ({cad}) must be strictly below freshness_abort_s ({abort_s})"
            )
        if self.collector_outage_start_s is not None:
            require_non_negative(self.collector_outage_start_s, "collector_outage_start_s")
        seen_idx: set[int] = set()
        for fault in self.faults:
            if fault.poll_index in seen_idx:
                raise ThermalSafetyError(
                    f"Duplicate SlowPollFault for poll_index={fault.poll_index}"
                )
            seen_idx.add(fault.poll_index)

    def fault_map(self) -> dict[int, SlowPollFault]:
        return {f.poll_index: f for f in self.faults}


def analytical_worst_case_age_s(
    cadence_s: float,
    consecutive_slow_polls: int,
    slow_poll_duration_s: float,
    nominal_poll_duration_s: float = 4.0,
    *,
    all_timed_out: bool = True,
) -> float:
    """Exact closed-form peak telemetry age [s] across ``k`` consecutive slow polls.

    Assumes the previous healthy poll captured its sensor snapshot at ``t = 0`` and the
    fixed-rate non-overlapping loop schedules poll ``i`` at
    ``t_i = max(t_{i-1} + cadence_s, end_{i-1})``.

    - If ``all_timed_out=True``, all ``k`` slow polls fail to commit and poll ``k + 1``
      recovers in ``nominal_poll_duration_s``; peak age is ``end_{k+1}``.
    - If ``all_timed_out=False``, polls ``1..k-1`` time out and poll ``k`` commits late
      at ``end_k``; peak age is ``end_k``.
    """
    cad = require_positive(cadence_s, "cadence_s")
    k = _require_int(consecutive_slow_polls, "consecutive_slow_polls", minimum=0)
    d_slow = require_positive(slow_poll_duration_s, "slow_poll_duration_s")
    d_ok = require_positive(nominal_poll_duration_s, "nominal_poll_duration_s")
    if not isinstance(all_timed_out, bool):
        raise ThermalSafetyError("all_timed_out must be a bool")

    if k == 0:
        return cad + d_ok

    t_start = 0.0
    t_end = d_ok
    for _ in range(k):
        t_start = max(t_start + cad, t_end)
        t_end = t_start + d_slow

    if not all_timed_out:
        return t_end

    t_recover_start = max(t_start + cad, t_end)
    return t_recover_start + d_ok


@dataclass(frozen=True)
class ProgressiveHysteresisPolicy:
    """Progressive concurrency ladder (default ``24 -> 28 -> 32``) with thermal hysteresis.

    State transitions are evaluated on committed fresh telemetry snapshots:
    - ``max_obs_t_die <= step_up_max_c`` sustained for ``promote_dwell_s`` (after
      ``step_down_cooldown_s``): promote one rung (``24 -> 28 -> 32``) or recover from shed.
    - ``step_up_max_c < max_obs_t_die < step_down_c``: hold current rung (deadband).
    - ``max_obs_t_die >= step_down_c``: immediately step down one rung (``32 -> 28 -> 24``).
    - ``max_obs_t_die >= shed_c``: immediately shed to ``shed_concurrency``.
    - ``max_t_die >= hard_stop_c`` (immutable ``85.0 C`` ceiling): latch ``THERMAL_85C_ABORT``
      and drop fleet concurrency to ``0``.
    """

    concurrency_ladder: tuple[int, ...] = DEFAULT_CONCURRENCY_LADDER
    step_up_max_c: float = 74.0
    step_down_c: float = 79.0
    shed_c: float = 82.0
    shed_concurrency: int = 16
    hard_stop_c: float = HARD_STOP_CEILING_C
    promote_dwell_s: float = 120.0
    step_down_cooldown_s: float = 120.0
    use_hysteresis: bool = True

    def __post_init__(self) -> None:
        if not self.concurrency_ladder:
            raise ThermalSafetyError("concurrency_ladder must be non-empty")
        prev = 0
        for level in self.concurrency_ladder:
            val = _require_int(level, "concurrency_ladder item", minimum=1)
            if val <= prev:
                raise ThermalSafetyError(
                    f"concurrency_ladder must be strictly increasing, got {self.concurrency_ladder}"
                )
            prev = val
        shed_c_slots = _require_int(self.shed_concurrency, "shed_concurrency", minimum=0)
        if shed_c_slots >= self.concurrency_ladder[0]:
            raise ThermalSafetyError(
                f"shed_concurrency ({shed_c_slots}) must be < initial ladder rung "
                f"({self.concurrency_ladder[0]})"
            )
        hs = require_hard_stop_ceiling(self.hard_stop_c)
        up = require_positive(self.step_up_max_c, "step_up_max_c")
        dn = require_positive(self.step_down_c, "step_down_c")
        sh = require_positive(self.shed_c, "shed_c")
        if not (up < dn < sh < hs):
            raise ThermalSafetyError(
                f"Thermal hysteresis thresholds must satisfy step_up_max_c ({up}) < "
                f"step_down_c ({dn}) < shed_c ({sh}) < hard_stop_c ({hs})"
            )
        require_non_negative(self.promote_dwell_s, "promote_dwell_s")
        require_non_negative(self.step_down_cooldown_s, "step_down_cooldown_s")
        if not isinstance(self.use_hysteresis, bool):
            raise ThermalSafetyError("use_hysteresis must be a bool")


@dataclass(frozen=True)
class WorkloadLoadProfile:
    """Synthetic per-slot power and thermal perturbation profile for multi-node simulation."""

    per_slot_power_w: float = 5.0
    power_wave_amplitude_w: float = 0.0
    power_wave_period_s: float = 180.0
    ambient_step_c: float = 0.0
    ambient_step_start_s: float = 420.0
    ambient_step_end_s: float = 660.0
    slot_power_surge_w: float = 0.0
    surge_start_s: float = 420.0
    surge_end_s: float = 660.0
    fan_mode: str = "auto_ec"

    def __post_init__(self) -> None:
        require_non_negative(self.per_slot_power_w, "per_slot_power_w")
        require_non_negative(self.power_wave_amplitude_w, "power_wave_amplitude_w")
        require_positive(self.power_wave_period_s, "power_wave_period_s")
        require_finite(self.ambient_step_c, "ambient_step_c")
        a0 = require_non_negative(self.ambient_step_start_s, "ambient_step_start_s")
        a1 = require_non_negative(self.ambient_step_end_s, "ambient_step_end_s")
        if a1 < a0:
            raise ThermalSafetyError("ambient_step_end_s must be >= ambient_step_start_s")
        require_non_negative(self.slot_power_surge_w, "slot_power_surge_w")
        s0 = require_non_negative(self.surge_start_s, "surge_start_s")
        s1 = require_non_negative(self.surge_end_s, "surge_end_s")
        if s1 < s0:
            raise ThermalSafetyError("surge_end_s must be >= surge_start_s")
        if self.fan_mode not in {"auto_ec", "locked_1680", "locked_4500", "locked_5600"}:
            raise ThermalSafetyError(f"Unsupported fan_mode: {self.fan_mode!r}")

    def _per_slot_power_on_segment(self, t_s: float, *, surge_active: bool) -> float:
        """Evaluate per-slot power inside a smooth segment without endpoint jump bleed."""
        base = self.per_slot_power_w + (self.slot_power_surge_w if surge_active else 0.0)
        if self.power_wave_amplitude_w > 0.0:
            ripple = self.power_wave_amplitude_w * (
                0.5 + 0.5 * math.sin(2.0 * math.pi * t_s / self.power_wave_period_s)
            )
            base += ripple
        return base

    def per_slot_power_at(self, t_s: float) -> float:
        base = self.per_slot_power_w
        if self.surge_start_s <= t_s <= self.surge_end_s:
            base += self.slot_power_surge_w
        if self.power_wave_amplitude_w > 0.0:
            ripple = self.power_wave_amplitude_w * (
                0.5 + 0.5 * math.sin(2.0 * math.pi * t_s / self.power_wave_period_s)
            )
            base += ripple
        return base

    def ambient_delta_at(self, t_s: float) -> float:
        if self.ambient_step_start_s <= t_s <= self.ambient_step_end_s:
            return self.ambient_step_c
        return 0.0


@dataclass(frozen=True)
class PollEvent:
    """Audit record for one scheduled telemetry poll execution."""

    poll_index: int
    start_s: float
    end_s: float
    duration_s: float
    committed: bool
    timed_out: bool
    fault_label: str | None
    age_before_end_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "poll_index": self.poll_index,
            "start_s": round(self.start_s, 3),
            "end_s": round(self.end_s, 3),
            "duration_s": round(self.duration_s, 3),
            "committed": self.committed,
            "timed_out": self.timed_out,
            "fault_label": self.fault_label,
            "age_before_end_s": round(self.age_before_end_s, 3),
        }


@dataclass(frozen=True)
class ConcurrencyTransition:
    """Audit record for a fleet concurrency transition or safety abort latch."""

    time_s: float
    from_concurrency: int
    to_concurrency: int
    action: str
    trigger_host: str | None
    observed_max_t_die_c: float
    telemetry_age_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "time_s": round(self.time_s, 3),
            "from_concurrency": self.from_concurrency,
            "to_concurrency": self.to_concurrency,
            "action": self.action,
            "trigger_host": self.trigger_host,
            "observed_max_t_die_c": round(self.observed_max_t_die_c, 3),
            "telemetry_age_s": round(self.telemetry_age_s, 3),
        }


@dataclass(frozen=True)
class CadenceHysteresisResult:
    """Full result of one offline cadence + progressive hysteresis simulation run."""

    scenario_id: str
    cadence_s: float
    freshness_abort_ceiling_s: float
    hard_stop_ceiling_c: float
    duration_s: float
    dt_s: float
    valid_rack_ambient_c: float
    quarantined_inlet_ids: tuple[str, ...]
    initial_concurrency: int
    peak_concurrency_reached: int
    final_concurrency: int
    concurrency_sequence: tuple[int, ...]
    reached_max_stage: bool
    promote_count: int
    step_down_count: int
    shed_count: int
    peak_true_t_die_c: float
    peak_true_t_die_host: str
    peak_observed_t_die_c: float
    final_max_t_die_c: float
    headroom_to_85c_c: float
    breached_85c: bool
    peak_telemetry_age_s: float
    freshness_headroom_s: float
    stale_abort_triggered: bool
    stale_abort_time_s: float | None
    thermal_abort_triggered: bool
    thermal_abort_time_s: float | None
    thermal_abort_host: str | None
    abort_reason: str
    poll_events: tuple[PollEvent, ...]
    transitions: tuple[ConcurrencyTransition, ...]
    sampled_times_s: tuple[float, ...]
    sampled_max_true_t_die_c: tuple[float, ...]
    sampled_max_observed_t_die_c: tuple[float, ...]
    sampled_concurrency: tuple[int, ...]
    sampled_telemetry_age_s: tuple[float, ...]
    simulation_provenance: str
    live_clearance_granted: bool

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "cadence_s": round(self.cadence_s, 2),
            "freshness_abort_ceiling_s": round(self.freshness_abort_ceiling_s, 2),
            "hard_stop_ceiling_c": round(self.hard_stop_ceiling_c, 2),
            "duration_s": round(self.duration_s, 2),
            "dt_s": round(self.dt_s, 3),
            "valid_rack_ambient_c": round(self.valid_rack_ambient_c, 2),
            "quarantined_inlet_ids": list(self.quarantined_inlet_ids),
            "initial_concurrency": self.initial_concurrency,
            "peak_concurrency_reached": self.peak_concurrency_reached,
            "final_concurrency": self.final_concurrency,
            "concurrency_sequence": list(self.concurrency_sequence),
            "reached_max_stage": self.reached_max_stage,
            "promote_count": self.promote_count,
            "step_down_count": self.step_down_count,
            "shed_count": self.shed_count,
            "peak_true_t_die_c": round(self.peak_true_t_die_c, 2),
            "peak_true_t_die_host": self.peak_true_t_die_host,
            "peak_observed_t_die_c": round(self.peak_observed_t_die_c, 2),
            "final_max_t_die_c": round(self.final_max_t_die_c, 2),
            "headroom_to_85c_c": round(self.headroom_to_85c_c, 2),
            "breached_85c": self.breached_85c,
            "peak_telemetry_age_s": round(self.peak_telemetry_age_s, 2),
            "freshness_headroom_s": round(self.freshness_headroom_s, 2),
            "stale_abort_triggered": self.stale_abort_triggered,
            "stale_abort_time_s": (
                round(self.stale_abort_time_s, 2) if self.stale_abort_time_s is not None else None
            ),
            "thermal_abort_triggered": self.thermal_abort_triggered,
            "thermal_abort_time_s": (
                round(self.thermal_abort_time_s, 2)
                if self.thermal_abort_time_s is not None
                else None
            ),
            "thermal_abort_host": self.thermal_abort_host,
            "abort_reason": self.abort_reason,
            "poll_count": len(self.poll_events),
            "transition_count": len(self.transitions),
            "simulation_provenance": self.simulation_provenance,
            "live_clearance_granted": self.live_clearance_granted,
        }

    def to_full_dict(self) -> dict[str, Any]:
        doc = self.to_summary_dict()
        doc["poll_events"] = [ev.to_dict() for ev in self.poll_events]
        doc["transitions"] = [tr.to_dict() for tr in self.transitions]
        doc["trajectory"] = {
            "simulation_provenance": self.simulation_provenance,
            "live_clearance_granted": False,
            "times_s": [round(x, 2) for x in self.sampled_times_s],
            "max_true_t_die_c": [round(x, 2) for x in self.sampled_max_true_t_die_c],
            "max_observed_t_die_c": [round(x, 2) for x in self.sampled_max_observed_t_die_c],
            "concurrency": list(self.sampled_concurrency),
            "telemetry_age_s": [round(x, 2) for x in self.sampled_telemetry_age_s],
        }
        return doc


@dataclass(frozen=True)
class CadenceComparisonReport:
    """Side-by-side 60 s vs 120 s cadence proof with positive and negative controls."""

    cadence_60s_back_to_back_68s: CadenceHysteresisResult
    cadence_120s_back_to_back_68s: CadenceHysteresisResult
    cadence_60s_triple_68s_freshness_control: CadenceHysteresisResult
    cadence_60s_thermal_stress_hysteresis: CadenceHysteresisResult
    cadence_60s_overload_85c_control: CadenceHysteresisResult
    analytical_60s_2x68s_peak_age_s: float
    analytical_120s_2x68s_peak_age_s: float
    analytical_60s_3x68s_peak_age_s: float
    simulation_provenance: str
    live_clearance_granted: bool
    electrical_clearance_status: str
    live_mutations: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "boylenet.qbm1250.cadence_progressive_hysteresis.v1",
            "simulation_provenance": self.simulation_provenance,
            "live_clearance_granted": self.live_clearance_granted,
            "electrical_clearance_status": self.electrical_clearance_status,
            "live_mutations": self.live_mutations,
            "immutable_invariants": {
                "freshness_abort_ceiling_s": FRESHNESS_ABORT_CEILING_S,
                "hard_stop_ceiling_c": HARD_STOP_CEILING_C,
            },
            "analytical_peak_age_bounds_s": {
                "cadence_60s_2x68s_timeout": round(self.analytical_60s_2x68s_peak_age_s, 2),
                "cadence_120s_2x68s_timeout": round(self.analytical_120s_2x68s_peak_age_s, 2),
                "cadence_60s_3x68s_timeout": round(self.analytical_60s_3x68s_peak_age_s, 2),
            },
            "runs": {
                "cadence_60s_back_to_back_68s": (
                    self.cadence_60s_back_to_back_68s.to_summary_dict()
                ),
                "cadence_120s_back_to_back_68s": (
                    self.cadence_120s_back_to_back_68s.to_summary_dict()
                ),
                "cadence_60s_triple_68s_freshness_control": (
                    self.cadence_60s_triple_68s_freshness_control.to_summary_dict()
                ),
                "cadence_60s_thermal_stress_hysteresis": (
                    self.cadence_60s_thermal_stress_hysteresis.to_summary_dict()
                ),
                "cadence_60s_overload_85c_control": (
                    self.cadence_60s_overload_85c_control.to_summary_dict()
                ),
            },
        }


def distribute_slots_across_nodes(total_concurrency: int, num_nodes: int) -> tuple[int, ...]:
    """Deterministically distribute ``total_concurrency`` slots across ``num_nodes`` hosts.

    Returns a balanced allocation where ``sum(slots) == total_concurrency`` and every pair
    of nodes differs by at most 1 slot (e.g. ``C=28`` on 8 nodes -> four 4-slot nodes and
    four 3-slot nodes).
    """
    total = _require_int(total_concurrency, "total_concurrency", minimum=0)
    n = _require_int(num_nodes, "num_nodes", minimum=1)
    base, rem = divmod(total, n)
    return tuple(base + (1 if idx < rem else 0) for idx in range(n))


def _initial_fan_rpm(fan_mode: str, fan_curve: AutoEcFanCurve, rpm_scale: float) -> float:
    if fan_mode == "locked_1680":
        return require_rpm(1680.0 * rpm_scale, "init_rpm")
    if fan_mode == "locked_4500":
        return require_rpm(4500.0 * rpm_scale, "init_rpm")
    if fan_mode == "locked_5600":
        return require_rpm(5600.0 * rpm_scale, "init_rpm")
    if fan_mode == "auto_ec":
        return require_rpm(fan_curve.rpm_idle * rpm_scale, "init_rpm")
    raise ThermalSafetyError(f"Unsupported fan_mode: {fan_mode!r}")


def _rk4_step_node(
    params: TwoNodeParams,
    td: float,
    tc: float,
    rpm: float,
    p_a: float,
    p_m: float,
    p_b: float,
    ta_a: float,
    ta_m: float,
    ta_b: float,
    dt: float,
    fan_mode: str,
    fan_curve: AutoEcFanCurve,
    rpm_scale: float,
) -> tuple[float, float, float]:
    """Advance one 2-node RC thermal plant plus fan dynamics across ``dt`` via sub-stepped RK4.

    Internally sub-steps with ``sub_dt <= min(0.25, tau_min / 8.0)`` so arbitrarily large
    caller ``dt`` remains numerically stable, and fails closed if any computed temperature
    is non-finite or falls outside ``[MIN_PLAUSIBLE_TEMP_C, MAX_PLAUSIBLE_TEMP_C]``.
    """
    dt_val = require_positive(dt, "dt")
    y_d_cur = _require_plausible_temp(td, "T_die")
    y_c_cur = _require_plausible_temp(tc, "T_ch")
    y_r_cur = require_rpm(rpm, "RPM")

    max_sub_dt = _node_max_rk4_substep_s(params, y_r_cur, fan_mode, fan_curve, rpm_scale)
    n_sub = 1 if dt_val <= max_sub_dt * (1.0 + 1e-12) else math.ceil(dt_val / max_sub_dt)
    sub_h = dt_val / n_sub

    inv_cd = 1.0 / params.c_die
    inv_cc = 1.0 / params.c_ch
    inv_rdc = 1.0 / params.r_dc
    r_da_law = params.r_da_law()
    r_ca_law = params.r_ca_law()

    def _deriv(
        y_d: float, y_c: float, y_rpm: float, p_val: float, ta_val: float
    ) -> tuple[float, float, float]:
        r_da = r_da_law.evaluate(y_rpm)
        r_ca = r_ca_law.evaluate(y_rpm)
        q_dc = (y_d - y_c) * inv_rdc
        dd = (p_val - q_dc - (y_d - ta_val) / r_da) * inv_cd
        dc = (q_dc - (y_c - ta_val) / r_ca) * inv_cc
        if fan_mode == "auto_ec":
            target = fan_curve.target_rpm(y_d) * rpm_scale
            dr = (target - y_rpm) / fan_curve.tau_fan_s
        else:
            dr = 0.0
        return dd, dc, dr

    for sub_idx in range(n_sub):
        if n_sub == 1:
            sp_a, sp_m, sp_b = p_a, p_m, p_b
            sta_a, sta_m, sta_b = ta_a, ta_m, ta_b
        else:
            s0 = sub_idx / n_sub
            sm = (sub_idx + 0.5) / n_sub
            s1 = (sub_idx + 1) / n_sub
            sp_a = _pwl3(p_a, p_m, p_b, s0)
            sp_m = _pwl3(p_a, p_m, p_b, sm)
            sp_b = _pwl3(p_a, p_m, p_b, s1)
            sta_a = _pwl3(ta_a, ta_m, ta_b, s0)
            sta_m = _pwl3(ta_a, ta_m, ta_b, sm)
            sta_b = _pwl3(ta_a, ta_m, ta_b, s1)

        k1d, k1c, k1r = _deriv(y_d_cur, y_c_cur, y_r_cur, sp_a, sta_a)
        k2d, k2c, k2r = _deriv(
            y_d_cur + 0.5 * sub_h * k1d,
            y_c_cur + 0.5 * sub_h * k1c,
            max(params.rpm_min, y_r_cur + 0.5 * sub_h * k1r),
            sp_m,
            sta_m,
        )
        k3d, k3c, k3r = _deriv(
            y_d_cur + 0.5 * sub_h * k2d,
            y_c_cur + 0.5 * sub_h * k2c,
            max(params.rpm_min, y_r_cur + 0.5 * sub_h * k2r),
            sp_m,
            sta_m,
        )
        k4d, k4c, k4r = _deriv(
            y_d_cur + sub_h * k3d,
            y_c_cur + sub_h * k3c,
            max(params.rpm_min, y_r_cur + sub_h * k3r),
            sp_b,
            sta_b,
        )

        y_d_cur = _require_plausible_temp(
            y_d_cur + (sub_h / 6.0) * (k1d + 2.0 * k2d + 2.0 * k3d + k4d), "T_die"
        )
        y_c_cur = _require_plausible_temp(
            y_c_cur + (sub_h / 6.0) * (k1c + 2.0 * k2c + 2.0 * k3c + k4c), "T_ch"
        )
        y_r_cur = require_rpm(
            y_r_cur + (sub_h / 6.0) * (k1r + 2.0 * k2r + 2.0 * k3r + k4r), "RPM"
        )
    return y_d_cur, y_c_cur, y_r_cur


def simulate_cadence_and_hysteresis(
    cadence_config: TelemetryCadenceConfig,
    *,
    scenario_id: str = "cadence_hysteresis_sim",
    policy: ProgressiveHysteresisPolicy | None = None,
    load: WorkloadLoadProfile | None = None,
    base_params: TwoNodeParams = CALIBRATED_REFERENCE_TWO_NODE_PARAMS,
    nodes: Sequence[ComputeNodeProfile] | None = None,
    inlets: Sequence[RackInletReading] | None = None,
    fan_curve: AutoEcFanCurve | None = None,
    duration_s: float = 900.0,
    dt_s: float = 1.0,
    initial_concurrency: int | None = None,
    local_hardware_trip_enabled: bool = True,
) -> CadenceHysteresisResult:
    """Run a deterministic offline multi-node RC thermal + telemetry cadence simulation.

    Models an 8-node fleet (``qbm-01``..``qbm-08``) with 4 hypervisor rack-inlet probes
    (``hv-01``..``hv-04``), periodic fixed-rate telemetry polling with slow-poll timeout fault
    injection, progressive concurrency scaling (``24 -> 28 -> 32``) with thermal hysteresis,
    and immutable fail-closed ``240.0 s`` freshness and ``85.0 C`` thermal abort invariants.
    """
    _require_non_empty_label(scenario_id, "scenario_id")
    dur = require_positive(duration_s, "duration_s")
    dt = require_positive(dt_s, "dt_s")
    if dt > cadence_config.cadence_s:
        raise ThermalSafetyError("dt_s must be <= cadence_s")
    if not isinstance(local_hardware_trip_enabled, bool):
        raise ThermalSafetyError("local_hardware_trip_enabled must be a bool")

    active_policy = policy or ProgressiveHysteresisPolicy()
    active_load = load or WorkloadLoadProfile()
    active_curve = fan_curve or AutoEcFanCurve()
    node_profiles = tuple(nodes) if nodes is not None else default_compute_node_profiles()
    if not node_profiles:
        raise ThermalSafetyError("At least one ComputeNodeProfile is required")
    seen_hosts: set[str] = set()
    for np in node_profiles:
        if np.host in seen_hosts:
            raise ThermalSafetyError(f"Duplicate compute node host: {np.host!r}")
        seen_hosts.add(np.host)

    inlet_readings = tuple(inlets) if inlets is not None else default_rack_inlet_readings()
    base_ambient_c, quarantined_inlets = resolve_valid_rack_ambient_c(inlet_readings)

    freshness_ceiling_s = require_freshness_abort_ceiling(cadence_config.freshness_abort_s)
    hard_stop_c = require_hard_stop_ceiling(active_policy.hard_stop_c)
    fault_map = cadence_config.fault_map()

    # Determine starting concurrency (default: first rung of progressive ladder, i.e., 24)
    if initial_concurrency is None:
        current_concurrency = active_policy.concurrency_ladder[0]
    else:
        current_concurrency = _require_int(initial_concurrency, "initial_concurrency", minimum=0)
        if active_policy.use_hysteresis and (
            current_concurrency not in active_policy.concurrency_ladder
            and current_concurrency != active_policy.shed_concurrency
        ):
            raise ThermalSafetyError(
                f"initial_concurrency={current_concurrency} must be in "
                f"concurrency_ladder {active_policy.concurrency_ladder} or "
                f"shed_concurrency={active_policy.shed_concurrency}"
            )

    init_conc = current_concurrency
    node_params = tuple(np.scaled_params(base_params) for np in node_profiles)
    n_nodes = len(node_profiles)

    # Steady-state idle initialization at t = 0 under active fan curve idle speed
    t_die: list[float] = []
    t_ch: list[float] = []
    rpms: list[float] = []
    for np, params in zip(node_profiles, node_params, strict=True):
        rpm0 = _initial_fan_rpm(active_load.fan_mode, active_curve, np.rpm_scale)
        ta0 = base_ambient_c + np.ambient_offset_c + active_load.ambient_delta_at(0.0)
        td0, tc0 = params.steady_state_temps(np.idle_power_w, rpm0, ta0)
        t_die.append(_require_plausible_temp(td0, f"{np.host}.T_die(0)"))
        t_ch.append(_require_plausible_temp(tc0, f"{np.host}.T_ch(0)"))
        rpms.append(rpm0)

    # Guaranteed-stable internal RK4 sub-step bound across all fleet nodes.
    max_sub_dt_s = min(
        _node_max_rk4_substep_s(params, rpm0, active_load.fan_mode, active_curve, np.rpm_scale)
        for np, params, rpm0 in zip(node_profiles, node_params, rpms, strict=True)
    )

    # Pre-flight baseline telemetry is fresh at t = 0.0
    observed_t_die = list(t_die)
    last_fresh_sample_t = 0.0

    # Discrete-event fixed-rate telemetry poller state (1-indexed polls; poll 0 was pre-flight t=0)
    next_poll_index = 1
    next_poll_start_s = cadence_config.cadence_s
    in_flight_poll_index: int | None = None
    in_flight_start_s = 0.0
    in_flight_end_s = 0.0
    in_flight_duration_s = 0.0
    in_flight_timed_out = False
    in_flight_fault_label: str | None = None
    in_flight_snapshot_temps: list[float] = []

    poll_events: list[PollEvent] = []
    transitions: list[ConcurrencyTransition] = []
    concurrency_sequence: list[int] = [current_concurrency]

    stale_abort_triggered = False
    stale_abort_time_s: float | None = None
    thermal_abort_triggered = False
    thermal_abort_time_s: float | None = None
    thermal_abort_host: str | None = None

    promote_count = 0
    step_down_count = 0
    shed_count = 0
    cool_dwell_s = 0.0
    last_step_down_t: float | None = None

    def _max_host_and_temp(temps: Sequence[float]) -> tuple[str, float]:
        best_idx = 0
        best_val = temps[0]
        for idx in range(1, len(temps)):
            if temps[idx] > best_val:
                best_val = temps[idx]
                best_idx = idx
        return node_profiles[best_idx].host, best_val

    peak_true_host, peak_true_t_die = _max_host_and_temp(t_die)
    _, peak_obs_t_die = _max_host_and_temp(observed_t_die)
    peak_concurrency = current_concurrency
    peak_telemetry_age_s = 0.0
    breached_85c = peak_true_t_die >= hard_stop_c

    n_steps = max(1, math.ceil(dur / dt))
    stride = max(1, round(max(1.0, dur / 240.0) / dt))

    out_t = [0.0]
    out_true = [peak_true_t_die]
    out_obs = [peak_obs_t_die]
    out_conc = [current_concurrency]
    out_age = [0.0]

    eps = 1e-9
    min_poll_dur = cadence_config.nominal_poll_duration_s
    for fault in cadence_config.faults:
        if fault.duration_s < min_poll_dur:
            min_poll_dur = fault.duration_s
    time_eps = min(
        eps,
        1e-6 * dt,
        1e-6 * dur,
        1e-6 * cadence_config.cadence_s,
        1e-6 * min_poll_dur,
    )

    def _record_concurrency(
        t_evt: float,
        new_conc: int,
        action: str,
        trigger_host: str | None,
        obs_max_c: float,
        age_s: float,
    ) -> None:
        nonlocal current_concurrency, peak_concurrency
        prev = current_concurrency
        current_concurrency = new_conc
        if new_conc > peak_concurrency:
            peak_concurrency = new_conc
        if concurrency_sequence[-1] != new_conc:
            concurrency_sequence.append(new_conc)
        transitions.append(
            ConcurrencyTransition(
                time_s=t_evt,
                from_concurrency=prev,
                to_concurrency=new_conc,
                action=action,
                trigger_host=trigger_host,
                observed_max_t_die_c=obs_max_c,
                telemetry_age_s=age_s,
            )
        )

    def _maybe_start_poll(t_now: float) -> None:
        nonlocal next_poll_index, in_flight_poll_index, in_flight_start_s, in_flight_end_s
        nonlocal in_flight_duration_s, in_flight_timed_out, in_flight_fault_label
        nonlocal in_flight_snapshot_temps
        if in_flight_poll_index is not None:
            return
        if t_now + time_eps < next_poll_start_s:
            return
        p_idx = next_poll_index
        next_poll_index += 1
        in_flight_poll_index = p_idx
        in_flight_start_s = next_poll_start_s
        outage_t = cadence_config.collector_outage_start_s
        if outage_t is not None and in_flight_start_s + eps >= outage_t:
            in_flight_duration_s = cadence_config.cadence_s
            in_flight_timed_out = True
            in_flight_fault_label = "collector_outage"
        elif p_idx in fault_map:
            fault = fault_map[p_idx]
            in_flight_duration_s = fault.duration_s
            in_flight_timed_out = fault.timed_out
            in_flight_fault_label = fault.label
        else:
            in_flight_duration_s = cadence_config.nominal_poll_duration_s
            in_flight_timed_out = False
            in_flight_fault_label = None
        in_flight_end_s = in_flight_start_s + in_flight_duration_s
        # Sensor readings are captured at poll start and become visible on commit at poll end.
        in_flight_snapshot_temps = list(t_die)

    def _evaluate_hysteresis_on_commit(t_commit: float, age_s: float) -> None:
        nonlocal promote_count, step_down_count, shed_count, cool_dwell_s, last_step_down_t
        if not active_policy.use_hysteresis or stale_abort_triggered or thermal_abort_triggered:
            return
        obs_host, obs_max = _max_host_and_temp(observed_t_die)
        ladder = active_policy.concurrency_ladder

        if obs_max >= active_policy.shed_c:
            cool_dwell_s = 0.0
            last_step_down_t = t_commit
            if current_concurrency > active_policy.shed_concurrency:
                shed_count += 1
                _record_concurrency(
                    t_commit,
                    active_policy.shed_concurrency,
                    "SHED",
                    obs_host,
                    obs_max,
                    age_s,
                )
            return

        if obs_max >= active_policy.step_down_c:
            cool_dwell_s = 0.0
            last_step_down_t = t_commit
            if current_concurrency in ladder:
                idx = ladder.index(current_concurrency)
                if idx > 0:
                    step_down_count += 1
                    _record_concurrency(
                        t_commit,
                        ladder[idx - 1],
                        "STEP_DOWN",
                        obs_host,
                        obs_max,
                        age_s,
                    )
            return

        if obs_max <= active_policy.step_up_max_c:
            cooldown_ok = (last_step_down_t is None) or (
                (t_commit - last_step_down_t) + eps >= active_policy.step_down_cooldown_s
            )
            if cooldown_ok and cool_dwell_s + eps >= active_policy.promote_dwell_s:
                if current_concurrency < ladder[0]:
                    cool_dwell_s = 0.0
                    promote_count += 1
                    _record_concurrency(
                        t_commit,
                        ladder[0],
                        "RECOVER_FROM_SHED",
                        obs_host,
                        obs_max,
                        age_s,
                    )
                elif current_concurrency in ladder:
                    idx = ladder.index(current_concurrency)
                    if idx + 1 < len(ladder):
                        cool_dwell_s = 0.0
                        promote_count += 1
                        _record_concurrency(
                            t_commit,
                            ladder[idx + 1],
                            "PROMOTE",
                            obs_host,
                            obs_max,
                            age_s,
                        )
            return

        # Inside hysteresis deadband (step_up_max_c < obs_max < step_down_c): HOLD without chatter.
        cool_dwell_s = 0.0

    # Check if a poll starts immediately (not expected for cadence_s > 0, kept for generality)
    _maybe_start_poll(0.0)

    # Fail closed immediately at t = 0 if initial thermal state already reaches hard_stop_c
    if peak_true_t_die >= hard_stop_c and local_hardware_trip_enabled:
        thermal_abort_triggered = True
        thermal_abort_time_s = 0.0
        thermal_abort_host = peak_true_host
        _record_concurrency(
            0.0,
            0,
            "THERMAL_85C_ABORT",
            peak_true_host,
            peak_true_t_die,
            0.0,
        )
        out_conc[0] = 0

    # Normal telemetry currency bound: overdue/blind intervals do not earn verified cool dwell.
    nominal_fresh_window_s = cadence_config.cadence_s + cadence_config.nominal_poll_duration_s

    def _next_breakpoint(t_cur: float, t_upper: float) -> float:
        nxt = t_upper
        lo = t_cur + time_eps

        def _consider(candidate: float) -> None:
            nonlocal nxt
            if lo < candidate < nxt:
                nxt = candidate

        if in_flight_poll_index is not None:
            _consider(in_flight_end_s)
        else:
            _consider(next_poll_start_s)

        if not stale_abort_triggered:
            _consider(last_fresh_sample_t + freshness_ceiling_s)

        if not (stale_abort_triggered or thermal_abort_triggered):
            _consider(last_fresh_sample_t + nominal_fresh_window_s)

        if active_load.slot_power_surge_w > 0.0:
            _consider(active_load.surge_start_s)
            _consider(active_load.surge_end_s)

        if active_load.ambient_step_c != 0.0:
            _consider(active_load.ambient_step_start_s)
            _consider(active_load.ambient_step_end_s)

        return nxt

    def _integrate_segment(seg_start: float, seg_end: float) -> None:
        nonlocal peak_true_t_die, peak_true_host, breached_85c
        nonlocal thermal_abort_triggered, thermal_abort_time_s, thermal_abort_host
        nonlocal cool_dwell_s

        seg_h = seg_end - seg_start
        if seg_h <= 0.0:
            return

        seg_mid = 0.5 * (seg_start + seg_end)
        surge_active = (
            active_load.slot_power_surge_w > 0.0
            and active_load.surge_start_s < seg_mid < active_load.surge_end_s
        )
        da_seg = (
            active_load.ambient_step_c
            if (
                active_load.ambient_step_c != 0.0
                and active_load.ambient_step_start_s < seg_mid < active_load.ambient_step_end_s
            )
            else 0.0
        )

        # Sub-step RK4 internally so large caller dt_s never destabilizes the ODE
        # and the physical 85 C hard-stop ceiling is monitored continuously.
        n_sub = 1 if seg_h <= max_sub_dt_s * (1.0 + 1e-12) else math.ceil(seg_h / max_sub_dt_s)
        sub_h = seg_h / n_sub
        for sub_idx in range(n_sub):
            sub_t = seg_start + sub_idx * sub_h
            sub_next = seg_end if sub_idx == n_sub - 1 else seg_start + (sub_idx + 1) * sub_h
            actual_sub_h = sub_next - sub_t
            if actual_sub_h <= 0.0:
                continue
            sub_mid = sub_t + 0.5 * actual_sub_h

            aborted_sub = stale_abort_triggered or thermal_abort_triggered
            active_conc = 0 if aborted_sub else current_concurrency
            slot_alloc = distribute_slots_across_nodes(active_conc, n_nodes)

            p_slot_a = active_load._per_slot_power_on_segment(sub_t, surge_active=surge_active)
            p_slot_m = active_load._per_slot_power_on_segment(sub_mid, surge_active=surge_active)
            p_slot_b = active_load._per_slot_power_on_segment(sub_next, surge_active=surge_active)

            for idx in range(n_nodes):
                np = node_profiles[idx]
                slots_i = slot_alloc[idx]
                p_a = np.idle_power_w + slots_i * p_slot_a
                p_m = np.idle_power_w + slots_i * p_slot_m
                p_b = np.idle_power_w + slots_i * p_slot_b
                ta_val = base_ambient_c + np.ambient_offset_c + da_seg
                t_die[idx], t_ch[idx], rpms[idx] = _rk4_step_node(
                    node_params[idx],
                    t_die[idx],
                    t_ch[idx],
                    rpms[idx],
                    p_a,
                    p_m,
                    p_b,
                    ta_val,
                    ta_val,
                    ta_val,
                    actual_sub_h,
                    active_load.fan_mode,
                    active_curve,
                    np.rpm_scale,
                )

            sub_host, sub_max = _max_host_and_temp(t_die)
            _require_plausible_temp(sub_max, f"{sub_host}.T_die")
            if sub_max > peak_true_t_die:
                peak_true_t_die = sub_max
                peak_true_host = sub_host
            if sub_max >= hard_stop_c:
                breached_85c = True
                if local_hardware_trip_enabled and not thermal_abort_triggered:
                    thermal_abort_triggered = True
                    thermal_abort_time_s = sub_next
                    thermal_abort_host = sub_host
                    _record_concurrency(
                        sub_next,
                        0,
                        "THERMAL_85C_ABORT",
                        sub_host,
                        sub_max,
                        sub_next - last_fresh_sample_t,
                    )

        # Accumulate verified cool dwell ONLY while telemetry is current and within cool band.
        if not (stale_abort_triggered or thermal_abort_triggered):
            _, cur_obs_max = _max_host_and_temp(observed_t_die)
            if cur_obs_max > active_policy.step_up_max_c:
                cool_dwell_s = 0.0
            elif (seg_end - last_fresh_sample_t) <= nominal_fresh_window_s + time_eps:
                cool_dwell_s += seg_h

    def _process_events_at(t_now: float) -> None:
        nonlocal stale_abort_triggered, stale_abort_time_s, peak_telemetry_age_s
        nonlocal in_flight_poll_index, next_poll_start_s, observed_t_die, last_fresh_sample_t
        nonlocal peak_obs_t_die, thermal_abort_triggered, thermal_abort_time_s, thermal_abort_host

        while True:
            # Evaluate freshness invariant FIRST at t_now (fail-closed before any commit at
            # the exact freshness deadline so zero powered integration continues past deadline).
            age_now = t_now - last_fresh_sample_t
            if age_now > peak_telemetry_age_s:
                peak_telemetry_age_s = age_now
            if not stale_abort_triggered and age_now + time_eps >= freshness_ceiling_s:
                stale_abort_triggered = True
                stale_abort_time_s = last_fresh_sample_t + freshness_ceiling_s
                obs_host, obs_max = _max_host_and_temp(observed_t_die)
                _record_concurrency(
                    stale_abort_time_s,
                    0,
                    "STALE_TELEMETRY_ABORT",
                    obs_host,
                    obs_max,
                    freshness_ceiling_s,
                )

            # Process any in-flight poll completing at t_now.
            if in_flight_poll_index is not None and in_flight_end_s <= t_now + time_eps:
                commit_t = in_flight_end_s
                age_before_end = commit_t - last_fresh_sample_t
                if age_before_end > peak_telemetry_age_s:
                    peak_telemetry_age_s = age_before_end
                if not stale_abort_triggered and age_before_end + time_eps >= freshness_ceiling_s:
                    stale_abort_triggered = True
                    stale_abort_time_s = last_fresh_sample_t + freshness_ceiling_s
                    obs_host, obs_max = _max_host_and_temp(observed_t_die)
                    _record_concurrency(
                        stale_abort_time_s,
                        0,
                        "STALE_TELEMETRY_ABORT",
                        obs_host,
                        obs_max,
                        freshness_ceiling_s,
                    )

                committed = not in_flight_timed_out
                poll_events.append(
                    PollEvent(
                        poll_index=in_flight_poll_index,
                        start_s=in_flight_start_s,
                        end_s=commit_t,
                        duration_s=in_flight_duration_s,
                        committed=committed,
                        timed_out=in_flight_timed_out,
                        fault_label=in_flight_fault_label,
                        age_before_end_s=age_before_end,
                    )
                )

                next_poll_start_s = max(
                    in_flight_start_s + cadence_config.cadence_s,
                    commit_t,
                )
                commit_sample_t = in_flight_start_s
                commit_temps = in_flight_snapshot_temps
                in_flight_poll_index = None

                if committed:
                    observed_t_die = list(commit_temps)
                    last_fresh_sample_t = commit_sample_t
                    obs_host, obs_max = _max_host_and_temp(observed_t_die)
                    if obs_max > peak_obs_t_die:
                        peak_obs_t_die = obs_max
                    age_after_commit = commit_t - last_fresh_sample_t

                    # Check immutable 85 C thermal ceiling on committed telemetry
                    if not thermal_abort_triggered and obs_max >= hard_stop_c:
                        thermal_abort_triggered = True
                        thermal_abort_time_s = commit_t
                        thermal_abort_host = obs_host
                        _record_concurrency(
                            commit_t,
                            0,
                            "THERMAL_85C_ABORT",
                            obs_host,
                            obs_max,
                            age_after_commit,
                        )
                    else:
                        _evaluate_hysteresis_on_commit(commit_t, age_after_commit)
                continue

            # Start next scheduled poll if due at t_now (captures t_die at exact poll start).
            if in_flight_poll_index is None and next_poll_start_s <= t_now + time_eps:
                _maybe_start_poll(t_now)
                if in_flight_poll_index is not None and in_flight_end_s <= t_now + time_eps:
                    continue

            break

    cur_t = 0.0
    for step in range(n_steps):
        t_next = dur if step == n_steps - 1 else min(dur, (step + 1) * dt)

        # Partition [cur_t, t_next] chronologically at every internal event breakpoint
        # (poll starts/completions, freshness abort deadline, cool-dwell window expiry,
        # and workload surge/ambient step boundaries).
        while cur_t + time_eps < t_next:
            seg_end = _next_breakpoint(cur_t, t_next)
            _integrate_segment(cur_t, seg_end)
            cur_t = seg_end
            _process_events_at(cur_t)

        if (
            ((step + 1) % stride == 0 or step == n_steps - 1)
            and cur_t > out_t[-1] + time_eps
        ):
            _, true_max_now = _max_host_and_temp(t_die)
            _, obs_max_now = _max_host_and_temp(observed_t_die)
            out_t.append(cur_t)
            out_true.append(true_max_now)
            out_obs.append(obs_max_now)
            out_conc.append(current_concurrency)
            out_age.append(cur_t - last_fresh_sample_t)

    if stale_abort_triggered and thermal_abort_triggered:
        abort_reason = "STALE_AND_THERMAL_ABORT"
    elif stale_abort_triggered:
        abort_reason = "STALE_TELEMETRY_ABORT"
    elif thermal_abort_triggered:
        abort_reason = "THERMAL_85C_ABORT"
    else:
        abort_reason = "NONE"

    _, final_max_t_die = _max_host_and_temp(t_die)
    max_rung = active_policy.concurrency_ladder[-1]

    return CadenceHysteresisResult(
        scenario_id=scenario_id,
        cadence_s=cadence_config.cadence_s,
        freshness_abort_ceiling_s=freshness_ceiling_s,
        hard_stop_ceiling_c=hard_stop_c,
        duration_s=dur,
        dt_s=dt,
        valid_rack_ambient_c=base_ambient_c,
        quarantined_inlet_ids=quarantined_inlets,
        initial_concurrency=init_conc,
        peak_concurrency_reached=peak_concurrency,
        final_concurrency=current_concurrency,
        concurrency_sequence=tuple(concurrency_sequence),
        reached_max_stage=(peak_concurrency >= max_rung),
        promote_count=promote_count,
        step_down_count=step_down_count,
        shed_count=shed_count,
        peak_true_t_die_c=peak_true_t_die,
        peak_true_t_die_host=peak_true_host,
        peak_observed_t_die_c=peak_obs_t_die,
        final_max_t_die_c=final_max_t_die,
        headroom_to_85c_c=hard_stop_c - peak_true_t_die,
        breached_85c=breached_85c,
        peak_telemetry_age_s=peak_telemetry_age_s,
        freshness_headroom_s=freshness_ceiling_s - peak_telemetry_age_s,
        stale_abort_triggered=stale_abort_triggered,
        stale_abort_time_s=stale_abort_time_s,
        thermal_abort_triggered=thermal_abort_triggered,
        thermal_abort_time_s=thermal_abort_time_s,
        thermal_abort_host=thermal_abort_host,
        abort_reason=abort_reason,
        poll_events=tuple(poll_events),
        transitions=tuple(transitions),
        sampled_times_s=tuple(out_t),
        sampled_max_true_t_die_c=tuple(out_true),
        sampled_max_observed_t_die_c=tuple(out_obs),
        sampled_concurrency=tuple(out_conc),
        sampled_telemetry_age_s=tuple(out_age),
        simulation_provenance=SIMULATION_LABEL,
        live_clearance_granted=False,
    )


def compare_60s_vs_120s_cadence(
    *,
    base_params: TwoNodeParams = CALIBRATED_REFERENCE_TWO_NODE_PARAMS,
    duration_s: float = 900.0,
    dt_s: float = 1.0,
    slow_poll_duration_s: float = 68.0,
    nominal_poll_duration_s: float = 4.0,
) -> CadenceComparisonReport:
    """Run the canonical 60 s vs 120 s cadence & progressive ``24 -> 28 -> 32`` comparison suite.

    Includes:
    1. ``cadence_60s_back_to_back_68s``: 60 s cadence + 2x back-to-back 68 s slow-poll timeouts
       (positive control: zero false-positive stale trips, completes ``24 -> 28 -> 32`` safely).
    2. ``cadence_120s_back_to_back_68s``: 120 s cadence + identical 2x 68 s slow-poll timeouts
       (demonstrates false-positive ``STALE_TELEMETRY_ABORT`` at ``240.0 s``).
    3. ``cadence_60s_triple_68s_freshness_control``: 60 s cadence + 3x 68 s slow-poll timeouts
       (negative control: proves the ``240.0 s`` freshness abort invariant remains strictly intact).
    4. ``cadence_60s_thermal_stress_hysteresis``: 60 s cadence + mid-run thermal stress wave
       (positive control: proves hysteresis steps down from 32 to avoid an ``85.0 C`` breach
       and re-promotes after cooling).
    5. ``cadence_60s_overload_85c_control``: 60 s cadence + severe synthetic overload
       (negative control: proves the ``85.0 C`` thermal abort latches fail-closed to ``C=0``).
    """
    faults_2x = make_back_to_back_slow_poll_faults(
        start_poll_index=1,
        count=2,
        duration_s=slow_poll_duration_s,
        timed_out=True,
    )
    faults_3x = make_back_to_back_slow_poll_faults(
        start_poll_index=1,
        count=3,
        duration_s=slow_poll_duration_s,
        timed_out=True,
    )

    policy = ProgressiveHysteresisPolicy()
    nominal_load = WorkloadLoadProfile(per_slot_power_w=5.0, fan_mode="auto_ec")
    stress_load = WorkloadLoadProfile(
        per_slot_power_w=5.0,
        ambient_step_c=6.5,
        ambient_step_start_s=420.0,
        ambient_step_end_s=620.0,
        slot_power_surge_w=2.5,
        surge_start_s=420.0,
        surge_end_s=620.0,
        fan_mode="auto_ec",
    )
    overload_load = WorkloadLoadProfile(
        per_slot_power_w=16.0,
        fan_mode="locked_1680",
    )

    r_60_2x = simulate_cadence_and_hysteresis(
        TelemetryCadenceConfig(
            cadence_s=60.0,
            freshness_abort_s=FRESHNESS_ABORT_CEILING_S,
            nominal_poll_duration_s=nominal_poll_duration_s,
            faults=faults_2x,
        ),
        scenario_id="cadence_60s_back_to_back_68s",
        policy=policy,
        load=nominal_load,
        base_params=base_params,
        duration_s=duration_s,
        dt_s=dt_s,
    )
    r_120_2x = simulate_cadence_and_hysteresis(
        TelemetryCadenceConfig(
            cadence_s=120.0,
            freshness_abort_s=FRESHNESS_ABORT_CEILING_S,
            nominal_poll_duration_s=nominal_poll_duration_s,
            faults=faults_2x,
        ),
        scenario_id="cadence_120s_back_to_back_68s",
        policy=policy,
        load=nominal_load,
        base_params=base_params,
        duration_s=duration_s,
        dt_s=dt_s,
    )
    r_60_3x = simulate_cadence_and_hysteresis(
        TelemetryCadenceConfig(
            cadence_s=60.0,
            freshness_abort_s=FRESHNESS_ABORT_CEILING_S,
            nominal_poll_duration_s=nominal_poll_duration_s,
            faults=faults_3x,
        ),
        scenario_id="cadence_60s_triple_68s_freshness_control",
        policy=policy,
        load=nominal_load,
        base_params=base_params,
        duration_s=duration_s,
        dt_s=dt_s,
    )
    r_60_stress = simulate_cadence_and_hysteresis(
        TelemetryCadenceConfig(
            cadence_s=60.0,
            freshness_abort_s=FRESHNESS_ABORT_CEILING_S,
            nominal_poll_duration_s=nominal_poll_duration_s,
            faults=faults_2x,
        ),
        scenario_id="cadence_60s_thermal_stress_hysteresis",
        policy=policy,
        load=stress_load,
        base_params=base_params,
        duration_s=max(duration_s, 1140.0),
        dt_s=dt_s,
    )
    r_60_overload = simulate_cadence_and_hysteresis(
        TelemetryCadenceConfig(
            cadence_s=60.0,
            freshness_abort_s=FRESHNESS_ABORT_CEILING_S,
            nominal_poll_duration_s=nominal_poll_duration_s,
        ),
        scenario_id="cadence_60s_overload_85c_control",
        policy=policy,
        load=overload_load,
        base_params=base_params,
        duration_s=min(duration_s, 300.0),
        dt_s=dt_s,
    )

    return CadenceComparisonReport(
        cadence_60s_back_to_back_68s=r_60_2x,
        cadence_120s_back_to_back_68s=r_120_2x,
        cadence_60s_triple_68s_freshness_control=r_60_3x,
        cadence_60s_thermal_stress_hysteresis=r_60_stress,
        cadence_60s_overload_85c_control=r_60_overload,
        analytical_60s_2x68s_peak_age_s=analytical_worst_case_age_s(
            60.0, 2, slow_poll_duration_s, nominal_poll_duration_s, all_timed_out=True
        ),
        analytical_120s_2x68s_peak_age_s=analytical_worst_case_age_s(
            120.0, 2, slow_poll_duration_s, nominal_poll_duration_s, all_timed_out=True
        ),
        analytical_60s_3x68s_peak_age_s=analytical_worst_case_age_s(
            60.0, 3, slow_poll_duration_s, nominal_poll_duration_s, all_timed_out=True
        ),
        simulation_provenance=SIMULATION_LABEL,
        live_clearance_granted=False,
        electrical_clearance_status=ELECTRICAL_CLEARANCE_STATUS,
        live_mutations=LIVE_MUTATIONS,
    )
