"""Offline thermal scenario simulator for QBM1250 concurrency, fan curves, staggering,
and predictive hysteresis gating.

STRICTLY OFFLINE SIMULATION:
- Every scenario output and time-to-85 C curve point carries
  ``simulation_provenance = "SIMULATED_OFFLINE_NO_LIVE_CLEARANCE"`` and
  ``live_clearance_granted = False``.
- The 85.0 C hardware thermal ceiling is IMMUTABLE and can never be weakened.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .model import TwoNodeParams, analytical_two_node_step
from .safety import (
    HARD_STOP_CEILING_C,
    SIMULATION_LABEL,
    ThermalSafetyError,
    require_finite,
    require_hard_stop_ceiling,
    require_non_negative,
    require_positive,
    require_rpm,
)
from .telemetry import QbmTelemetryDataset, WorkloadPowerWaveform


@dataclass(frozen=True)
class AutoEcFanCurve:
    """Piecewise-linear Dell-style Auto-EC fan ramp curve with spin-up lag.

    Default breakpoints: 1,680 -> 3,200 -> 4,500 RPM.
    """

    rpm_idle: float = 1680.0
    rpm_mid: float = 3200.0
    rpm_high: float = 4500.0
    t_ramp_start_c: float = 58.0
    t_mid_c: float = 68.0
    t_high_c: float = 76.0
    tau_fan_s: float = 6.0

    def __post_init__(self) -> None:
        r0 = require_rpm(self.rpm_idle, "rpm_idle")
        r1 = require_rpm(self.rpm_mid, "rpm_mid")
        r2 = require_rpm(self.rpm_high, "rpm_high")
        if not (r0 <= r1 <= r2):
            raise ThermalSafetyError("Auto-EC fan curve RPMs must be monotonically non-decreasing")
        t0 = require_finite(self.t_ramp_start_c, "t_ramp_start_c")
        t1 = require_finite(self.t_mid_c, "t_mid_c")
        t2 = require_finite(self.t_high_c, "t_high_c")
        if not (t0 < t1 < t2):
            raise ThermalSafetyError("Auto-EC temperature breakpoints must be strictly increasing")
        require_positive(self.tau_fan_s, "tau_fan_s")

    def target_rpm(self, t_die_c: float) -> float:
        td = require_finite(t_die_c, "t_die_c")
        if td <= self.t_ramp_start_c:
            return self.rpm_idle
        if td <= self.t_mid_c:
            frac = (td - self.t_ramp_start_c) / (self.t_mid_c - self.t_ramp_start_c)
            return self.rpm_idle + frac * (self.rpm_mid - self.rpm_idle)
        if td <= self.t_high_c:
            frac = (td - self.t_mid_c) / (self.t_high_c - self.t_mid_c)
            return self.rpm_mid + frac * (self.rpm_high - self.rpm_mid)
        return self.rpm_high


@dataclass(frozen=True)
class PredictiveHysteresisGate:
    """Predictive hysteresis thermal admission/throttle/hard-stop gate.

    Thresholds:
    - ``admit_cap_c`` = 75.0 C (release 70.0 C): caps new concurrent slot admission
    - ``throttle_c``  = 82.0 C (release 77.0 C): throttles dynamic power to 35%
      (default ``throttle_power_scale=0.35``)
    - ``hard_stop_c`` = 85.0 C (IMMUTABLE ceiling; values > 85.0 C fail closed!)
    """

    admit_cap_c: float = 75.0
    admit_release_c: float = 70.0
    throttle_c: float = 82.0
    throttle_release_c: float = 77.0
    hard_stop_c: float = HARD_STOP_CEILING_C
    lookahead_s: float = 6.0
    admit_cap_power_scale: float = 0.65
    throttle_power_scale: float = 0.35

    def __post_init__(self) -> None:
        hs = require_hard_stop_ceiling(self.hard_stop_c)
        th = require_positive(self.throttle_c, "throttle_c")
        th_rel = require_positive(self.throttle_release_c, "throttle_release_c")
        ad = require_positive(self.admit_cap_c, "admit_cap_c")
        ad_rel = require_positive(self.admit_release_c, "admit_release_c")
        require_non_negative(self.lookahead_s, "lookahead_s")
        if not (ad_rel < ad < th < hs):
            raise ThermalSafetyError(
                f"Gate thresholds must satisfy admit_release ({ad_rel}) < admit_cap ({ad}) "
                f"< throttle ({th}) < hard_stop ({hs})"
            )
        if not (th_rel < th):
            raise ThermalSafetyError("throttle_release_c must be strictly below throttle_c")
        if not (0.0 < self.throttle_power_scale < self.admit_cap_power_scale <= 1.0):
            raise ThermalSafetyError("Gate power scales must satisfy 0 < throttle < admit <= 1")


@dataclass(frozen=True)
class ScenarioSpec:
    """Configuration for a single offline QBM1250 thermal simulation scenario."""

    scenario_id: str
    group: str
    label: str
    concurrency: str
    waveform_key: str
    fan_mode: str  # "locked_1680", "locked_5600", or "auto_ec"
    stagger_s: float = 0.0
    use_predictive_gate: bool = False
    t_amb_c: float = 25.0
    p_idle_w: float = 11.5
    duration_override_s: float | None = None
    dt_s: float = 0.5


@dataclass(frozen=True)
class ScenarioResult:
    """Result of one offline thermal scenario run (explicitly labeled non-clearance)."""

    scenario_id: str
    group: str
    label: str
    concurrency: str
    fan_mode: str
    stagger_s: float
    use_predictive_gate: bool
    hard_stop_ceiling_c: float
    t_amb_c: float
    t_die_init_c: float
    t_ch_init_c: float
    peak_t_die_c: float
    peak_t_ch_c: float
    final_t_die_c: float
    final_t_ch_c: float
    peak_power_w: float
    mean_power_w: float
    peak_rpm: float
    min_rpm: float
    breached_85c: bool
    time_to_85c_s: float | None
    time_above_75c_s: float
    time_above_82c_s: float
    gate_admit_cap_seconds: float
    gate_throttle_seconds: float
    gate_hard_stop_triggered: bool
    headroom_to_85c_c: float
    simulation_provenance: str
    live_clearance_granted: bool
    sampled_times_s: tuple[float, ...]
    sampled_t_die_c: tuple[float, ...]
    sampled_t_ch_c: tuple[float, ...]
    sampled_power_w: tuple[float, ...]
    sampled_rpm: tuple[float, ...]
    sampled_gate_state: tuple[str, ...]

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "group": self.group,
            "label": self.label,
            "concurrency": self.concurrency,
            "fan_mode": self.fan_mode,
            "stagger_s": self.stagger_s,
            "use_predictive_gate": self.use_predictive_gate,
            "hard_stop_ceiling_c": self.hard_stop_ceiling_c,
            "t_amb_c": self.t_amb_c,
            "t_die_init_c": round(self.t_die_init_c, 2),
            "t_ch_init_c": round(self.t_ch_init_c, 2),
            "peak_t_die_c": round(self.peak_t_die_c, 2),
            "peak_t_ch_c": round(self.peak_t_ch_c, 2),
            "final_t_die_c": round(self.final_t_die_c, 2),
            "final_t_ch_c": round(self.final_t_ch_c, 2),
            "peak_power_w": round(self.peak_power_w, 2),
            "mean_power_w": round(self.mean_power_w, 2),
            "peak_rpm": round(self.peak_rpm, 1),
            "min_rpm": round(self.min_rpm, 1),
            "breached_85c": self.breached_85c,
            "time_to_85c_s": round(self.time_to_85c_s, 2)
            if self.time_to_85c_s is not None
            else None,
            "time_above_75c_s": round(self.time_above_75c_s, 2),
            "time_above_82c_s": round(self.time_above_82c_s, 2),
            "gate_admit_cap_seconds": round(self.gate_admit_cap_seconds, 2),
            "gate_throttle_seconds": round(self.gate_throttle_seconds, 2),
            "gate_hard_stop_triggered": self.gate_hard_stop_triggered,
            "headroom_to_85c_c": round(self.headroom_to_85c_c, 2),
            "simulation_provenance": self.simulation_provenance,
            "live_clearance_granted": self.live_clearance_granted,
        }

    def to_full_dict(self) -> dict[str, Any]:
        doc = self.to_summary_dict()
        doc["trajectory"] = {
            "simulation_provenance": SIMULATION_LABEL,
            "live_clearance_granted": False,
            "times_s": [round(x, 2) for x in self.sampled_times_s],
            "t_die_c": [round(x, 2) for x in self.sampled_t_die_c],
            "t_ch_c": [round(x, 2) for x in self.sampled_t_ch_c],
            "power_w": [round(x, 2) for x in self.sampled_power_w],
            "rpm": [round(x, 1) for x in self.sampled_rpm],
            "gate_state": list(self.sampled_gate_state),
        }
        return doc


@dataclass(frozen=True)
class TimeTo85Point:
    """Single point on the simulated Time-to-85 C vs (P_pkg, RPM) map.

    Records ``first_85c_crossing_s`` (``time_to_85c_s``) when ``T_die`` first reaches
    the immutable ``HARD_STOP_CEILING_C = 85.0 C`` threshold, then continues RK4
    integration through the full ``horizon_s`` (e.g. ``1,800 s``) so
    ``unmitigated_horizon_peak_c`` (``peak_t_die_within_horizon_c``) reports the true
    unmitigated full-horizon peak temperature.
    """

    rpm: float
    power_w: float
    t_amb_c: float
    t_die_init_c: float
    t_die_steady_state_c: float
    horizon_s: float
    reaches_85c_within_horizon: bool
    time_to_85c_s: float | None
    peak_t_die_within_horizon_c: float
    simulation_provenance: str
    live_clearance_granted: bool

    @property
    def first_85c_crossing_s(self) -> float | None:
        """First crossing time [s] of the immutable 85.0 C ceiling (None if not reached)."""
        return self.time_to_85c_s

    @property
    def unmitigated_horizon_peak_c(self) -> float:
        """True full-horizon unmitigated peak T_die [C] over [0, horizon_s]."""
        return self.peak_t_die_within_horizon_c

    def to_dict(self) -> dict[str, Any]:
        t85_rounded = (
            round(self.time_to_85c_s, 2) if self.time_to_85c_s is not None else None
        )
        peak_rounded = round(self.peak_t_die_within_horizon_c, 2)
        return {
            "rpm": round(self.rpm, 1),
            "power_w": round(self.power_w, 1),
            "t_amb_c": round(self.t_amb_c, 2),
            "t_die_init_c": round(self.t_die_init_c, 2),
            "t_die_steady_state_c": round(self.t_die_steady_state_c, 2),
            "horizon_s": round(self.horizon_s, 1),
            "reaches_85c_within_horizon": self.reaches_85c_within_horizon,
            "first_85c_crossing_s": t85_rounded,
            "time_to_85c_s": t85_rounded,
            "unmitigated_horizon_peak_c": peak_rounded,
            "peak_t_die_within_horizon_c": peak_rounded,
            "simulation_provenance": self.simulation_provenance,
            "live_clearance_granted": self.live_clearance_granted,
        }


def _interp_waveform(wf: WorkloadPowerWaveform, t_s: float, p_idle_w: float) -> float:
    """Evaluate empirical power waveform delta above idle at time ``t_s`` (>=0)."""
    if t_s < 0.0 or t_s > wf.duration_s:
        return 0.0
    ts = wf.offset_s
    ps = wf.pkg_w
    if not ts:
        return 0.0
    if t_s <= ts[0]:
        raw = ps[0]
    elif t_s >= ts[-1]:
        raw = ps[-1]
    else:
        lo, hi = 0, len(ts) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if ts[mid] < t_s:
                lo = mid + 1
            else:
                hi = mid
        t0, p0 = ts[lo - 1], ps[lo - 1]
        t1, p1 = ts[lo], ps[lo]
        raw = p0 if t1 == t0 else p0 + (p1 - p0) * (t_s - t0) / (t1 - t0)
    return max(0.0, raw - wf.idle_pkg_w)


def _staggered_power(
    wf: WorkloadPowerWaveform,
    t_s: float,
    stagger_s: float,
    p_idle_w: float,
) -> float:
    """Energy-conserving staggered burst power profile for 2-slot jobs (or unstaggered).

    When ``stagger_s > 0``, splits dynamic incremental power ΔP(t) into two equal
    half-streams offset by ``stagger_s`` seconds, conserving exact total joules.
    """
    if stagger_s <= 0.0:
        return p_idle_w + _interp_waveform(wf, t_s, p_idle_w)
    d1 = _interp_waveform(wf, t_s, p_idle_w)
    d2 = _interp_waveform(wf, t_s - stagger_s, p_idle_w)
    return p_idle_w + 0.5 * (d1 + d2)


def simulate_scenario(
    params: TwoNodeParams,
    waveform: WorkloadPowerWaveform,
    spec: ScenarioSpec,
    *,
    fan_curve: AutoEcFanCurve | None = None,
    gate: PredictiveHysteresisGate | None = None,
) -> ScenarioResult:
    """Run one deterministic offline 2-node thermal scenario with RK4 integration."""
    dt = require_positive(spec.dt_s, "dt_s")
    t_amb = require_finite(spec.t_amb_c, "t_amb_c")
    p_idle = require_non_negative(spec.p_idle_w, "p_idle_w")
    stagger_s = require_non_negative(spec.stagger_s, "stagger_s")
    curve = fan_curve or AutoEcFanCurve()
    active_gate = gate or PredictiveHysteresisGate()
    # Always verify immutable 85 C ceiling
    hard_stop_c = require_hard_stop_ceiling(active_gate.hard_stop_c)

    if spec.fan_mode == "locked_1680":
        init_rpm = 1680.0
    elif spec.fan_mode == "locked_5600":
        init_rpm = 5601.71
    elif spec.fan_mode == "auto_ec":
        init_rpm = curve.rpm_idle
    else:
        raise ThermalSafetyError(f"Unsupported fan_mode: {spec.fan_mode!r}")

    # Steady-state idle initialization at the active fan's idle speed (captures chassis heat-soak!)
    td, tc = params.steady_state_temps(p_idle, init_rpm, t_amb)
    rpm = init_rpm
    t_die_init = td
    t_ch_init = tc

    base_dur = spec.duration_override_s if spec.duration_override_s is not None else (
        waveform.duration_s + stagger_s + 30.0
    )
    dur = require_positive(base_dur, "duration_s")
    n_steps = max(1, math.ceil(dur / dt))

    inv_cd = 1.0 / params.c_die
    inv_cc = 1.0 / params.c_ch
    inv_rdc = 1.0 / params.r_dc
    r_da_law = params.r_da_law()
    r_ca_law = params.r_ca_law()

    gate_state = "NORMAL"
    hard_stop_latched = False
    peak_td = td
    peak_tc = tc
    peak_p = p_idle
    p_sum = 0.0
    peak_rpm = rpm
    min_rpm = rpm
    time_to_85: float | None = 0.0 if td >= hard_stop_c else None
    t_above_75 = 0.0
    t_above_82 = 0.0
    t_admit_cap = 0.0
    t_throttle = 0.0

    # Downsample output trajectory cleanly to ~1-2 s resolution for JSON/SVG compactness
    stride = max(1, round(max(1.0, dur / 240.0) / dt))
    out_t = [0.0]
    out_td = [td]
    out_tc = [tc]
    out_p = [p_idle]
    out_rpm = [rpm]
    out_gate = [gate_state]

    def _effective_power(t_eval: float, state_name: str) -> float:
        raw_p = _staggered_power(waveform, t_eval, stagger_s, p_idle)
        dyn = max(0.0, raw_p - p_idle)
        if not spec.use_predictive_gate:
            return raw_p
        if state_name == "HARD_STOP":
            return p_idle
        if state_name == "THROTTLE":
            return p_idle + active_gate.throttle_power_scale * dyn
        if state_name == "ADMIT_CAP":
            return p_idle + active_gate.admit_cap_power_scale * dyn
        return raw_p

    def _deriv(y_d: float, y_c: float, y_rpm: float, p_val: float) -> tuple[float, float, float]:
        r_da = r_da_law.evaluate(y_rpm)
        r_ca = r_ca_law.evaluate(y_rpm)
        q_dc = (y_d - y_c) * inv_rdc
        dd = (p_val - q_dc - (y_d - t_amb) / r_da) * inv_cd
        dc = (q_dc - (y_c - t_amb) / r_ca) * inv_cc
        if spec.fan_mode == "auto_ec":
            dr = (curve.target_rpm(y_d) - y_rpm) / curve.tau_fan_s
        else:
            dr = 0.0
        return dd, dc, dr

    for step in range(n_steps):
        t = step * dt
        # Model-predictive 2-node RC lookahead over gate.lookahead_s (no linear-tangent overshoot!)
        p_nom = _staggered_power(waveform, t, stagger_s, p_idle)
        if active_gate.lookahead_s > 0.0:
            t_pred, _ = analytical_two_node_step(
                params, active_gate.lookahead_s, td, tc, p_nom, rpm, t_amb
            )
        else:
            t_pred = td

        # Update predictive hysteresis gate state (85.0 C hard stop is immutable!)
        if spec.use_predictive_gate:
            if hard_stop_latched or td >= hard_stop_c:
                gate_state = "HARD_STOP"
                hard_stop_latched = True
            elif gate_state == "THROTTLE":
                if td <= active_gate.throttle_release_c and t_pred < active_gate.throttle_c:
                    gate_state = "ADMIT_CAP" if td > active_gate.admit_release_c else "NORMAL"
            elif td >= active_gate.throttle_c or t_pred >= active_gate.throttle_c:
                gate_state = "THROTTLE"
            elif gate_state == "ADMIT_CAP":
                if td <= active_gate.admit_release_c and t_pred < active_gate.admit_cap_c:
                    gate_state = "NORMAL"
            elif td >= active_gate.admit_cap_c or t_pred >= active_gate.admit_cap_c:
                gate_state = "ADMIT_CAP"

        p_a = _effective_power(t, gate_state)
        p_m = _effective_power(t + 0.5 * dt, gate_state)
        p_b = _effective_power(t + dt, gate_state)

        k1d, k1c, k1r = _deriv(td, tc, rpm, p_a)
        k2d, k2c, k2r = _deriv(
            td + 0.5 * dt * k1d, tc + 0.5 * dt * k1c, max(600.0, rpm + 0.5 * dt * k1r), p_m
        )
        k3d, k3c, k3r = _deriv(
            td + 0.5 * dt * k2d, tc + 0.5 * dt * k2c, max(600.0, rpm + 0.5 * dt * k2r), p_m
        )
        k4d, k4c, k4r = _deriv(
            td + dt * k3d, tc + dt * k3c, max(600.0, rpm + dt * k3r), p_b
        )

        td_prev = td
        td = require_finite(td + (dt / 6.0) * (k1d + 2.0 * k2d + 2.0 * k3d + k4d), "T_die")
        tc = require_finite(tc + (dt / 6.0) * (k1c + 2.0 * k2c + 2.0 * k3c + k4c), "T_ch")
        rpm = require_rpm(rpm + (dt / 6.0) * (k1r + 2.0 * k2r + 2.0 * k3r + k4r), "RPM")

        t_next = (step + 1) * dt
        if time_to_85 is None and td >= hard_stop_c:
            # Linear crossing interpolation inside step
            frac = (hard_stop_c - td_prev) / max(td - td_prev, 1e-9)
            time_to_85 = t + max(0.0, min(1.0, frac)) * dt

        if spec.use_predictive_gate and td >= hard_stop_c:
            hard_stop_latched = True
            gate_state = "HARD_STOP"

        peak_td = max(peak_td, td)
        peak_tc = max(peak_tc, tc)
        peak_p = max(peak_p, p_a, p_b)
        p_sum += 0.5 * (p_a + p_b) * dt
        peak_rpm = max(peak_rpm, rpm)
        min_rpm = min(min_rpm, rpm)
        if td >= 75.0:
            t_above_75 += dt
        if td >= 82.0:
            t_above_82 += dt
        if gate_state == "ADMIT_CAP":
            t_admit_cap += dt
        elif gate_state == "THROTTLE":
            t_throttle += dt

        if (step + 1) % stride == 0 or step == n_steps - 1:
            out_t.append(t_next)
            out_td.append(td)
            out_tc.append(tc)
            out_p.append(p_b)
            out_rpm.append(rpm)
            out_gate.append(gate_state)

    return ScenarioResult(
        scenario_id=spec.scenario_id,
        group=spec.group,
        label=spec.label,
        concurrency=spec.concurrency,
        fan_mode=spec.fan_mode,
        stagger_s=stagger_s,
        use_predictive_gate=spec.use_predictive_gate,
        hard_stop_ceiling_c=hard_stop_c,
        t_amb_c=t_amb,
        t_die_init_c=t_die_init,
        t_ch_init_c=t_ch_init,
        peak_t_die_c=peak_td,
        peak_t_ch_c=peak_tc,
        final_t_die_c=td,
        final_t_ch_c=tc,
        peak_power_w=peak_p,
        mean_power_w=p_sum / dur,
        peak_rpm=peak_rpm,
        min_rpm=min_rpm,
        breached_85c=(peak_td >= hard_stop_c),
        time_to_85c_s=time_to_85,
        time_above_75c_s=t_above_75,
        time_above_82c_s=t_above_82,
        gate_admit_cap_seconds=t_admit_cap,
        gate_throttle_seconds=t_throttle,
        gate_hard_stop_triggered=hard_stop_latched,
        headroom_to_85c_c=hard_stop_c - peak_td,
        simulation_provenance=SIMULATION_LABEL,
        live_clearance_granted=False,
        sampled_times_s=tuple(out_t),
        sampled_t_die_c=tuple(out_td),
        sampled_t_ch_c=tuple(out_tc),
        sampled_power_w=tuple(out_p),
        sampled_rpm=tuple(out_rpm),
        sampled_gate_state=tuple(out_gate),
    )


def compute_time_to_85_map(
    params: TwoNodeParams,
    *,
    rpms: tuple[float, ...] = (1680.0, 3200.0, 4500.0, 5600.0),
    powers_w: tuple[float, ...] = (
        25.0,
        30.0,
        35.0,
        40.0,
        45.0,
        50.0,
        55.0,
        60.0,
        65.0,
        70.0,
        75.0,
        80.0,
    ),
    t_amb_c: float = 25.0,
    p_idle_w: float = 11.5,
    horizon_s: float = 1800.0,
    dt_s: float = 0.5,
) -> tuple[TimeTo85Point, ...]:
    """Simulate time-to-85 C and full-horizon unmitigated peak under constant power step (offline).

    Records the first ``>= 85.0 C`` crossing time (``first_85c_crossing_s`` / ``time_to_85c_s``)
    and continues RK4 integration through the full ``horizon_s`` so
    ``unmitigated_horizon_peak_c`` / ``peak_t_die_within_horizon_c`` reports the true
    full-horizon unmitigated peak temperature. ``HARD_STOP_CEILING_C = 85.0 C`` is immutable.
    """
    ta = require_finite(t_amb_c, "t_amb_c")
    p_idle = require_non_negative(p_idle_w, "p_idle_w")
    hor = require_positive(horizon_s, "horizon_s")
    dt = require_positive(dt_s, "dt_s")
    n_steps = max(1, math.ceil(hor / dt))

    inv_cd = 1.0 / params.c_die
    inv_cc = 1.0 / params.c_ch
    inv_rdc = 1.0 / params.r_dc

    out: list[TimeTo85Point] = []
    for rpm in rpms:
        rpm_val = require_rpm(rpm, "rpm")
        inv_rda = 1.0 / params.r_da(rpm_val)
        inv_rca = 1.0 / params.r_ca(rpm_val)
        td0, tc0 = params.steady_state_temps(p_idle, rpm_val, ta)
        for p_w in powers_w:
            p_val = require_non_negative(p_w, "power_w")
            td_ss, _ = params.steady_state_temps(p_val, rpm_val, ta)
            td, tc = td0, tc0
            t85: float | None = 0.0 if td >= HARD_STOP_CEILING_C else None
            peak_td = td
            t_cur = 0.0
            for step in range(n_steps):
                t_next = hor if step == n_steps - 1 else (step + 1) * dt
                h = t_next - t_cur
                if h <= 0.0:
                    break
                qdc = (td - tc) * inv_rdc
                k1d = (p_val - qdc - (td - ta) * inv_rda) * inv_cd
                k1c = (qdc - (tc - ta) * inv_rca) * inv_cc

                yd, yc = td + 0.5 * h * k1d, tc + 0.5 * h * k1c
                qdc = (yd - yc) * inv_rdc
                k2d = (p_val - qdc - (yd - ta) * inv_rda) * inv_cd
                k2c = (qdc - (yc - ta) * inv_rca) * inv_cc

                yd, yc = td + 0.5 * h * k2d, tc + 0.5 * h * k2c
                qdc = (yd - yc) * inv_rdc
                k3d = (p_val - qdc - (yd - ta) * inv_rda) * inv_cd
                k3c = (qdc - (yc - ta) * inv_rca) * inv_cc

                yd, yc = td + h * k3d, tc + h * k3c
                qdc = (yd - yc) * inv_rdc
                k4d = (p_val - qdc - (yd - ta) * inv_rda) * inv_cd
                k4c = (qdc - (yc - ta) * inv_rca) * inv_cc

                td_prev = td
                td += (h / 6.0) * (k1d + 2.0 * k2d + 2.0 * k3d + k4d)
                tc += (h / 6.0) * (k1c + 2.0 * k2c + 2.0 * k3c + k4c)
                if t85 is None and td >= HARD_STOP_CEILING_C:
                    frac = (HARD_STOP_CEILING_C - td_prev) / max(td - td_prev, 1e-9)
                    t85 = t_cur + max(0.0, min(1.0, frac)) * h
                if td > peak_td:
                    peak_td = td
                t_cur = t_next

            require_finite(td, "T_die")
            require_finite(tc, "T_ch")
            out.append(
                TimeTo85Point(
                    rpm=rpm_val,
                    power_w=p_val,
                    t_amb_c=ta,
                    t_die_init_c=td0,
                    t_die_steady_state_c=td_ss,
                    horizon_s=hor,
                    reaches_85c_within_horizon=(t85 is not None),
                    time_to_85c_s=t85,
                    peak_t_die_within_horizon_c=peak_td,
                    simulation_provenance=SIMULATION_LABEL,
                    live_clearance_granted=False,
                )
            )
    return tuple(out)


def default_scenario_specs() -> tuple[ScenarioSpec, ...]:
    """Standard Proposal F2 scenario comparison suite (a) locked 1680 RPM vs (b) mitigated."""
    return (
        # (a) Locked manual pwm1=128 (~1,680 RPM) at C=16, C=8, C=4, C=1 (+ Q74 exact burst)
        ScenarioSpec(
            scenario_id="locked_1680_q74_burst",
            group="a_locked_pwm128_1680rpm",
            label="Locked 1680 RPM — Q74 PR#996 C=16 Burst (bm-qbm01)",
            concurrency="C=16 (Q74 trip)",
            waveform_key="Q74_BURST",
            fan_mode="locked_1680",
            stagger_s=0.0,
            use_predictive_gate=False,
        ),
        ScenarioSpec(
            scenario_id="locked_1680_c16",
            group="a_locked_pwm128_1680rpm",
            label="Locked 1680 RPM — C=16 (Q71, 2 slots/host)",
            concurrency="C=16",
            waveform_key="C16",
            fan_mode="locked_1680",
            stagger_s=0.0,
            use_predictive_gate=False,
        ),
        ScenarioSpec(
            scenario_id="locked_1680_c8",
            group="a_locked_pwm128_1680rpm",
            label="Locked 1680 RPM — C=8 (Q70, 1 slot/host)",
            concurrency="C=8",
            waveform_key="C8",
            fan_mode="locked_1680",
            stagger_s=0.0,
            use_predictive_gate=False,
        ),
        ScenarioSpec(
            scenario_id="locked_1680_c4",
            group="a_locked_pwm128_1680rpm",
            label="Locked 1680 RPM — C=4 (Q69, 1 slot/host)",
            concurrency="C=4",
            waveform_key="C4",
            fan_mode="locked_1680",
            stagger_s=0.0,
            use_predictive_gate=False,
        ),
        ScenarioSpec(
            scenario_id="locked_1680_c1",
            group="a_locked_pwm128_1680rpm",
            label="Locked 1680 RPM — C=1 (F1, 17.6 min long soak)",
            concurrency="C=1",
            waveform_key="C1",
            fan_mode="locked_1680",
            stagger_s=0.0,
            use_predictive_gate=False,
        ),
        # Reference baseline: Locked pwm1=255 (5,600 RPM)
        ScenarioSpec(
            scenario_id="ref_locked_5600_c16",
            group="reference_locked_5600rpm",
            label="Ref Locked 5600 RPM — C=16 (Q71 baseline)",
            concurrency="C=16",
            waveform_key="C16",
            fan_mode="locked_5600",
            stagger_s=0.0,
            use_predictive_gate=False,
        ),
        ScenarioSpec(
            scenario_id="ref_locked_5600_q74_burst",
            group="reference_locked_5600rpm",
            label="Ref Locked 5600 RPM — Q74 PR#996 Burst counterfactual",
            concurrency="C=16 (Q74 trip)",
            waveform_key="Q74_BURST",
            fan_mode="locked_5600",
            stagger_s=0.0,
            use_predictive_gate=False,
        ),
        # (b) Auto-EC fan ramp (1680->3200->4500 RPM) + stagger + predictive hysteresis gate
        ScenarioSpec(
            scenario_id="auto_ec_c16_unstaggered",
            group="b_auto_ec_stagger_gate",
            label="Auto-EC (1680->3200->4500) — C=16 unstaggered",
            concurrency="C=16",
            waveform_key="C16",
            fan_mode="auto_ec",
            stagger_s=0.0,
            use_predictive_gate=False,
        ),
        ScenarioSpec(
            scenario_id="auto_ec_c8",
            group="b_auto_ec_stagger_gate",
            label="Auto-EC (1680->3200->4500) — C=8",
            concurrency="C=8",
            waveform_key="C8",
            fan_mode="auto_ec",
            stagger_s=0.0,
            use_predictive_gate=False,
        ),
        ScenarioSpec(
            scenario_id="auto_ec_c4",
            group="b_auto_ec_stagger_gate",
            label="Auto-EC (1680->3200->4500) — C=4",
            concurrency="C=4",
            waveform_key="C4",
            fan_mode="auto_ec",
            stagger_s=0.0,
            use_predictive_gate=False,
        ),
        ScenarioSpec(
            scenario_id="auto_ec_c1",
            group="b_auto_ec_stagger_gate",
            label="Auto-EC (1680->3200->4500) — C=1 (17.6 min soak)",
            concurrency="C=1",
            waveform_key="C1",
            fan_mode="auto_ec",
            stagger_s=0.0,
            use_predictive_gate=False,
        ),
        ScenarioSpec(
            scenario_id="auto_ec_c16_stagger15",
            group="b_auto_ec_stagger_gate",
            label="Auto-EC + Stagger +15s — C=16",
            concurrency="C=16",
            waveform_key="C16",
            fan_mode="auto_ec",
            stagger_s=15.0,
            use_predictive_gate=False,
        ),
        ScenarioSpec(
            scenario_id="auto_ec_c16_stagger30",
            group="b_auto_ec_stagger_gate",
            label="Auto-EC + Stagger +30s — C=16",
            concurrency="C=16",
            waveform_key="C16",
            fan_mode="auto_ec",
            stagger_s=30.0,
            use_predictive_gate=False,
        ),
        ScenarioSpec(
            scenario_id="auto_ec_c16_stagger15_gate",
            group="b_auto_ec_stagger_gate",
            label="Auto-EC + Stagger +15s + Predictive Gate (75/82/85C) — C=16",
            concurrency="C=16",
            waveform_key="C16",
            fan_mode="auto_ec",
            stagger_s=15.0,
            use_predictive_gate=True,
        ),
        ScenarioSpec(
            scenario_id="auto_ec_c16_stagger30_gate",
            group="b_auto_ec_stagger_gate",
            label="Auto-EC + Stagger +30s + Predictive Gate (75/82/85C) — C=16",
            concurrency="C=16",
            waveform_key="C16",
            fan_mode="auto_ec",
            stagger_s=30.0,
            use_predictive_gate=True,
        ),
        ScenarioSpec(
            scenario_id="auto_ec_q74_burst_stagger15_gate",
            group="b_auto_ec_stagger_gate",
            label="Auto-EC + Stagger +15s + Predictive Gate (75/82/85C) — Q74 Burst",
            concurrency="C=16 (Q74 trip)",
            waveform_key="Q74_BURST",
            fan_mode="auto_ec",
            stagger_s=15.0,
            use_predictive_gate=True,
        ),
        ScenarioSpec(
            scenario_id="locked_1680_c16_gate_only",
            group="b_auto_ec_stagger_gate",
            label="Fail-safe: Locked 1680 RPM + Predictive Gate (75/82/85C) — C=16",
            concurrency="C=16",
            waveform_key="C16",
            fan_mode="locked_1680",
            stagger_s=0.0,
            use_predictive_gate=True,
        ),
    )


def run_scenario_suite(
    params: TwoNodeParams,
    dataset: QbmTelemetryDataset,
    *,
    specs: tuple[ScenarioSpec, ...] | None = None,
    fan_curve: AutoEcFanCurve | None = None,
    gate: PredictiveHysteresisGate | None = None,
) -> tuple[tuple[ScenarioResult, ...], tuple[TimeTo85Point, ...]]:
    """Run all offline scenarios and the time-to-85 C parametric sweep."""
    use_specs = specs or default_scenario_specs()
    results = tuple(
        simulate_scenario(
            params,
            dataset.workload_waveforms[s.waveform_key],
            s,
            fan_curve=fan_curve,
            gate=gate,
        )
        for s in use_specs
    )
    t85_map = compute_time_to_85_map(params)
    return results, t85_map
