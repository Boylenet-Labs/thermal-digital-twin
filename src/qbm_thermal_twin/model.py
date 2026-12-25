"""Lumped-capacitance 1-node & 2-node (die + chassis heat-soak) RC thermal ODE models.

Governing 2-node ODEs:
    C_die * dT_die/dt = P_pkg(t) - (T_die - T_ch)/R_dc - (T_die - T_amb)/R_da(RPM)
    C_ch  * dT_ch/dt  = (T_die - T_ch)/R_dc - (T_ch - T_amb)/R_ca(RPM)

Governing 1-node ODE reduction (no chassis heat-soak node):
    C_die * dT_die/dt = P_pkg(t) - (T_die - T_amb)/R_da(RPM)

Airflow-dependent convective thermal resistance law:
    R_th(RPM) = R_inf + R_0 * (RPM_ref / max(RPM, RPM_min)) ** alpha

Pure Python stdlib only (no numpy/scipy). All integration uses classical 4th-order
Runge-Kutta (RK4) with fail-closed validation on all physical inputs.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass

from .safety import (
    ThermalSafetyError,
    require_finite,
    require_non_negative,
    require_positive,
    require_rpm,
)

PowerFn = Callable[[float], float]
RpmFn = Callable[[float, float, float], float]
AmbientFn = Callable[[float], float]


@dataclass(frozen=True)
class FanResistanceLaw:
    """Power-law fan thermal resistance: R_inf + R_0 * (RPM_ref / max(RPM, RPM_min))^alpha."""

    r_inf: float
    r_0: float
    alpha: float
    rpm_ref: float = 5600.0
    rpm_min: float = 600.0

    def __post_init__(self) -> None:
        r_inf = require_non_negative(self.r_inf, "r_inf")
        r_0 = require_non_negative(self.r_0, "r_0")
        if r_inf + r_0 <= 0.0:
            raise ThermalSafetyError("r_inf + r_0 must be strictly positive")
        require_non_negative(self.alpha, "alpha")
        require_positive(self.rpm_ref, "rpm_ref")
        require_positive(self.rpm_min, "rpm_min")

    def evaluate(self, rpm: float) -> float:
        """Compute thermal resistance [K/W] at fan speed ``rpm`` (fail-closed if rpm <= 0)."""
        rpm_val = require_rpm(rpm, "rpm")
        eff_rpm = max(rpm_val, self.rpm_min)
        res = self.r_inf + self.r_0 * ((self.rpm_ref / eff_rpm) ** self.alpha)
        return require_positive(res, "R_th")


@dataclass(frozen=True)
class OneNodeParams:
    """Parameters for the 1-node lumped-capacitance RC thermal model."""

    c_die: float
    r_da_inf: float
    r_da_0: float
    alpha: float
    rpm_ref: float = 5600.0
    rpm_min: float = 600.0

    def __post_init__(self) -> None:
        require_positive(self.c_die, "c_die")
        # Delegate resistance law validation
        _ = self.r_da_law()

    def r_da_law(self) -> FanResistanceLaw:
        return FanResistanceLaw(
            r_inf=self.r_da_inf,
            r_0=self.r_da_0,
            alpha=self.alpha,
            rpm_ref=self.rpm_ref,
            rpm_min=self.rpm_min,
        )

    def r_da(self, rpm: float) -> float:
        return self.r_da_law().evaluate(rpm)

    def steady_state_temp(self, power_w: float, rpm: float, t_amb: float) -> float:
        p = require_non_negative(power_w, "power_w")
        ta = require_finite(t_amb, "t_amb")
        return ta + p * self.r_da(rpm)

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class TwoNodeParams:
    """Parameters for the 2-node (die + chassis heat-soak) RC thermal model."""

    c_die: float
    c_ch: float
    r_dc: float
    r_da_inf: float
    r_da_0: float
    r_ca_inf: float
    r_ca_0: float
    alpha: float
    rpm_ref: float = 5600.0
    rpm_min: float = 600.0

    def __post_init__(self) -> None:
        require_positive(self.c_die, "c_die")
        require_positive(self.c_ch, "c_ch")
        require_positive(self.r_dc, "r_dc")
        _ = self.r_da_law()
        _ = self.r_ca_law()

    def r_da_law(self) -> FanResistanceLaw:
        return FanResistanceLaw(
            r_inf=self.r_da_inf,
            r_0=self.r_da_0,
            alpha=self.alpha,
            rpm_ref=self.rpm_ref,
            rpm_min=self.rpm_min,
        )

    def r_ca_law(self) -> FanResistanceLaw:
        return FanResistanceLaw(
            r_inf=self.r_ca_inf,
            r_0=self.r_ca_0,
            alpha=self.alpha,
            rpm_ref=self.rpm_ref,
            rpm_min=self.rpm_min,
        )

    def r_da(self, rpm: float) -> float:
        return self.r_da_law().evaluate(rpm)

    def r_ca(self, rpm: float) -> float:
        return self.r_ca_law().evaluate(rpm)

    def r_steady_state(self, rpm: float) -> float:
        """Effective steady-state die-to-ambient thermal resistance [K/W]."""
        r_da = self.r_da(rpm)
        r_ca = self.r_ca(rpm)
        return 1.0 / ((1.0 / r_da) + (1.0 / (self.r_dc + r_ca)))

    def r_fast_transient(self, rpm: float) -> float:
        """Short-burst incremental thermal resistance seen by die before chassis heats [K/W]."""
        r_da = self.r_da(rpm)
        return 1.0 / ((1.0 / self.r_dc) + (1.0 / r_da))

    def steady_state_temps(self, power_w: float, rpm: float, t_amb: float) -> tuple[float, float]:
        """Return exact steady-state ``(T_die_ss, T_ch_ss)`` for constant power, RPM, ambient."""
        p = require_non_negative(power_w, "power_w")
        ta = require_finite(t_amb, "t_amb")
        r_ca = self.r_ca(rpm)
        r_ss = self.r_steady_state(rpm)
        t_die_ss = ta + p * r_ss
        t_ch_ss = ta + (t_die_ss - ta) * (r_ca / (self.r_dc + r_ca))
        return t_die_ss, t_ch_ss

    def eigenvalues(self, rpm: float) -> tuple[float, float]:
        """Exact negative real eigenvalues ``(lambda_fast, lambda_slow)`` [1/s] of 2-node A."""
        r_da = self.r_da(rpm)
        r_ca = self.r_ca(rpm)
        a11 = -((1.0 / self.r_dc) + (1.0 / r_da)) / self.c_die
        a12 = 1.0 / (self.c_die * self.r_dc)
        a21 = 1.0 / (self.c_ch * self.r_dc)
        a22 = -((1.0 / self.r_dc) + (1.0 / r_ca)) / self.c_ch
        disc = math.sqrt((a11 - a22) ** 2 + 4.0 * a12 * a21)
        lam_fast = 0.5 * ((a11 + a22) - disc)
        lam_slow = 0.5 * ((a11 + a22) + disc)
        return lam_fast, lam_slow

    def time_constants_s(self, rpm: float) -> tuple[float, float]:
        """Exact modal time constants ``(tau_fast_s, tau_slow_s)`` [s] at fan speed ``rpm``."""
        lam_fast, lam_slow = self.eigenvalues(rpm)
        return -1.0 / lam_fast, -1.0 / lam_slow

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class TrajectoryResult:
    """Output of an RK4 ODE integration run."""

    times_s: tuple[float, ...]
    t_die_c: tuple[float, ...]
    t_ch_c: tuple[float, ...]
    power_w: tuple[float, ...]
    rpm: tuple[float, ...]
    t_amb_c: tuple[float, ...]


@dataclass(frozen=True)
class EnergyBalanceReport:
    """Integrated first-law thermal energy balance check over a simulated trajectory."""

    energy_in_j: float
    delta_stored_die_j: float
    delta_stored_ch_j: float
    energy_dissipated_da_j: float
    energy_dissipated_ca_j: float
    residual_j: float
    relative_error: float


def analytical_one_node_step(
    params: OneNodeParams,
    t_s: float,
    t0_c: float,
    power_w: float,
    rpm: float,
    t_amb_c: float,
) -> float:
    """Exact closed-form exponential step response for the 1-node RC ODE."""
    t_val = require_non_negative(t_s, "t_s")
    t0 = require_finite(t0_c, "t0_c")
    p = require_non_negative(power_w, "power_w")
    ta = require_finite(t_amb_c, "t_amb_c")
    r_eff = params.r_da(rpm)
    tau = params.c_die * r_eff
    t_ss = ta + p * r_eff
    return t_ss + (t0 - t_ss) * math.exp(-t_val / tau)


def analytical_two_node_step(
    params: TwoNodeParams,
    t_s: float,
    t_die0_c: float,
    t_ch0_c: float,
    power_w: float,
    rpm: float,
    t_amb_c: float,
) -> tuple[float, float]:
    """Exact closed-form matrix-exponential step response for the 2-node RC ODE.

    Uses Sylvester's closed-form formula for exp(A*t) on the 2x2 real-eigenvalue
    system with constant P_pkg, RPM, and T_amb.
    """
    t_val = require_non_negative(t_s, "t_s")
    td0 = require_finite(t_die0_c, "t_die0_c")
    tc0 = require_finite(t_ch0_c, "t_ch0_c")
    p = require_non_negative(power_w, "power_w")
    ta = require_finite(t_amb_c, "t_amb_c")

    r_da = params.r_da(rpm)
    r_ca = params.r_ca(rpm)
    td_ss, tc_ss = params.steady_state_temps(p, rpm, ta)
    u1_0 = td0 - td_ss
    u2_0 = tc0 - tc_ss

    a11 = -((1.0 / params.r_dc) + (1.0 / r_da)) / params.c_die
    a12 = 1.0 / (params.c_die * params.r_dc)
    a21 = 1.0 / (params.c_ch * params.r_dc)
    a22 = -((1.0 / params.r_dc) + (1.0 / r_ca)) / params.c_ch

    disc = math.sqrt((a11 - a22) ** 2 + 4.0 * a12 * a21)
    lam1 = 0.5 * ((a11 + a22) + disc)
    lam2 = 0.5 * ((a11 + a22) - disc)
    e1 = math.exp(lam1 * t_val)
    e2 = math.exp(lam2 * t_val)

    c_a = (e1 - e2) / (lam1 - lam2)
    c_i = (lam1 * e2 - lam2 * e1) / (lam1 - lam2)

    m11 = c_a * a11 + c_i
    m12 = c_a * a12
    m21 = c_a * a21
    m22 = c_a * a22 + c_i

    u1 = m11 * u1_0 + m12 * u2_0
    u2 = m21 * u1_0 + m22 * u2_0
    return td_ss + u1, tc_ss + u2


def integrate_one_node_rk4(
    params: OneNodeParams,
    duration_s: float,
    dt_s: float,
    t_die0_c: float,
    power_fn: PowerFn,
    rpm_fn: RpmFn,
    t_amb_fn: AmbientFn,
) -> TrajectoryResult:
    """Integrate the 1-node RC thermal ODE over ``[0, duration_s]`` with RK4."""
    dur = require_non_negative(duration_s, "duration_s")
    dt = require_positive(dt_s, "dt_s")
    td = require_finite(t_die0_c, "t_die0_c")

    n_steps = max(0, round(dur / dt))
    if n_steps == 0 and dur > 0.0:
        n_steps = 1

    inv_c = 1.0 / params.c_die
    r_law = params.r_da_law()

    t = 0.0
    p0 = require_non_negative(power_fn(0.0), "P_pkg(0)")
    ta0 = require_finite(t_amb_fn(0.0), "T_amb(0)")
    rpm0 = require_rpm(rpm_fn(0.0, td, ta0), "RPM(0)")

    times = [0.0]
    td_hist = [td]
    tc_hist = [ta0]
    p_hist = [p0]
    rpm_hist = [rpm0]
    ta_hist = [ta0]

    for step in range(n_steps):
        t_next = dur if step == n_steps - 1 else (step + 1) * dt
        h = t_next - t
        if h <= 0.0:
            break
        t_mid = t + 0.5 * h

        p_a = require_non_negative(power_fn(t), "P_pkg(t)")
        p_m = require_non_negative(power_fn(t_mid), "P_pkg(t_mid)")
        p_b = require_non_negative(power_fn(t_next), "P_pkg(t_next)")

        ta_a = require_finite(t_amb_fn(t), "T_amb(t)")
        ta_m = require_finite(t_amb_fn(t_mid), "T_amb(t_mid)")
        ta_b = require_finite(t_amb_fn(t_next), "T_amb(t_next)")

        rpm_a = require_rpm(rpm_fn(t, td, ta_a), "RPM(t)")
        r_a = r_law.evaluate(rpm_a)
        k1 = (p_a - (td - ta_a) / r_a) * inv_c

        y2 = td + 0.5 * h * k1
        r_2 = r_law.evaluate(require_rpm(rpm_fn(t_mid, y2, ta_m), "RPM(t_mid)"))
        k2 = (p_m - (y2 - ta_m) / r_2) * inv_c

        y3 = td + 0.5 * h * k2
        r_3 = r_law.evaluate(require_rpm(rpm_fn(t_mid, y3, ta_m), "RPM(t_mid)"))
        k3 = (p_m - (y3 - ta_m) / r_3) * inv_c

        y4 = td + h * k3
        rpm_b = require_rpm(rpm_fn(t_next, y4, ta_b), "RPM(t_next)")
        r_4 = r_law.evaluate(rpm_b)
        k4 = (p_b - (y4 - ta_b) / r_4) * inv_c

        td = require_finite(td + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), "T_die")
        t = t_next

        rpm_end = require_rpm(rpm_fn(t, td, ta_b), "RPM(t_end)")
        times.append(t)
        td_hist.append(td)
        tc_hist.append(ta_b)
        p_hist.append(p_b)
        rpm_hist.append(rpm_end)
        ta_hist.append(ta_b)

    return TrajectoryResult(
        times_s=tuple(times),
        t_die_c=tuple(td_hist),
        t_ch_c=tuple(tc_hist),
        power_w=tuple(p_hist),
        rpm=tuple(rpm_hist),
        t_amb_c=tuple(ta_hist),
    )


def integrate_two_node_rk4(
    params: TwoNodeParams,
    duration_s: float,
    dt_s: float,
    t_die0_c: float,
    t_ch0_c: float,
    power_fn: PowerFn,
    rpm_fn: RpmFn,
    t_amb_fn: AmbientFn,
) -> TrajectoryResult:
    """Integrate the 2-node (die + chassis heat-soak) RC thermal ODE with RK4."""
    dur = require_non_negative(duration_s, "duration_s")
    dt = require_positive(dt_s, "dt_s")
    td = require_finite(t_die0_c, "t_die0_c")
    tc = require_finite(t_ch0_c, "t_ch0_c")

    n_steps = max(0, round(dur / dt))
    if n_steps == 0 and dur > 0.0:
        n_steps = 1

    inv_cd = 1.0 / params.c_die
    inv_cc = 1.0 / params.c_ch
    inv_rdc = 1.0 / params.r_dc
    r_da_law = params.r_da_law()
    r_ca_law = params.r_ca_law()

    def deriv(
        t_eval: float,
        y_die: float,
        y_ch: float,
        p_val: float,
        ta_val: float,
    ) -> tuple[float, float]:
        rpm_val = require_rpm(rpm_fn(t_eval, y_die, y_ch), "RPM")
        inv_rda = 1.0 / r_da_law.evaluate(rpm_val)
        inv_rca = 1.0 / r_ca_law.evaluate(rpm_val)
        q_dc = (y_die - y_ch) * inv_rdc
        d_die = (p_val - q_dc - (y_die - ta_val) * inv_rda) * inv_cd
        d_ch = (q_dc - (y_ch - ta_val) * inv_rca) * inv_cc
        return d_die, d_ch

    t = 0.0
    p0 = require_non_negative(power_fn(0.0), "P_pkg(0)")
    ta0 = require_finite(t_amb_fn(0.0), "T_amb(0)")
    rpm0 = require_rpm(rpm_fn(0.0, td, tc), "RPM(0)")

    times = [0.0]
    td_hist = [td]
    tc_hist = [tc]
    p_hist = [p0]
    rpm_hist = [rpm0]
    ta_hist = [ta0]

    for step in range(n_steps):
        t_next = dur if step == n_steps - 1 else (step + 1) * dt
        h = t_next - t
        if h <= 0.0:
            break
        t_mid = t + 0.5 * h

        p_a = require_non_negative(power_fn(t), "P_pkg(t)")
        p_m = require_non_negative(power_fn(t_mid), "P_pkg(t_mid)")
        p_b = require_non_negative(power_fn(t_next), "P_pkg(t_next)")

        ta_a = require_finite(t_amb_fn(t), "T_amb(t)")
        ta_m = require_finite(t_amb_fn(t_mid), "T_amb(t_mid)")
        ta_b = require_finite(t_amb_fn(t_next), "T_amb(t_next)")

        k1d, k1c = deriv(t, td, tc, p_a, ta_a)
        k2d, k2c = deriv(t_mid, td + 0.5 * h * k1d, tc + 0.5 * h * k1c, p_m, ta_m)
        k3d, k3c = deriv(t_mid, td + 0.5 * h * k2d, tc + 0.5 * h * k2c, p_m, ta_m)
        k4d, k4c = deriv(t_next, td + h * k3d, tc + h * k3c, p_b, ta_b)

        td = require_finite(td + (h / 6.0) * (k1d + 2.0 * k2d + 2.0 * k3d + k4d), "T_die")
        tc = require_finite(tc + (h / 6.0) * (k1c + 2.0 * k2c + 2.0 * k3c + k4c), "T_ch")
        t = t_next

        rpm_end = require_rpm(rpm_fn(t, td, tc), "RPM(t_end)")
        times.append(t)
        td_hist.append(td)
        tc_hist.append(tc)
        p_hist.append(p_b)
        rpm_hist.append(rpm_end)
        ta_hist.append(ta_b)

    return TrajectoryResult(
        times_s=tuple(times),
        t_die_c=tuple(td_hist),
        t_ch_c=tuple(tc_hist),
        power_w=tuple(p_hist),
        rpm=tuple(rpm_hist),
        t_amb_c=tuple(ta_hist),
    )


def check_two_node_energy_balance(
    params: TwoNodeParams,
    traj: TrajectoryResult,
) -> EnergyBalanceReport:
    """Verify integrated first-law thermal energy conservation on a 2-node trajectory.

    Internal die-to-chassis flux cancels identically:
        int P_pkg dt = C_die*(T_die(T)-T_die(0)) + C_ch*(T_ch(T)-T_ch(0))
                       + int [(T_die-T_amb)/R_da + (T_ch-T_amb)/R_ca] dt
    """
    n = len(traj.times_s)
    if n < 2:
        raise ThermalSafetyError("Trajectory must contain at least 2 points for energy balance")

    r_da_law = params.r_da_law()
    r_ca_law = params.r_ca_law()

    e_in = 0.0
    e_da = 0.0
    e_ca = 0.0
    for i in range(n - 1):
        h = traj.times_s[i + 1] - traj.times_s[i]
        e_in += 0.5 * h * (traj.power_w[i] + traj.power_w[i + 1])

        q_da0 = (traj.t_die_c[i] - traj.t_amb_c[i]) / r_da_law.evaluate(traj.rpm[i])
        q_da1 = (traj.t_die_c[i + 1] - traj.t_amb_c[i + 1]) / r_da_law.evaluate(traj.rpm[i + 1])
        e_da += 0.5 * h * (q_da0 + q_da1)

        q_ca0 = (traj.t_ch_c[i] - traj.t_amb_c[i]) / r_ca_law.evaluate(traj.rpm[i])
        q_ca1 = (traj.t_ch_c[i + 1] - traj.t_amb_c[i + 1]) / r_ca_law.evaluate(traj.rpm[i + 1])
        e_ca += 0.5 * h * (q_ca0 + q_ca1)

    d_die = params.c_die * (traj.t_die_c[-1] - traj.t_die_c[0])
    d_ch = params.c_ch * (traj.t_ch_c[-1] - traj.t_ch_c[0])
    residual = e_in - (d_die + d_ch + e_da + e_ca)
    denom = max(abs(e_in), abs(d_die) + abs(d_ch) + abs(e_da) + abs(e_ca), 1e-12)
    return EnergyBalanceReport(
        energy_in_j=e_in,
        delta_stored_die_j=d_die,
        delta_stored_ch_j=d_ch,
        energy_dissipated_da_j=e_da,
        energy_dissipated_ca_j=e_ca,
        residual_j=residual,
        relative_error=abs(residual) / denom,
    )
