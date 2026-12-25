"""Pure-stdlib parameter estimation (Nelder-Mead + coordinate-descent least squares)
and Leave-One-Node-Out (LONO) cross-validation for 1-node & 2-node RC thermal twins.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from typing import Any

from .model import OneNodeParams, TwoNodeParams
from .safety import ThermalSafetyError, require_finite, require_rpm
from .telemetry import QbmTelemetryDataset, ThermalEpisode


@dataclass(frozen=True)
class ErrorMetrics:
    """Summary accuracy and 95% prediction interval metrics."""

    n_obs: int
    rmse_c: float
    mae_c: float
    max_abs_error_c: float
    bias_c: float
    std_error_c: float
    pi95_empirical_low_c: float
    pi95_empirical_high_c: float
    pi95_symmetric_halfwidth_c: float
    pi95_normal_halfwidth_c: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LonoFoldResult:
    """Out-of-sample metrics for one held-out physical QBM1250 node."""

    held_out_host: str
    train_hosts: tuple[str, ...]
    n_train_obs: int
    n_test_obs: int
    fold_imputed_rpm_by_regime: dict[str, float]
    params: dict[str, float]
    metrics: ErrorMetrics

    def to_dict(self) -> dict[str, Any]:
        return {
            "held_out_host": self.held_out_host,
            "train_hosts": list(self.train_hosts),
            "n_train_obs": self.n_train_obs,
            "n_test_obs": self.n_test_obs,
            "fold_imputed_rpm_by_regime": self.fold_imputed_rpm_by_regime,
            "params": self.params,
            "metrics": self.metrics.to_dict(),
        }


@dataclass(frozen=True)
class ObservationPrediction:
    """Single measured vs predicted observation record."""

    host: str
    episode_id: str
    sub_run: str
    ts_utc: str
    rpm: float
    measured_c: float
    predicted_c: float
    residual_c: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ModelCalibrationResult:
    """Full-dataset fit, 8-fold LONO cross-validation, and holdout results for one model."""

    model_type: str
    full_fit_imputed_rpm_by_regime: dict[str, float]
    full_fit_params: dict[str, float]
    full_fit_metrics: ErrorMetrics
    lono_overall_metrics: ErrorMetrics
    lono_folds: tuple[LonoFoldResult, ...]
    lono_by_sub_run: dict[str, ErrorMetrics]
    lono_predictions: tuple[ObservationPrediction, ...]
    external_holdout_metrics: ErrorMetrics | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_type": self.model_type,
            "full_fit_imputed_rpm_by_regime": self.full_fit_imputed_rpm_by_regime,
            "full_fit_params": self.full_fit_params,
            "full_fit_metrics": self.full_fit_metrics.to_dict(),
            "lono_overall_metrics": self.lono_overall_metrics.to_dict(),
            "lono_folds": [f.to_dict() for f in self.lono_folds],
            "lono_by_sub_run": {k: v.to_dict() for k, v in self.lono_by_sub_run.items()},
            "lono_predictions": [p.to_dict() for p in self.lono_predictions],
            "external_holdout_metrics": (
                self.external_holdout_metrics.to_dict()
                if self.external_holdout_metrics is not None
                else None
            ),
        }


@dataclass(frozen=True)
class FullCalibrationSuite:
    """Combined 1-node vs 2-node calibration and LONO cross-validation comparison."""

    one_node: ModelCalibrationResult
    two_node: ModelCalibrationResult
    two_node_params: TwoNodeParams
    one_node_params: OneNodeParams
    lono_rmse_improvement_c: float
    lono_rmse_reduction_pct: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "one_node": self.one_node.to_dict(),
            "two_node": self.two_node.to_dict(),
            "lono_rmse_improvement_c": round(self.lono_rmse_improvement_c, 4),
            "lono_rmse_reduction_pct": round(self.lono_rmse_reduction_pct, 2),
        }


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    """Deterministic linear-interpolated quantile on a non-empty sorted sequence."""
    n = len(sorted_vals)
    if n == 0:
        raise ThermalSafetyError("Cannot compute quantile of empty sequence")
    if n == 1:
        return float(sorted_vals[0])
    pos = q * (n - 1)
    lo = math.floor(pos)
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]))


def compute_error_metrics(residuals: Sequence[float]) -> ErrorMetrics:
    """Compute RMSE, MAE, max abs error, bias, and 95% prediction interval from residuals."""
    n = len(residuals)
    if n == 0:
        raise ThermalSafetyError("Cannot compute error metrics on zero observations")
    vals = [require_finite(e, "residual") for e in residuals]
    sq_sum = sum(e * e for e in vals)
    abs_vals = sorted(abs(e) for e in vals)
    signed_sorted = sorted(vals)
    rmse = math.sqrt(sq_sum / n)
    mae = sum(abs_vals) / n
    max_abs = abs_vals[-1]
    bias = sum(vals) / n
    var = sum((e - bias) ** 2 for e in vals) / (n - 1) if n > 1 else 0.0
    std = math.sqrt(max(0.0, var))
    return ErrorMetrics(
        n_obs=n,
        rmse_c=round(rmse, 4),
        mae_c=round(mae, 4),
        max_abs_error_c=round(max_abs, 4),
        bias_c=round(bias, 4),
        std_error_c=round(std, 4),
        pi95_empirical_low_c=round(_quantile(signed_sorted, 0.025), 4),
        pi95_empirical_high_c=round(_quantile(signed_sorted, 0.975), 4),
        pi95_symmetric_halfwidth_c=round(_quantile(abs_vals, 0.95), 4),
        pi95_normal_halfwidth_c=round(1.96 * rmse, 4),
    )


def fit_regime_rpm_means(episodes: Sequence[ThermalEpisode]) -> dict[str, float]:
    """Compute per-regime mean measured RPM strictly from the provided training episodes.

    Never inspects episodes with ``rpm is None`` or ``rpm_measured is False``.
    """
    by_regime: dict[str, list[float]] = defaultdict(list)
    for ep in episodes:
        if ep.rpm is not None and ep.rpm_measured:
            by_regime[ep.regime].append(require_rpm(ep.rpm, f"{ep.episode_id}.rpm"))
    return {
        regime: sum(vals) / len(vals)
        for regime, vals in sorted(by_regime.items())
        if vals
    }


def apply_regime_rpm_imputation(
    episodes: Sequence[ThermalEpisode],
    regime_rpm_means: Mapping[str, float],
) -> tuple[ThermalEpisode, ...]:
    """Fill missing (``rpm is None``) episode RPMs using training-fold regime means.

    Fails closed if any episode has ``rpm is None`` for a regime absent from
    ``regime_rpm_means``, or if any resolved RPM is non-positive / non-finite.
    """
    resolved: list[ThermalEpisode] = []
    for ep in episodes:
        if ep.rpm is not None:
            require_rpm(ep.rpm, f"{ep.episode_id}.rpm")
            resolved.append(ep)
        else:
            if ep.regime not in regime_rpm_means:
                raise ThermalSafetyError(
                    f"Cannot impute missing RPM for {ep.episode_id!r} "
                    f"(regime={ep.regime!r}): no measured training-fold RPMs in regime"
                )
            imp_rpm = require_rpm(regime_rpm_means[ep.regime], f"imputed_rpm[{ep.regime}]")
            resolved.append(replace(ep, rpm=imp_rpm))
    return tuple(resolved)


class _CompiledEpisode:
    """Pre-sampled episode grid for fast deterministic pure-Python RK4 optimization."""

    __slots__ = (
        "dt",
        "episode",
        "n_steps",
        "obs_idx",
        "p_end",
        "p_mid",
        "p_start",
        "rpm",
        "ta_end",
        "ta_mid",
        "ta_start",
    )

    def __init__(self, episode: ThermalEpisode, dt_step: float = 2.0) -> None:
        if episode.rpm is None:
            raise ThermalSafetyError(
                f"Episode {episode.episode_id!r} has missing rpm=None; "
                "apply fold-local RPM imputation before compiling"
            )
        self.episode = episode
        self.rpm = require_rpm(episode.rpm, f"{episode.episode_id}.rpm")
        self.dt = float(dt_step)
        n_steps = max(1, math.ceil(episode.duration_s / self.dt))
        self.n_steps = n_steps
        self.p_start = [episode.power_at(k * self.dt) for k in range(n_steps)]
        self.p_mid = [episode.power_at((k + 0.5) * self.dt) for k in range(n_steps)]
        self.p_end = [episode.power_at((k + 1.0) * self.dt) for k in range(n_steps)]
        self.ta_start = [episode.ambient_at(k * self.dt) for k in range(n_steps)]
        self.ta_mid = [episode.ambient_at((k + 0.5) * self.dt) for k in range(n_steps)]
        self.ta_end = [episode.ambient_at((k + 1.0) * self.dt) for k in range(n_steps)]
        obs_idx: list[tuple[int, float, float]] = []
        for o in episode.observations:
            fpos = o.offset_s / self.dt
            k = min(n_steps - 1, max(0, math.floor(fpos)))
            frac = min(1.0, max(0.0, fpos - k))
            obs_idx.append((k, frac, o.temp_c))
        self.obs_idx = obs_idx


def _mat2_mul(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    return (
        a[0] * b[0] + a[1] * b[2],
        a[0] * b[1] + a[1] * b[3],
        a[2] * b[0] + a[3] * b[2],
        a[2] * b[1] + a[3] * b[3],
    )


def _eval_one_node_compiled(ce: _CompiledEpisode, raw_params: Sequence[float]) -> list[float]:
    c_die, r_da_inf, r_da_0, alpha = raw_params
    rpm = max(require_rpm(ce.rpm, f"{ce.episode.episode_id}.rpm"), 600.0)
    r_da = r_da_inf + r_da_0 * ((5600.0 / rpm) ** alpha)
    a = -1.0 / (c_die * r_da)
    inv_c = 1.0 / c_die
    inv_cr = -a
    h = ce.dt
    # RK4 stability check (|h*a| <= 2.2)
    if abs(h * a) > 2.2:
        return [1e6] * len(ce.obs_idx)
    ha = h * a
    ha2 = ha * ha
    ha3 = ha2 * ha
    ha4 = ha3 * ha
    m = 1.0 + ha + 0.5 * ha2 + (ha3 / 6.0) + (ha4 / 24.0)
    h6 = h / 6.0
    b0 = h6 * (1.0 + ha + 0.5 * ha2 + 0.25 * ha3)
    bm = h6 * (4.0 + 2.0 * ha + 0.5 * ha2)
    b1 = h6

    td = ce.ta_start[0] + ce.p_start[0] * r_da
    traj = [td]
    ps, pm, pe = ce.p_start, ce.p_mid, ce.p_end
    tas, tam, tae = ce.ta_start, ce.ta_mid, ce.ta_end
    for k in range(ce.n_steps):
        u0 = ps[k] * inv_c + tas[k] * inv_cr
        um = pm[k] * inv_c + tam[k] * inv_cr
        u1 = pe[k] * inv_c + tae[k] * inv_cr
        td = m * td + b0 * u0 + bm * um + b1 * u1
        traj.append(td)
    return [traj[k] + frac * (traj[k + 1] - traj[k]) for k, frac, _ in ce.obs_idx]


def _eval_two_node_compiled(ce: _CompiledEpisode, raw_params: Sequence[float]) -> list[float]:
    """Algebraically exact pre-assembled 4-stage RK4 propagator for constant-RPM episodes."""
    c_die, c_ch, r_dc, r_da_inf, r_da_0, r_ca_inf, r_ca_0, alpha = raw_params
    rpm = max(require_rpm(ce.rpm, f"{ce.episode.episode_id}.rpm"), 600.0)
    ratio = (5600.0 / rpm) ** alpha
    r_da = r_da_inf + r_da_0 * ratio
    r_ca = r_ca_inf + r_ca_0 * ratio

    inv_cd = 1.0 / c_die
    inv_cc = 1.0 / c_ch
    inv_rdc = 1.0 / r_dc
    inv_rda = 1.0 / r_da
    inv_rca = 1.0 / r_ca

    a11 = -(inv_rdc + inv_rda) * inv_cd
    a12 = inv_rdc * inv_cd
    a21 = inv_rdc * inv_cc
    a22 = -(inv_rdc + inv_rca) * inv_cc

    # RK4 spectral stability guard on fast eigenvalue (|h * lam_fast| < 2.2)
    h = ce.dt
    lam_bound = abs(a11) + abs(a22)
    if h * lam_bound > 2.2:
        # Subdivide step cleanly to preserve exact RK4 stability
        n_sub = math.ceil((h * lam_bound) / 1.8)
        hs = h / n_sub
    else:
        n_sub = 1
        hs = h

    A = (a11, a12, a21, a22)
    A2 = _mat2_mul(A, A)
    A3 = _mat2_mul(A2, A)
    A4 = _mat2_mul(A3, A)

    hs2 = hs * hs
    hs3 = hs2 * hs
    hs4 = hs3 * hs
    h6 = hs / 6.0

    # Exact RK4 state transition matrix M = I + hA + h^2/2 A^2 + h^3/6 A^3 + h^4/24 A^4
    m11 = 1.0 + hs * A[0] + 0.5 * hs2 * A2[0] + (hs3 / 6.0) * A3[0] + (hs4 / 24.0) * A4[0]
    m12 = hs * A[1] + 0.5 * hs2 * A2[1] + (hs3 / 6.0) * A3[1] + (hs4 / 24.0) * A4[1]
    m21 = hs * A[2] + 0.5 * hs2 * A2[2] + (hs3 / 6.0) * A3[2] + (hs4 / 24.0) * A4[2]
    m22 = 1.0 + hs * A[3] + 0.5 * hs2 * A2[3] + (hs3 / 6.0) * A3[3] + (hs4 / 24.0) * A4[3]

    # Exact RK4 forcing operators B0, Bm, B1
    b0_11 = h6 * (1.0 + hs * A[0] + 0.5 * hs2 * A2[0] + 0.25 * hs3 * A3[0])
    b0_12 = h6 * (hs * A[1] + 0.5 * hs2 * A2[1] + 0.25 * hs3 * A3[1])
    b0_21 = h6 * (hs * A[2] + 0.5 * hs2 * A2[2] + 0.25 * hs3 * A3[2])
    b0_22 = h6 * (1.0 + hs * A[3] + 0.5 * hs2 * A2[3] + 0.25 * hs3 * A3[3])

    bm_11 = h6 * (4.0 + 2.0 * hs * A[0] + 0.5 * hs2 * A2[0])
    bm_12 = h6 * (2.0 * hs * A[1] + 0.5 * hs2 * A2[1])
    bm_21 = h6 * (2.0 * hs * A[2] + 0.5 * hs2 * A2[2])
    bm_22 = h6 * (4.0 + 2.0 * hs * A[3] + 0.5 * hs2 * A2[3])

    # Scalar weights on P_pkg(t) (only enters u_die = P/C_die)
    wp0_d = b0_11 * inv_cd
    wpm_d = bm_11 * inv_cd
    wp1_d = h6 * inv_cd
    wp0_c = b0_21 * inv_cd
    wpm_c = bm_21 * inv_cd

    # Scalar weights on T_amb(t) (enters u_die = Ta/(Cd*Rda) and u_ch = Ta/(Cc*Rca))
    ka_d = inv_cd * inv_rda
    ka_c = inv_cc * inv_rca
    wa0_d = b0_11 * ka_d + b0_12 * ka_c
    wam_d = bm_11 * ka_d + bm_12 * ka_c
    wa1_d = h6 * ka_d
    wa0_c = b0_21 * ka_d + b0_22 * ka_c
    wam_c = bm_21 * ka_d + bm_22 * ka_c
    wa1_c = h6 * ka_c

    r_ss = 1.0 / (inv_rda + 1.0 / (r_dc + r_ca))
    ch_frac = r_ca / (r_dc + r_ca)
    ta0 = ce.ta_start[0]
    td = ta0 + ce.p_start[0] * r_ss
    tc = ta0 + (td - ta0) * ch_frac
    traj = [td]

    ps, pm, pe = ce.p_start, ce.p_mid, ce.p_end
    tas, tam, tae = ce.ta_start, ce.ta_mid, ce.ta_end

    if n_sub == 1:
        for k in range(ce.n_steps):
            p0, p_m, p1 = ps[k], pm[k], pe[k]
            t0, tm, t1 = tas[k], tam[k], tae[k]
            td_n = (
                m11 * td
                + m12 * tc
                + wp0_d * p0
                + wpm_d * p_m
                + wp1_d * p1
                + wa0_d * t0
                + wam_d * tm
                + wa1_d * t1
            )
            tc_n = (
                m21 * td
                + m22 * tc
                + wp0_c * p0
                + wpm_c * p_m
                + wa0_c * t0
                + wam_c * tm
                + wa1_c * t1
            )
            td, tc = td_n, tc_n
            traj.append(td)
    else:
        inv_ns = 1.0 / n_sub
        for k in range(ce.n_steps):
            p_a, p_b = ps[k], pe[k]
            t_a, t_b = tas[k], tae[k]
            for s in range(n_sub):
                f0 = s * inv_ns
                fm = (s + 0.5) * inv_ns
                f1 = (s + 1.0) * inv_ns
                p0 = p_a + f0 * (p_b - p_a)
                p_m = p_a + fm * (p_b - p_a)
                p1 = p_a + f1 * (p_b - p_a)
                t0 = t_a + f0 * (t_b - t_a)
                tm = t_a + fm * (t_b - t_a)
                t1 = t_a + f1 * (t_b - t_a)
                td_n = (
                    m11 * td
                    + m12 * tc
                    + wp0_d * p0
                    + wpm_d * p_m
                    + wp1_d * p1
                    + wa0_d * t0
                    + wam_d * tm
                    + wa1_d * t1
                )
                tc_n = (
                    m21 * td
                    + m22 * tc
                    + wp0_c * p0
                    + wpm_c * p_m
                    + wa0_c * t0
                    + wam_c * tm
                    + wa1_c * t1
                )
                td, tc = td_n, tc_n
            traj.append(td)
    return [traj[k] + frac * (traj[k + 1] - traj[k]) for k, frac, _ in ce.obs_idx]


def nelder_mead_optimize(
    objective: Callable[[list[float]], float],
    x0: Sequence[float],
    *,
    step: float = 0.25,
    max_iter: int = 350,
    tol: float = 1e-6,
) -> tuple[list[float], float]:
    """Deterministic pure-stdlib Nelder-Mead simplex minimizer."""
    n = len(x0)
    simplex: list[list[float]] = [list(x0)]
    for i in range(n):
        vertex = list(x0)
        vertex[i] += step
        simplex.append(vertex)
    vals = [objective(v) for v in simplex]

    for _ in range(max_iter):
        order = sorted(range(n + 1), key=lambda idx: vals[idx])
        simplex = [simplex[i] for i in order]
        vals = [vals[i] for i in order]
        if vals[-1] - vals[0] < tol:
            break

        centroid = [sum(simplex[i][j] for i in range(n)) / n for j in range(n)]
        x_ref = [centroid[j] + (centroid[j] - simplex[-1][j]) for j in range(n)]
        v_ref = objective(x_ref)

        if vals[0] <= v_ref < vals[-2]:
            simplex[-1], vals[-1] = x_ref, v_ref
        elif v_ref < vals[0]:
            x_exp = [centroid[j] + 2.0 * (x_ref[j] - centroid[j]) for j in range(n)]
            v_exp = objective(x_exp)
            if v_exp < v_ref:
                simplex[-1], vals[-1] = x_exp, v_exp
            else:
                simplex[-1], vals[-1] = x_ref, v_ref
        else:
            x_con = [centroid[j] + 0.5 * (simplex[-1][j] - centroid[j]) for j in range(n)]
            v_con = objective(x_con)
            if v_con < vals[-1]:
                simplex[-1], vals[-1] = x_con, v_con
            else:
                for i in range(1, n + 1):
                    simplex[i] = [
                        simplex[0][j] + 0.5 * (simplex[i][j] - simplex[0][j]) for j in range(n)
                    ]
                    vals[i] = objective(simplex[i])

    order = sorted(range(n + 1), key=lambda idx: vals[idx])
    return simplex[order[0]], vals[order[0]]


def coordinate_descent_polish(
    objective: Callable[[list[float]], float],
    x0: Sequence[float],
    *,
    init_step: float = 0.08,
    min_step: float = 1e-3,
    max_rounds: int = 25,
) -> tuple[list[float], float]:
    """Deterministic pure-stdlib coordinate-descent least-squares local refinement."""
    x = list(x0)
    best_val = objective(x)
    step = init_step
    for _ in range(max_rounds):
        improved = False
        for j in range(len(x)):
            for sign in (1.0, -1.0):
                cand = list(x)
                cand[j] += sign * step
                val = objective(cand)
                if val < best_val - 1e-9:
                    x = cand
                    best_val = val
                    improved = True
                    break
        if not improved:
            step *= 0.5
            if step < min_step:
                break
    return x, best_val


ONE_NODE_BOUNDS: tuple[tuple[float, float], ...] = (
    (2.0, 200.0),   # C_die [J/K]
    (0.05, 6.0),    # R_da_inf [K/W]
    (0.05, 6.0),    # R_da_0 [K/W]
    (0.10, 2.0),    # alpha [-]
)
ONE_NODE_INIT: tuple[float, ...] = (25.0, 0.30, 0.80, 0.80)

TWO_NODE_BOUNDS: tuple[tuple[float, float], ...] = (
    (2.0, 120.0),    # C_die [J/K]
    (150.0, 2500.0), # C_ch [J/K]
    (0.05, 3.0),     # R_dc [K/W]
    (0.10, 10.0),    # R_da_inf [K/W]
    (0.10, 10.0),    # R_da_0 [K/W]
    (0.20, 10.0),    # R_ca_inf [K/W]
    (0.20, 10.0),    # R_ca_0 [K/W]
    (0.10, 2.0),     # alpha [-]
)
TWO_NODE_INIT: tuple[float, ...] = (6.0, 1100.0, 0.60, 2.0, 0.80, 3.5, 1.5, 0.90)


def fit_one_node_episodes(
    episodes: Sequence[ThermalEpisode],
    *,
    dt_step: float = 2.0,
    max_iter: int = 250,
) -> OneNodeParams:
    """Fit 1-node RC parameters by Nelder-Mead + coordinate-descent least squares."""
    if not episodes:
        raise ThermalSafetyError("Cannot fit 1-node model on empty episodes")
    resolved = apply_regime_rpm_imputation(episodes, fit_regime_rpm_means(episodes))
    compiled = [_CompiledEpisode(ep, dt_step=dt_step) for ep in resolved]
    log_bounds = [(math.log(lo), math.log(hi)) for lo, hi in ONE_NODE_BOUNDS]

    def loss(log_p: list[float]) -> float:
        for val, (lo, hi) in zip(log_p, log_bounds, strict=True):
            if not (lo <= val <= hi):
                return 1e12
        raw = [math.exp(x) for x in log_p]
        sq = 0.0
        n = 0
        for ce in compiled:
            preds = _eval_one_node_compiled(ce, raw)
            for pr, (_, _, ob) in zip(preds, ce.obs_idx, strict=True):
                e = pr - ob
                sq += e * e
                n += 1
        return sq / max(1, n)

    x0 = [math.log(v) for v in ONE_NODE_INIT]
    x_nm, _ = nelder_mead_optimize(loss, x0, step=0.25, max_iter=max_iter)
    x_opt, _ = coordinate_descent_polish(loss, x_nm, init_step=0.05, min_step=2e-3, max_rounds=8)
    raw = [math.exp(v) for v in x_opt]
    return OneNodeParams(
        c_die=raw[0],
        r_da_inf=raw[1],
        r_da_0=raw[2],
        alpha=raw[3],
    )


def fit_two_node_episodes(
    episodes: Sequence[ThermalEpisode],
    *,
    dt_step: float = 2.0,
    max_iter: int = 260,
) -> TwoNodeParams:
    """Fit 2-node (die + chassis heat-soak) RC parameters by Nelder-Mead + coordinate descent."""
    if not episodes:
        raise ThermalSafetyError("Cannot fit 2-node model on empty episodes")
    resolved = apply_regime_rpm_imputation(episodes, fit_regime_rpm_means(episodes))
    compiled = [_CompiledEpisode(ep, dt_step=dt_step) for ep in resolved]
    log_bounds = [(math.log(lo), math.log(hi)) for lo, hi in TWO_NODE_BOUNDS]

    def loss(log_p: list[float]) -> float:
        for val, (lo, hi) in zip(log_p, log_bounds, strict=True):
            if not (lo <= val <= hi):
                return 1e12
        raw = [math.exp(x) for x in log_p]
        sq = 0.0
        n = 0
        for ce in compiled:
            preds = _eval_two_node_compiled(ce, raw)
            for pr, (_, _, ob) in zip(preds, ce.obs_idx, strict=True):
                e = pr - ob
                sq += e * e
                n += 1
        return sq / max(1, n)

    x0 = [math.log(v) for v in TWO_NODE_INIT]
    x_nm, _ = nelder_mead_optimize(loss, x0, step=0.25, max_iter=max_iter)
    x_opt, _ = coordinate_descent_polish(loss, x_nm, init_step=0.04, min_step=2e-3, max_rounds=8)
    raw = [math.exp(v) for v in x_opt]
    return TwoNodeParams(
        c_die=raw[0],
        c_ch=raw[1],
        r_dc=raw[2],
        r_da_inf=raw[3],
        r_da_0=raw[4],
        r_ca_inf=raw[5],
        r_ca_0=raw[6],
        alpha=raw[7],
    )


def predict_episodes_one_node(
    episodes: Sequence[ThermalEpisode],
    params: OneNodeParams,
    *,
    dt_step: float = 1.0,
) -> list[ObservationPrediction]:
    """Generate exact RK4 predictions for each observation in ``episodes`` (1-node)."""
    raw = (params.c_die, params.r_da_inf, params.r_da_0, params.alpha)
    out: list[ObservationPrediction] = []
    for ep in episodes:
        ce = _CompiledEpisode(ep, dt_step=dt_step)
        preds = _eval_one_node_compiled(ce, raw)
        for pr, obs in zip(preds, ep.observations, strict=True):
            out.append(
                ObservationPrediction(
                    host=ep.host,
                    episode_id=ep.episode_id,
                    sub_run=obs.sub_run,
                    ts_utc=obs.ts_utc,
                    rpm=round(ce.rpm, 2),
                    measured_c=obs.temp_c,
                    predicted_c=round(pr, 3),
                    residual_c=round(pr - obs.temp_c, 3),
                )
            )
    return out


def predict_episodes_two_node(
    episodes: Sequence[ThermalEpisode],
    params: TwoNodeParams,
    *,
    dt_step: float = 1.0,
) -> list[ObservationPrediction]:
    """Generate exact RK4 predictions for each observation in ``episodes`` (2-node)."""
    raw = (
        params.c_die,
        params.c_ch,
        params.r_dc,
        params.r_da_inf,
        params.r_da_0,
        params.r_ca_inf,
        params.r_ca_0,
        params.alpha,
    )
    out: list[ObservationPrediction] = []
    for ep in episodes:
        ce = _CompiledEpisode(ep, dt_step=dt_step)
        preds = _eval_two_node_compiled(ce, raw)
        for pr, obs in zip(preds, ep.observations, strict=True):
            out.append(
                ObservationPrediction(
                    host=ep.host,
                    episode_id=ep.episode_id,
                    sub_run=obs.sub_run,
                    ts_utc=obs.ts_utc,
                    rpm=round(ce.rpm, 2),
                    measured_c=obs.temp_c,
                    predicted_c=round(pr, 3),
                    residual_c=round(pr - obs.temp_c, 3),
                )
            )
    return out


def _run_lono_cv(
    episodes: Sequence[ThermalEpisode],
    holdout_episodes: Sequence[ThermalEpisode],
    *,
    model_type: str,
    dt_opt: float = 2.0,
    dt_eval: float = 1.0,
) -> tuple[ModelCalibrationResult, OneNodeParams | TwoNodeParams]:
    hosts = sorted({ep.host for ep in episodes})
    if len(hosts) < 2:
        raise ThermalSafetyError("LONO CV requires at least 2 distinct physical nodes")

    # Full-dataset fit imputes missing RPMs strictly from the calibration episodes
    full_rpm_means = fit_regime_rpm_means(episodes)
    full_eps = apply_regime_rpm_imputation(episodes, full_rpm_means)

    if model_type == "1-node":
        full_p1 = fit_one_node_episodes(full_eps, dt_step=dt_opt)
        full_preds = predict_episodes_one_node(full_eps, full_p1, dt_step=dt_eval)
        full_params: OneNodeParams | TwoNodeParams = full_p1
    elif model_type == "2-node":
        full_p2 = fit_two_node_episodes(full_eps, dt_step=dt_opt)
        full_preds = predict_episodes_two_node(full_eps, full_p2, dt_step=dt_eval)
        full_params = full_p2
    else:
        raise ThermalSafetyError(f"Unknown model_type: {model_type!r}")

    full_metrics = compute_error_metrics([p.residual_c for p in full_preds])

    folds: list[LonoFoldResult] = []
    all_lono_preds: list[ObservationPrediction] = []
    by_sub_run: dict[str, list[float]] = defaultdict(list)

    for held_host in hosts:
        raw_train_eps = [ep for ep in episodes if ep.host != held_host]
        raw_test_eps = [ep for ep in episodes if ep.host == held_host]
        train_hosts = tuple(sorted({ep.host for ep in raw_train_eps}))
        # Strict zero-leakage invariant
        if held_host in train_hosts:
            raise ThermalSafetyError(f"LONO leakage detected for {held_host}")

        # Missing-RPM cohort imputation computed STRICTLY inside this training fold
        fold_rpm_means = fit_regime_rpm_means(raw_train_eps)
        train_eps = apply_regime_rpm_imputation(raw_train_eps, fold_rpm_means)
        test_eps = apply_regime_rpm_imputation(raw_test_eps, fold_rpm_means)

        if model_type == "1-node":
            fold_p1 = fit_one_node_episodes(train_eps, dt_step=dt_opt)
            fold_preds = predict_episodes_one_node(test_eps, fold_p1, dt_step=dt_eval)
            fold_p: OneNodeParams | TwoNodeParams = fold_p1
        else:
            fold_p2 = fit_two_node_episodes(train_eps, dt_step=dt_opt)
            fold_preds = predict_episodes_two_node(test_eps, fold_p2, dt_step=dt_eval)
            fold_p = fold_p2

        fold_metrics = compute_error_metrics([p.residual_c for p in fold_preds])
        folds.append(
            LonoFoldResult(
                held_out_host=held_host,
                train_hosts=train_hosts,
                n_train_obs=sum(len(ep.observations) for ep in train_eps),
                n_test_obs=len(fold_preds),
                fold_imputed_rpm_by_regime={
                    k: round(v, 4) for k, v in fold_rpm_means.items()
                },
                params={k: round(v, 5) for k, v in fold_p.to_dict().items()},
                metrics=fold_metrics,
            )
        )
        all_lono_preds.extend(fold_preds)
        for pred in fold_preds:
            by_sub_run[pred.sub_run].append(pred.residual_c)

    lono_overall = compute_error_metrics([p.residual_c for p in all_lono_preds])
    sub_run_metrics = {k: compute_error_metrics(v) for k, v in sorted(by_sub_run.items())}

    ext_metrics: ErrorMetrics | None = None
    if holdout_episodes:
        resolved_holdout = apply_regime_rpm_imputation(holdout_episodes, full_rpm_means)
        if model_type == "1-node":
            if not isinstance(full_params, OneNodeParams):
                raise ThermalSafetyError("1-node fit must yield OneNodeParams")
            ext_preds = predict_episodes_one_node(resolved_holdout, full_params, dt_step=dt_eval)
        else:
            if not isinstance(full_params, TwoNodeParams):
                raise ThermalSafetyError("2-node fit must yield TwoNodeParams")
            ext_preds = predict_episodes_two_node(resolved_holdout, full_params, dt_step=dt_eval)
        ext_metrics = compute_error_metrics([p.residual_c for p in ext_preds])

    result = ModelCalibrationResult(
        model_type=model_type,
        full_fit_imputed_rpm_by_regime={
            k: round(v, 4) for k, v in full_rpm_means.items()
        },
        full_fit_params={k: round(v, 5) for k, v in full_params.to_dict().items()},
        full_fit_metrics=full_metrics,
        lono_overall_metrics=lono_overall,
        lono_folds=tuple(folds),
        lono_by_sub_run=sub_run_metrics,
        lono_predictions=tuple(all_lono_preds),
        external_holdout_metrics=ext_metrics,
    )
    return result, full_params


def run_full_calibration_and_lono_cv(
    dataset: QbmTelemetryDataset,
    *,
    dt_opt: float = 2.0,
    dt_eval: float = 1.0,
) -> FullCalibrationSuite:
    """Calibrate both 1-node & 2-node models and run 8-fold LONO CV on real telemetry."""
    res_1, params_1 = _run_lono_cv(
        dataset.calibration_episodes,
        dataset.external_holdout_episodes,
        model_type="1-node",
        dt_opt=dt_opt,
        dt_eval=dt_eval,
    )
    res_2, params_2 = _run_lono_cv(
        dataset.calibration_episodes,
        dataset.external_holdout_episodes,
        model_type="2-node",
        dt_opt=dt_opt,
        dt_eval=dt_eval,
    )
    if not isinstance(params_1, OneNodeParams) or not isinstance(params_2, TwoNodeParams):
        raise ThermalSafetyError("LONO CV returned parameters of the wrong model type")

    imp = res_1.lono_overall_metrics.rmse_c - res_2.lono_overall_metrics.rmse_c
    pct = 100.0 * imp / max(res_1.lono_overall_metrics.rmse_c, 1e-9)
    return FullCalibrationSuite(
        one_node=res_1,
        two_node=res_2,
        two_node_params=params_2,
        one_node_params=params_1,
        lono_rmse_improvement_c=imp,
        lono_rmse_reduction_pct=pct,
    )
