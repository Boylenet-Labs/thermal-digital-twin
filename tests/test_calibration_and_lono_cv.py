"""Tests for pure-stdlib optimization, synthetic parameter recovery, and LONO CV integrity."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

from qbm_thermal_twin.calibration import (
    apply_regime_rpm_imputation,
    compute_error_metrics,
    coordinate_descent_polish,
    fit_regime_rpm_means,
    fit_two_node_episodes,
    nelder_mead_optimize,
    predict_episodes_two_node,
    run_full_calibration_and_lono_cv,
)
from qbm_thermal_twin.model import TwoNodeParams, integrate_two_node_rk4
from qbm_thermal_twin.safety import ThermalSafetyError
from qbm_thermal_twin.telemetry import (
    QBM_HOSTS,
    ThermalEpisode,
    ThermalObservation,
    load_bundled_telemetry,
)


def test_nelder_mead_and_coordinate_descent_minimize_rosenbrock() -> None:
    def rosenbrock(x: list[float]) -> float:
        return (1.0 - x[0]) ** 2 + 10.0 * (x[1] - x[0] ** 2) ** 2

    x_nm, v_nm = nelder_mead_optimize(rosenbrock, [-0.5, 0.5], step=0.4, max_iter=400)
    x_opt, v_opt = coordinate_descent_polish(rosenbrock, x_nm, init_step=0.05, min_step=1e-4)
    assert v_opt <= v_nm + 1e-12
    assert abs(x_opt[0] - 1.0) < 0.02
    assert abs(x_opt[1] - 1.0) < 0.04


def test_synthetic_two_node_parameter_recovery_sub_0_05c_rmse() -> None:
    true_params = TwoNodeParams(
        c_die=6.0,
        c_ch=900.0,
        r_dc=0.55,
        r_da_inf=1.6,
        r_da_0=0.8,
        r_ca_inf=4.5,
        r_ca_0=1.8,
        alpha=0.90,
    )

    # Generate synthetic noiseless trajectories across 3 nodes & 2 RPM regimes
    episodes: list[ThermalEpisode] = []
    for idx, (host, rpm, peak_p) in enumerate(
        (
            ("syn-host1", 5600.0, 68.0),
            ("syn-host2", 1680.0, 72.0),
            ("syn-host3", 3200.0, 55.0),
        )
    ):
        p_offs = (0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0)
        p_vals = (11.0, 11.0, peak_p, peak_p * 0.75, 25.0, 11.0, 11.0)

        def _p_fn(
            t: float,
            offs: tuple[float, ...] = p_offs,
            vals: tuple[float, ...] = p_vals,
        ) -> float:
            if t <= offs[0]:
                return vals[0]
            if t >= offs[-1]:
                return vals[-1]
            for j in range(1, len(offs)):
                if offs[j] >= t:
                    return vals[j - 1] + (vals[j] - vals[j - 1]) * (t - offs[j - 1]) / (
                        offs[j] - offs[j - 1]
                    )
            return vals[-1]

        def _rpm_fn(_t: float, _td: float, _tc: float, r: float = rpm) -> float:
            return r

        td0, tc0 = true_params.steady_state_temps(11.0, rpm, 25.0)
        tr = integrate_two_node_rk4(
            true_params,
            duration_s=180.0,
            dt_s=1.0,
            t_die0_c=td0,
            t_ch0_c=tc0,
            power_fn=_p_fn,
            rpm_fn=_rpm_fn,
            t_amb_fn=lambda _t: 25.0,
        )
        obs = tuple(
            ThermalObservation(
                offset_s=float(t_i),
                ts_utc=f"t{t_i}",
                temp_c=tr.t_die_c[t_i],
                sub_run=f"syn_{idx}",
            )
            for t_i in range(20, 181, 10)
        )
        episodes.append(
            ThermalEpisode(
                episode_id=f"ep_{host}",
                host=host,
                regime="synthetic",
                rpm=rpm,
                rpm_measured=True,
                t0_utc="2026-12-25T00:00:00Z",
                t0_epoch_s=0.0,
                duration_s=180.0,
                power_offset_s=p_offs,
                power_pkg_w=p_vals,
                ambient_offset_s=(0.0,),
                ambient_c=(25.0,),
                observations=obs,
            )
        )

    fitted = fit_two_node_episodes(episodes, dt_step=2.0, max_iter=350)
    preds = predict_episodes_two_node(episodes, fitted, dt_step=1.0)
    metrics = compute_error_metrics([p.residual_c for p in preds])
    assert metrics.rmse_c < 0.05


def test_real_bundled_telemetry_snapshot_completeness_and_missing_annotations() -> None:
    ds = load_bundled_telemetry()
    assert ds.total_calibration_obs == 267
    assert ds.total_holdout_obs == 63
    assert len(ds.q74_trip_hosts) == 8
    assert len(ds.fan_rollout) == 8
    assert len(ds.missing_telemetry_gaps) >= 6

    # Verify exact 05:22:32Z measured breaches and honest unmeasured censoring of other 5 hosts
    by_host = {h.host: h for h in ds.q74_trip_hosts}
    assert by_host["qbm-05"].t_breach_052215z_c == 90.0
    assert by_host["qbm-06"].t_breach_052215z_c == 86.0
    assert by_host["qbm-04"].t_breach_052215z_c == 85.0
    for non_breach in ("qbm-01", "qbm-02", "qbm-03", "qbm-07", "qbm-08"):
        assert by_host[non_breach].t_breach_052215z_c is None
        assert "UNMEASURED" in by_host[non_breach].t_breach_052215z_status
        assert by_host[non_breach].rpm_during_burst is None

    # Invariant: unmeasured qbm-05 5600-RPM baseline is stored as None
    # (never pre-imputed across the full cohort before LONO fold separation)
    ep_by_id = {ep.episode_id: ep for ep in ds.calibration_episodes}
    imputed_host_5600 = ep_by_id["qbm-05__campaign_5600rpm"]
    assert imputed_host_5600.rpm is None
    assert imputed_host_5600.rpm_measured is False


def test_lono_fold_local_rpm_imputation_has_zero_held_out_leakage() -> None:
    ds = load_bundled_telemetry()
    measured_5600 = {
        ep.host: ep.rpm
        for ep in ds.calibration_episodes
        if ep.regime == "5600_rpm_campaign" and ep.rpm_measured and ep.rpm is not None
    }
    assert len(measured_5600) == 7
    assert "qbm-05" not in measured_5600

    # Verify fold-local means exclude the held-out host for every single fold
    for held_host in sorted(QBM_HOSTS):
        raw_train = [ep for ep in ds.calibration_episodes if ep.host != held_host]
        fold_means = fit_regime_rpm_means(raw_train)
        expected_vals = [v for h, v in measured_5600.items() if h != held_host]
        expected_mean = sum(expected_vals) / len(expected_vals)
        assert fold_means["5600_rpm_campaign"] == pytest.approx(expected_mean, abs=1e-9)

        # Perturbing the held-out host's RPM must NOT alter training-fold imputation at all
        perturbed_eps = tuple(
            replace(ep, rpm=9999.0)
            if (ep.host == held_host and ep.regime == "5600_rpm_campaign")
            else ep
            for ep in ds.calibration_episodes
        )
        perturbed_train = [ep for ep in perturbed_eps if ep.host != held_host]
        assert fit_regime_rpm_means(perturbed_train) == fold_means

    # Un-imputed episodes fail closed if passed directly to prediction or missing regime mean
    imputed_host_ep = next(
        ep for ep in ds.calibration_episodes if ep.episode_id == "qbm-05__campaign_5600rpm"
    )
    params = TwoNodeParams(
        c_die=4.5,
        c_ch=1000.0,
        r_dc=0.6,
        r_da_inf=1.4,
        r_da_0=0.8,
        r_ca_inf=6.0,
        r_ca_0=1.5,
        alpha=0.95,
    )
    with pytest.raises(ThermalSafetyError, match="missing rpm=None"):
        predict_episodes_two_node([imputed_host_ep], params)
    with pytest.raises(ThermalSafetyError, match="no measured training-fold RPMs"):
        apply_regime_rpm_imputation([imputed_host_ep], {})


def test_real_8fold_lono_cv_integrity_and_two_node_beats_one_node() -> None:
    ds = load_bundled_telemetry()
    suite = run_full_calibration_and_lono_cv(ds, dt_opt=2.0, dt_eval=1.0)

    measured_5600 = {
        ep.host: ep.rpm
        for ep in ds.calibration_episodes
        if ep.regime == "5600_rpm_campaign" and ep.rpm_measured and ep.rpm is not None
    }

    # All 8 QBM1250 nodes appear exactly once as held-out fold with strict zero-leakage
    held_hosts_2 = [f.held_out_host for f in suite.two_node.lono_folds]
    assert sorted(held_hosts_2) == sorted(QBM_HOSTS)
    for fold in suite.two_node.lono_folds:
        assert fold.held_out_host not in fold.train_hosts
        assert len(fold.train_hosts) == 7
        assert fold.n_train_obs + fold.n_test_obs == ds.total_calibration_obs
        expected_vals = [v for h, v in measured_5600.items() if h != fold.held_out_host]
        expected_fold_mean = round(sum(expected_vals) / len(expected_vals), 4)
        assert fold.fold_imputed_rpm_by_regime["5600_rpm_campaign"] == pytest.approx(
            expected_fold_mean, abs=1e-4
        )

    m1 = suite.one_node.lono_overall_metrics
    m2 = suite.two_node.lono_overall_metrics
    assert m2.n_obs == ds.total_calibration_obs
    assert m1.n_obs == ds.total_calibration_obs

    # 2-node chassis heat-soak model dramatically beats 1-node in unseen-host leak-free LONO CV
    assert m2.rmse_c == pytest.approx(4.0442, abs=0.02)
    assert m1.rmse_c == pytest.approx(7.5117, abs=0.02)
    assert m2.rmse_c < 5.0
    assert m2.rmse_c < m1.rmse_c - 2.0
    assert suite.lono_rmse_reduction_pct > 45.0
    assert m2.mae_c <= m2.rmse_c <= m2.max_abs_error_c
    assert m2.pi95_empirical_low_c < 0.0 < m2.pi95_empirical_high_c
    assert math.isfinite(m2.pi95_symmetric_halfwidth_c)
    assert suite.two_node.external_holdout_metrics is not None
    assert suite.two_node.external_holdout_metrics.n_obs == 63
