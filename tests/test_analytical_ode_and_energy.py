"""Tests for exact analytical RC step-response accuracy (<0.01 C), RK4 order, and energy balance."""

from __future__ import annotations

import math

import pytest

from qbm_thermal_twin.calibration import (
    _CompiledEpisode,
    _eval_two_node_compiled,
)
from qbm_thermal_twin.model import (
    FanResistanceLaw,
    OneNodeParams,
    TwoNodeParams,
    analytical_one_node_step,
    analytical_two_node_step,
    check_two_node_energy_balance,
    integrate_one_node_rk4,
    integrate_two_node_rk4,
)
from qbm_thermal_twin.telemetry import ThermalEpisode, ThermalObservation


def test_one_node_rk4_matches_exact_closed_form_exponential_below_0_01c() -> None:
    params = OneNodeParams(c_die=20.0, r_da_inf=0.5, r_da_0=0.9, alpha=0.8)
    rpm = 2400.0
    t_amb = 24.5
    p_step = 65.0
    t0 = 42.0

    traj = integrate_one_node_rk4(
        params,
        duration_s=120.0,
        dt_s=0.5,
        t_die0_c=t0,
        power_fn=lambda _t: p_step,
        rpm_fn=lambda _t, _td, _tc: rpm,
        t_amb_fn=lambda _t: t_amb,
    )

    max_err = 0.0
    for t_s, td_num in zip(traj.times_s, traj.t_die_c, strict=True):
        td_exact = analytical_one_node_step(params, t_s, t0, p_step, rpm, t_amb)
        max_err = max(max_err, abs(td_num - td_exact))

    assert max_err < 1e-4
    assert max_err < 0.01


def test_two_node_rk4_heating_and_cooling_match_exact_closed_form_below_0_01c() -> None:
    params = TwoNodeParams(
        c_die=5.0,
        c_ch=850.0,
        r_dc=0.60,
        r_da_inf=1.5,
        r_da_0=0.8,
        r_ca_inf=5.0,
        r_ca_0=2.0,
        alpha=0.9,
    )
    rpm = 1680.0
    t_amb = 25.0

    # Heating step from cool initial state
    traj_heat = integrate_two_node_rk4(
        params,
        duration_s=180.0,
        dt_s=0.25,
        t_die0_c=52.0,
        t_ch0_c=48.0,
        power_fn=lambda _t: 72.0,
        rpm_fn=lambda _t, _td, _tc: rpm,
        t_amb_fn=lambda _t: t_amb,
    )
    max_err_die = 0.0
    max_err_ch = 0.0
    for t_s, td_n, tc_n in zip(
        traj_heat.times_s, traj_heat.t_die_c, traj_heat.t_ch_c, strict=True
    ):
        td_ex, tc_ex = analytical_two_node_step(params, t_s, 52.0, 48.0, 72.0, rpm, t_amb)
        max_err_die = max(max_err_die, abs(td_n - td_ex))
        max_err_ch = max(max_err_ch, abs(tc_n - tc_ex))
    assert max_err_die < 1e-4
    assert max_err_ch < 1e-4
    assert max_err_die < 0.01

    # Cooling step from hot state down to idle
    traj_cool = integrate_two_node_rk4(
        params,
        duration_s=120.0,
        dt_s=0.25,
        t_die0_c=90.0,
        t_ch0_c=68.0,
        power_fn=lambda _t: 11.0,
        rpm_fn=lambda _t, _td, _tc: 4500.0,
        t_amb_fn=lambda _t: t_amb,
    )
    max_cool_err = max(
        abs(td_n - analytical_two_node_step(params, t_s, 90.0, 68.0, 11.0, 4500.0, t_amb)[0])
        for t_s, td_n in zip(traj_cool.times_s, traj_cool.t_die_c, strict=True)
    )
    assert max_cool_err < 1e-4
    assert max_cool_err < 0.01


def test_rk4_fourth_order_temporal_convergence() -> None:
    params = TwoNodeParams(
        c_die=6.0,
        c_ch=400.0,
        r_dc=0.5,
        r_da_inf=1.2,
        r_da_0=0.8,
        r_ca_inf=3.0,
        r_ca_0=1.5,
        alpha=0.8,
    )
    t_end = 10.0
    exact_td, _ = analytical_two_node_step(params, t_end, 45.0, 40.0, 60.0, 3200.0, 24.0)

    def _err(dt: float) -> float:
        tr = integrate_two_node_rk4(
            params,
            duration_s=t_end,
            dt_s=dt,
            t_die0_c=45.0,
            t_ch0_c=40.0,
            power_fn=lambda _t: 60.0,
            rpm_fn=lambda _t, _td, _tc: 3200.0,
            t_amb_fn=lambda _t: 24.0,
        )
        return abs(tr.t_die_c[-1] - exact_td)

    e_coarse = _err(1.0)
    e_fine = _err(0.5)
    # Halving dt in RK4 reduces error by ~2^4 = 16x
    ratio = e_coarse / e_fine
    assert ratio > 14.0


def test_two_node_thermal_energy_conservation_time_varying_power_and_rpm() -> None:
    params = TwoNodeParams(
        c_die=4.5,
        c_ch=1000.0,
        r_dc=0.62,
        r_da_inf=1.4,
        r_da_0=0.8,
        r_ca_inf=6.0,
        r_ca_0=1.5,
        alpha=0.95,
    )
    traj = integrate_two_node_rk4(
        params,
        duration_s=240.0,
        dt_s=0.1,
        t_die0_c=55.0,
        t_ch0_c=50.0,
        power_fn=lambda t: 12.0 + 45.0 * (0.5 + 0.5 * math.sin(t / 15.0)),
        rpm_fn=lambda t, _td, _tc: 1680.0 + 2500.0 * (0.5 - 0.5 * math.cos(t / 30.0)),
        t_amb_fn=lambda t: 24.0 + 0.01 * t,
    )
    bal = check_two_node_energy_balance(params, traj)
    assert bal.energy_in_j > 5000.0
    assert bal.relative_error < 1e-4


def test_compiled_fast_rk4_matches_reference_two_node_rk4_machine_precision() -> None:
    params = TwoNodeParams(
        c_die=4.5,
        c_ch=1000.0,
        r_dc=0.62,
        r_da_inf=1.4,
        r_da_0=0.8,
        r_ca_inf=6.0,
        r_ca_0=1.5,
        alpha=0.95,
    )
    ep = ThermalEpisode(
        episode_id="eq_check",
        host="qbm-01",
        regime="test",
        rpm=1680.0,
        rpm_measured=True,
        t0_utc="2026-12-25T00:00:00Z",
        t0_epoch_s=0.0,
        duration_s=60.0,
        power_offset_s=(0.0, 20.0, 40.0, 60.0),
        power_pkg_w=(12.0, 68.0, 45.0, 12.0),
        ambient_offset_s=(0.0, 60.0),
        ambient_c=(24.0, 26.0),
        observations=(
            ThermalObservation(offset_s=10.0, ts_utc="t10", temp_c=0.0, sub_run="s"),
            ThermalObservation(offset_s=25.0, ts_utc="t25", temp_c=0.0, sub_run="s"),
            ThermalObservation(offset_s=50.0, ts_utc="t50", temp_c=0.0, sub_run="s"),
        ),
    )
    ce = _CompiledEpisode(ep, dt_step=1.0)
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
    fast_preds = _eval_two_node_compiled(ce, raw)

    assert ep.rpm is not None
    ep_rpm = ep.rpm
    td0, tc0 = params.steady_state_temps(ep.power_at(0.0), ep_rpm, ep.ambient_at(0.0))
    ref_traj = integrate_two_node_rk4(
        params,
        duration_s=60.0,
        dt_s=1.0,
        t_die0_c=td0,
        t_ch0_c=tc0,
        power_fn=ep.power_at,
        rpm_fn=lambda _t, _td, _tc: ep_rpm,
        t_amb_fn=ep.ambient_at,
    )
    for fast_val, obs in zip(fast_preds, ep.observations, strict=True):
        idx = int(obs.offset_s)
        assert abs(fast_val - ref_traj.t_die_c[idx]) < 1e-11


def test_fan_resistance_law_monotonicity_and_rpm_min_clamp() -> None:
    law = FanResistanceLaw(r_inf=1.0, r_0=1.2, alpha=0.85, rpm_ref=5600.0, rpm_min=600.0)
    r_5600 = law.evaluate(5600.0)
    r_3200 = law.evaluate(3200.0)
    r_1680 = law.evaluate(1680.0)
    r_600 = law.evaluate(600.0)
    r_200 = law.evaluate(200.0)  # positive but below rpm_min -> clamped at 600 RPM

    assert r_5600 == pytest.approx(2.2, rel=1e-12)
    assert r_5600 < r_3200 < r_1680 < r_600
    assert r_200 == pytest.approx(r_600, rel=1e-12)
