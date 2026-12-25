"""Tests for NaN, infinity, negative, boolean, zero-RPM, and 85 C ceiling fail-closed guards."""

from __future__ import annotations

import math

import pytest

from qbm_thermal_twin.model import (
    FanResistanceLaw,
    OneNodeParams,
    TwoNodeParams,
    integrate_one_node_rk4,
    integrate_two_node_rk4,
)
from qbm_thermal_twin.safety import (
    HARD_STOP_CEILING_C,
    ThermalSafetyError,
    dumps_strict_json,
    require_hard_stop_ceiling,
    require_rpm,
)
from qbm_thermal_twin.scenarios import AutoEcFanCurve, PredictiveHysteresisGate


@pytest.mark.parametrize("bad_rpm", [0.0, -1.0, -1680.0, math.nan, math.inf, -math.inf, True])
def test_zero_negative_nan_rpm_fails_closed(bad_rpm: object) -> None:
    law = FanResistanceLaw(r_inf=1.0, r_0=1.0, alpha=0.8)
    with pytest.raises(ThermalSafetyError):
        require_rpm(bad_rpm)  # type: ignore[arg-type]
    with pytest.raises(ThermalSafetyError):
        law.evaluate(bad_rpm)  # type: ignore[arg-type]


def test_negative_or_nan_thermal_parameters_fail_closed() -> None:
    with pytest.raises(ThermalSafetyError):
        OneNodeParams(c_die=0.0, r_da_inf=1.0, r_da_0=1.0, alpha=0.8)
    with pytest.raises(ThermalSafetyError):
        OneNodeParams(c_die=-5.0, r_da_inf=1.0, r_da_0=1.0, alpha=0.8)
    with pytest.raises(ThermalSafetyError):
        OneNodeParams(c_die=math.nan, r_da_inf=1.0, r_da_0=1.0, alpha=0.8)
    with pytest.raises(ThermalSafetyError):
        TwoNodeParams(
            c_die=5.0,
            c_ch=-100.0,
            r_dc=0.6,
            r_da_inf=1.0,
            r_da_0=1.0,
            r_ca_inf=2.0,
            r_ca_0=1.0,
            alpha=0.8,
        )
    with pytest.raises(ThermalSafetyError):
        TwoNodeParams(
            c_die=5.0,
            c_ch=500.0,
            r_dc=0.0,
            r_da_inf=1.0,
            r_da_0=1.0,
            r_ca_inf=2.0,
            r_ca_0=1.0,
            alpha=0.8,
        )
    with pytest.raises(ThermalSafetyError):
        FanResistanceLaw(r_inf=0.0, r_0=0.0, alpha=0.8)


def test_integrator_rejects_negative_power_nan_ambient_and_stalled_rpm() -> None:
    p1 = OneNodeParams(c_die=10.0, r_da_inf=1.0, r_da_0=1.0, alpha=0.8)
    p2 = TwoNodeParams(
        c_die=5.0,
        c_ch=500.0,
        r_dc=0.6,
        r_da_inf=1.0,
        r_da_0=1.0,
        r_ca_inf=2.0,
        r_ca_0=1.0,
        alpha=0.8,
    )

    with pytest.raises(ThermalSafetyError):
        integrate_one_node_rk4(
            p1,
            duration_s=10.0,
            dt_s=0.5,
            t_die0_c=50.0,
            power_fn=lambda _t: -1.0,
            rpm_fn=lambda _t, _td, _tc: 1680.0,
            t_amb_fn=lambda _t: 25.0,
        )

    with pytest.raises(ThermalSafetyError):
        integrate_two_node_rk4(
            p2,
            duration_s=10.0,
            dt_s=0.5,
            t_die0_c=50.0,
            t_ch0_c=45.0,
            power_fn=lambda _t: 20.0,
            rpm_fn=lambda t, _td, _tc: 0.0 if t >= 3.0 else 1680.0,
            t_amb_fn=lambda _t: 25.0,
        )

    with pytest.raises(ThermalSafetyError):
        integrate_two_node_rk4(
            p2,
            duration_s=10.0,
            dt_s=0.5,
            t_die0_c=50.0,
            t_ch0_c=45.0,
            power_fn=lambda _t: 20.0,
            rpm_fn=lambda _t, _td, _tc: 1680.0,
            t_amb_fn=lambda _t: math.nan,
        )

    with pytest.raises(ThermalSafetyError):
        integrate_two_node_rk4(
            p2,
            duration_s=10.0,
            dt_s=0.0,
            t_die0_c=50.0,
            t_ch0_c=45.0,
            power_fn=lambda _t: 20.0,
            rpm_fn=lambda _t, _td, _tc: 1680.0,
            t_amb_fn=lambda _t: 25.0,
        )


def test_85c_hard_stop_ceiling_cannot_be_weakened() -> None:
    assert HARD_STOP_CEILING_C == 85.0
    assert require_hard_stop_ceiling(85.0) == 85.0
    assert require_hard_stop_ceiling(80.0) == 80.0

    for forbidden in (85.01, 86.0, 90.0, 100.0, math.inf, math.nan):
        with pytest.raises(ThermalSafetyError):
            require_hard_stop_ceiling(forbidden)
        with pytest.raises(ThermalSafetyError):
            PredictiveHysteresisGate(hard_stop_c=forbidden)

    # Inverted threshold ordering also fails closed
    with pytest.raises(ThermalSafetyError):
        PredictiveHysteresisGate(admit_cap_c=83.0, throttle_c=82.0, hard_stop_c=85.0)


def test_auto_ec_fan_curve_rejects_non_monotonic_or_zero_rpm() -> None:
    with pytest.raises(ThermalSafetyError):
        AutoEcFanCurve(rpm_idle=0.0, rpm_mid=3200.0, rpm_high=4500.0)
    with pytest.raises(ThermalSafetyError):
        AutoEcFanCurve(rpm_idle=4500.0, rpm_mid=3200.0, rpm_high=1680.0)
    with pytest.raises(ThermalSafetyError):
        AutoEcFanCurve(t_ramp_start_c=70.0, t_mid_c=65.0, t_high_c=80.0)


def test_strict_json_rejects_nan_and_infinity() -> None:
    with pytest.raises(ValueError):
        dumps_strict_json({"temp": math.nan})
    with pytest.raises(ValueError):
        dumps_strict_json({"temp": math.inf})
    out = dumps_strict_json({"temp": 85.0})
    assert "85.0" in out
