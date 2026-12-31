"""Tests for NaN, infinity, negative, boolean, zero-RPM, and 85 C ceiling fail-closed guards."""

from __future__ import annotations

import copy
import json
import math
import pathlib

import pytest

from qbm_thermal_twin.cadence_hysteresis import (
    RackInletReading,
    resolve_valid_rack_ambient_c,
)
from qbm_thermal_twin.cli import main as cli_main
from qbm_thermal_twin.model import (
    FanResistanceLaw,
    OneNodeParams,
    TwoNodeParams,
    analytical_one_node_step,
    analytical_two_node_step,
    integrate_one_node_rk4,
    integrate_two_node_rk4,
)
from qbm_thermal_twin.reporting import _UTC_STAMP_RE, resolve_generated_utc
from qbm_thermal_twin.safety import (
    HARD_STOP_CEILING_C,
    ThermalSafetyError,
    dumps_strict_json,
    require_finite,
    require_hard_stop_ceiling,
    require_rpm,
)
from qbm_thermal_twin.scenarios import AutoEcFanCurve, PredictiveHysteresisGate
from qbm_thermal_twin.telemetry import (
    BUNDLED_SNAPSHOT_PATH,
    QbmTelemetryDataset,
    extract_real_telemetry_from_disk,
    load_bundled_telemetry,
)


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
    with pytest.raises(ValueError, match="Out of range float values"):
        dumps_strict_json({"temp": math.nan})
    with pytest.raises(ValueError, match="Out of range float values"):
        dumps_strict_json({"temp": math.inf})
    out = dumps_strict_json({"temp": 85.0})
    assert "85.0" in out


@pytest.mark.parametrize("bad_value", [math.nan, math.inf, -math.inf, True, False, 10**400, "25"])
def test_require_finite_rejects_nonfinite_bool_and_overflow(bad_value: object) -> None:
    with pytest.raises(ThermalSafetyError):
        require_finite(bad_value, "temp_c")  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_temp", [math.nan, math.inf, -math.inf, True, 10**400])
def test_rack_inlet_and_analytical_steps_reject_invalid_temperatures(bad_temp: object) -> None:
    with pytest.raises(ThermalSafetyError):
        RackInletReading(sensor_id="hv-02", temp_c=bad_temp)  # type: ignore[arg-type]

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
        analytical_one_node_step(p1, 1.0, bad_temp, 10.0, 1680.0, 24.0)  # type: ignore[arg-type]
    with pytest.raises(ThermalSafetyError):
        analytical_two_node_step(
            p2,
            1.0,
            bad_temp,  # type: ignore[arg-type]
            40.0,
            10.0,
            1680.0,
            24.0,
        )
    with pytest.raises(ThermalSafetyError):
        analytical_two_node_step(
            p2,
            1.0,
            40.0,
            bad_temp,  # type: ignore[arg-type]
            10.0,
            1680.0,
            24.0,
        )


def test_resolve_valid_rack_ambient_boundaries_and_invalid_bounds() -> None:
    with pytest.raises(ThermalSafetyError, match="At least one"):
        resolve_valid_rack_ambient_c(())
    for lo, hi in ((55.0, 55.0), (60.0, 5.0), (math.nan, 55.0), (5.0, math.inf)):
        with pytest.raises(ThermalSafetyError):
            resolve_valid_rack_ambient_c(
                (RackInletReading(sensor_id="hv-02", temp_c=25.0),),
                min_valid_c=lo,
                max_valid_c=hi,
            )

    # Exact bounds pass; immediately outside fails closed.
    mean_c, quarantined = resolve_valid_rack_ambient_c(
        (
            RackInletReading(sensor_id="hv-02", temp_c=5.0),
            RackInletReading(sensor_id="hv-03", temp_c=55.0),
        )
    )
    assert mean_c == pytest.approx(30.0)
    assert quarantined == ()
    for oob in (4.99, 55.01):
        with pytest.raises(ThermalSafetyError, match="out-of-range"):
            resolve_valid_rack_ambient_c((RackInletReading(sensor_id="hv-02", temp_c=oob),))


def test_telemetry_dataset_from_dict_validates_strictly() -> None:
    base = json.loads(BUNDLED_SNAPSHOT_PATH.read_text(encoding="utf-8"))
    ds = QbmTelemetryDataset.from_dict(base)
    assert len(ds.calibration_episodes) == len(base["calibration_episodes"])

    # Non-dict root, missing key, extra key
    with pytest.raises(ThermalSafetyError, match="JSON object"):
        QbmTelemetryDataset.from_dict([])  # type: ignore[arg-type]

    missing_schema = copy.deepcopy(base)
    del missing_schema["schema"]
    with pytest.raises(ThermalSafetyError, match="keys mismatch"):
        QbmTelemetryDataset.from_dict(missing_schema)

    extra_key = copy.deepcopy(base)
    extra_key["unexpected"] = 1
    with pytest.raises(ThermalSafetyError, match="keys mismatch"):
        QbmTelemetryDataset.from_dict(extra_key)

    # Mismatched power series length
    bad_len = copy.deepcopy(base)
    bad_len["calibration_episodes"][0]["power_pkg_w"].append(12.0)
    with pytest.raises(ThermalSafetyError, match="power_offset_s"):
        QbmTelemetryDataset.from_dict(bad_len)

    # Empty ambient series
    empty_amb = copy.deepcopy(base)
    empty_amb["calibration_episodes"][0]["ambient_offset_s"] = []
    empty_amb["calibration_episodes"][0]["ambient_c"] = []
    with pytest.raises(ThermalSafetyError, match="non-empty"):
        QbmTelemetryDataset.from_dict(empty_amb)

    # Non-finite, overflow, bool, and stalled RPM values fail closed
    bad_nan = copy.deepcopy(base)
    bad_nan["calibration_episodes"][0]["observations"][0]["temp_c"] = math.nan
    with pytest.raises(ThermalSafetyError, match="finite"):
        QbmTelemetryDataset.from_dict(bad_nan)

    bad_inf = copy.deepcopy(base)
    bad_inf["workload_waveforms"][next(iter(bad_inf["workload_waveforms"]))]["pkg_w"][0] = math.inf
    with pytest.raises(ThermalSafetyError, match="finite"):
        QbmTelemetryDataset.from_dict(bad_inf)

    bad_overflow = copy.deepcopy(base)
    bad_overflow["calibration_episodes"][0]["t0_epoch_s"] = 10**400
    with pytest.raises(ThermalSafetyError, match="overflows"):
        QbmTelemetryDataset.from_dict(bad_overflow)

    bad_bool = copy.deepcopy(base)
    bad_bool["fan_rollout"][0]["post_pwm1"] = True
    with pytest.raises(ThermalSafetyError, match="int"):
        QbmTelemetryDataset.from_dict(bad_bool)

    bad_rpm = copy.deepcopy(base)
    bad_rpm["q74_trip_hosts"][0]["rpm_post_phase2"] = 0.0
    with pytest.raises(ThermalSafetyError, match="strictly positive"):
        QbmTelemetryDataset.from_dict(bad_rpm)

    # Mismatched waveform length
    bad_wf = copy.deepcopy(base)
    wf_key = next(iter(bad_wf["workload_waveforms"]))
    bad_wf["workload_waveforms"][wf_key]["pkg_w"].pop()
    with pytest.raises(ThermalSafetyError, match="offset_s"):
        QbmTelemetryDataset.from_dict(bad_wf)


def test_deterministic_generated_utc_and_source_date_epoch_parity(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stamp = "2026-12-25T12:34:56Z"
    assert resolve_generated_utc(stamp) == stamp
    for bad_stamp in ("2026-12-25 12:34:56Z", "2026-13-01T00:00:00Z", "not-a-timestamp"):
        with pytest.raises(ThermalSafetyError):
            resolve_generated_utc(bad_stamp)

    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1798202096")
    assert resolve_generated_utc() == "2026-12-25T12:34:56Z"
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "-5")
    with pytest.raises(ThermalSafetyError):
        resolve_generated_utc()
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "invalid")
    with pytest.raises(ThermalSafetyError):
        resolve_generated_utc()
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "   ")
    with pytest.raises(ThermalSafetyError):
        resolve_generated_utc()
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "")
    with pytest.raises(ThermalSafetyError):
        resolve_generated_utc()
    monkeypatch.delenv("SOURCE_DATE_EPOCH", raising=False)

    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"
    argv_base = ["report", "--dt-opt", "4.0", "--dt-eval", "2.0", "--generated-utc", stamp]
    assert cli_main([*argv_base, "--output-dir", str(out_a)]) == 0
    assert cli_main([*argv_base, "--output-dir", str(out_b)]) == 0

    json_a = (out_a / "thermal_twin_report.json").read_text(encoding="utf-8")
    json_b = (out_b / "thermal_twin_report.json").read_text(encoding="utf-8")
    html_a = (out_a / "thermal_twin_report.html").read_text(encoding="utf-8")
    html_b = (out_b / "thermal_twin_report.html").read_text(encoding="utf-8")
    assert json_a == json_b
    assert html_a == html_b
    assert json.loads(json_a)["generated_utc"] == stamp
    assert f"Generated UTC: <code>{stamp}</code>" in html_a


@pytest.mark.parametrize("field", ["source_provenance", "q74_trip_summary"])
@pytest.mark.parametrize("bad_val", [math.nan, math.inf, -math.inf])
def test_telemetry_metadata_rejects_nested_nonfinite_floats(field: str, bad_val: float) -> None:
    base = json.loads(BUNDLED_SNAPSHOT_PATH.read_text(encoding="utf-8"))
    # Positive control: unmodified snapshot metadata passes cleanly.
    ok_ds = QbmTelemetryDataset.from_dict(base)
    assert ok_ds.source_provenance["q74_recontainment"]["bytes"] == 488
    assert ok_ds.q74_trip_summary["valid_inlet_proxy_052159z_c"] == 24.67

    nested_dict = copy.deepcopy(base)
    nested_dict[field]["nested"] = {"deep": bad_val}
    with pytest.raises(ThermalSafetyError, match="finite"):
        QbmTelemetryDataset.from_dict(nested_dict)

    nested_list = copy.deepcopy(base)
    nested_list[field]["nested_list"] = [1.0, {"x": [bad_val]}]
    with pytest.raises(ThermalSafetyError, match="finite"):
        QbmTelemetryDataset.from_dict(nested_list)


def test_telemetry_trip_summary_rejects_nan_metric_used_by_memo() -> None:
    base = json.loads(BUNDLED_SNAPSHOT_PATH.read_text(encoding="utf-8"))
    base["q74_trip_summary"]["qbm8_pkg_sum_052149z_w"] = math.nan
    with pytest.raises(ThermalSafetyError, match="finite"):
        QbmTelemetryDataset.from_dict(base)


@pytest.mark.parametrize("field", ["source_provenance", "q74_trip_summary"])
@pytest.mark.parametrize("bad_key", [1, None, ("a",), True])
def test_telemetry_metadata_rejects_non_str_mapping_keys(field: str, bad_key: object) -> None:
    base = json.loads(BUNDLED_SNAPSHOT_PATH.read_text(encoding="utf-8"))

    top_level = copy.deepcopy(base)
    top_level[field][bad_key] = "value"
    with pytest.raises(ThermalSafetyError, match="str"):
        QbmTelemetryDataset.from_dict(top_level)

    nested = copy.deepcopy(base)
    nested[field]["nested"] = [{bad_key: "value"}]
    with pytest.raises(ThermalSafetyError, match="str"):
        QbmTelemetryDataset.from_dict(nested)


@pytest.mark.parametrize("field", ["source_provenance", "q74_trip_summary"])
@pytest.mark.parametrize("bad_container", [(1, 2), {1, 2}])
def test_telemetry_metadata_rejects_non_json_containers(field: str, bad_container: object) -> None:
    base = json.loads(BUNDLED_SNAPSHOT_PATH.read_text(encoding="utf-8"))
    base[field]["invalid"] = bad_container
    with pytest.raises(ThermalSafetyError, match="JSON-compatible"):
        QbmTelemetryDataset.from_dict(base)


@pytest.mark.parametrize("bad_const", ["NaN", "Infinity", "-Infinity"])
def test_load_bundled_telemetry_rejects_nonfinite_json_constants(
    tmp_path: pathlib.Path, bad_const: str
) -> None:
    base = json.loads(BUNDLED_SNAPSHOT_PATH.read_text(encoding="utf-8"))
    base["q74_trip_summary"]["nested_probe"] = "__NONFINITE_CONST__"
    bad_path = tmp_path / f"snapshot_{bad_const}.json"
    bad_path.write_text(
        json.dumps(base).replace('"__NONFINITE_CONST__"', bad_const),
        encoding="utf-8",
    )
    with pytest.raises(ThermalSafetyError, match="Non-finite JSON constant"):
        load_bundled_telemetry(bad_path)

    # Also verify raw receipt JSON loading fails closed on non-finite constants.
    receipts_dir = tmp_path / f"receipts_{bad_const}"
    first_receipt = receipts_dir / "thermal_trip" / "THERMAL_RECONTAINMENT_RECEIPT.json"
    first_receipt.parent.mkdir(parents=True)
    first_receipt.write_text(f'{{"kill_internal_s": {bad_const}}}\n', encoding="utf-8")
    with pytest.raises(ThermalSafetyError, match="Non-finite JSON constant"):
        extract_real_telemetry_from_disk(
            receipts_dir=receipts_dir,
            power_dir=tmp_path / "power",
            envelope_json=tmp_path / "envelope.json",
        )


def test_unicode_digits_rejected_in_source_date_epoch_and_utc_stamp_regex(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Positive control: valid ASCII epoch "0" and UTC stamp still pass cleanly.
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "0")
    assert resolve_generated_utc() == "1970-01-01T00:00:00Z"
    assert resolve_generated_utc("1970-01-01T00:00:00Z") == "1970-01-01T00:00:00Z"
    assert _UTC_STAMP_RE.fullmatch("2026-12-25T12:34:56Z") is not None

    for bad_epoch in ("\u0660", "\u0662", "\u0660\u0661", "\u00b2", "\uff10", "123\u0660"):
        monkeypatch.setenv("SOURCE_DATE_EPOCH", bad_epoch)
        with pytest.raises(ThermalSafetyError, match="SOURCE_DATE_EPOCH"):
            resolve_generated_utc()

    for bad_stamp in (
        "\u0662\u0660\u0662\u0666-12-25T12:34:56Z",
        "2026-12-25T12:34:5\u0660Z",
        "\uff12\uff10\uff12\uff16-12-25T12:34:56Z",
    ):
        assert _UTC_STAMP_RE.fullmatch(bad_stamp) is None
        with pytest.raises(ThermalSafetyError, match="generated_utc"):
            resolve_generated_utc(bad_stamp)
