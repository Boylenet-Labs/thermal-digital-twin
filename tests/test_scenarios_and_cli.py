"""Tests for scenario suites, 85 C preservation, provenance tags, zero-network HTML, and CLI."""

from __future__ import annotations

import json
import pathlib
import re

from qbm_thermal_twin.cli import main as cli_main
from qbm_thermal_twin.model import TwoNodeParams, analytical_two_node_step
from qbm_thermal_twin.safety import HARD_STOP_CEILING_C, SIMULATION_LABEL
from qbm_thermal_twin.scenarios import (
    PredictiveHysteresisGate,
    ScenarioSpec,
    compute_time_to_85_map,
    run_scenario_suite,
    simulate_scenario,
)
from qbm_thermal_twin.telemetry import WorkloadPowerWaveform, load_bundled_telemetry


def _calibrated_reference_params() -> TwoNodeParams:
    return TwoNodeParams(
        c_die=4.07,
        c_ch=1011.4,
        r_dc=0.622,
        r_da_inf=1.44,
        r_da_0=0.753,
        r_ca_inf=9.99,
        r_ca_0=1.165,
        alpha=0.964,
    )


def test_scenario_suite_group_a_breaches_and_group_b_mitigates_with_provenance() -> None:
    ds = load_bundled_telemetry()
    params = _calibrated_reference_params()
    scenarios, t85 = run_scenario_suite(params, ds)
    by_id = {s.scenario_id: s for s in scenarios}

    # Every simulated scenario & time-to-85 point carries mandatory non-clearance label
    for s in scenarios:
        assert s.simulation_provenance == SIMULATION_LABEL
        assert s.live_clearance_granted is False
        assert s.hard_stop_ceiling_c == HARD_STOP_CEILING_C
    for pt in t85:
        assert pt.simulation_provenance == SIMULATION_LABEL
        assert pt.live_clearance_granted is False

    # Group (a): Locked 1680 RPM C=16 & Q74 burst breach 85 C; C=1 long soak also breaches!
    assert by_id["locked_1680_q74_burst"].breached_85c is True
    assert by_id["locked_1680_c16"].breached_85c is True
    assert by_id["locked_1680_c1"].breached_85c is True
    assert by_id["locked_1680_c16"].time_to_85c_s is not None
    assert by_id["locked_1680_c16"].time_to_85c_s < 30.0

    # Group (b): Auto-EC + stagger (+15s / +30s) + predictive hysteresis gate keeps peak < 85 C!
    for mitigated_id in (
        "auto_ec_c16_stagger15_gate",
        "auto_ec_c16_stagger30_gate",
        "auto_ec_q74_burst_stagger15_gate",
        "locked_1680_c16_gate_only",
        "auto_ec_c1",
    ):
        assert by_id[mitigated_id].breached_85c is False
        assert by_id[mitigated_id].peak_t_die_c < HARD_STOP_CEILING_C
        assert by_id[mitigated_id].headroom_to_85c_c > 0.0

    # Staggering lowers peak temperature vs unstaggered Auto-EC C=16
    assert (
        by_id["auto_ec_c16_stagger30"].peak_t_die_c
        < by_id["auto_ec_c16_stagger15"].peak_t_die_c
        < by_id["auto_ec_c16_unstaggered"].peak_t_die_c
    )


def test_hard_stop_85c_latches_under_extreme_synthetic_overload() -> None:
    params = _calibrated_reference_params()
    extreme_wf = WorkloadPowerWaveform(
        config="EXTREME",
        source_run="synthetic_overload",
        source_host="test",
        active_hosts=1,
        slots_per_host=4,
        duration_s=60.0,
        mean_pkg_w=160.0,
        peak_pkg_w=160.0,
        idle_pkg_w=11.5,
        offset_s=(0.0, 60.0),
        pkg_w=(160.0, 160.0),
    )
    # Disable predictive lookahead (0 s) and force extreme 160 W step so 85 C hard stop MUST latch
    gate = PredictiveHysteresisGate(
        admit_cap_c=75.0,
        throttle_c=82.0,
        hard_stop_c=85.0,
        lookahead_s=0.0,
        admit_cap_power_scale=0.95,
        throttle_power_scale=0.85,
    )
    spec = ScenarioSpec(
        scenario_id="extreme_latch",
        group="test",
        label="Extreme Overload",
        concurrency="EXTREME",
        waveform_key="EXTREME",
        fan_mode="locked_1680",
        stagger_s=0.0,
        use_predictive_gate=True,
    )
    res = simulate_scenario(params, extreme_wf, spec, gate=gate)
    assert res.gate_hard_stop_triggered is True
    assert res.sampled_gate_state[-1] == "HARD_STOP"
    # After hard stop sheds load to idle, final temperature recovers well below 85 C
    assert res.final_t_die_c < 70.0


def test_time_to_85_map_monotonic_in_power_and_rpm() -> None:
    params = _calibrated_reference_params()
    pts = compute_time_to_85_map(
        params,
        rpms=(1680.0, 5600.0),
        powers_w=(40.0, 60.0, 80.0),
        horizon_s=1800.0,
        dt_s=0.5,
    )
    by_key = {(pt.rpm, pt.power_w): pt for pt in pts}
    # Higher power trips faster at fixed RPM
    t40 = by_key[(1680.0, 40.0)].time_to_85c_s
    t60 = by_key[(1680.0, 60.0)].time_to_85c_s
    t80 = by_key[(1680.0, 80.0)].time_to_85c_s
    assert t40 is not None and t60 is not None and t80 is not None
    assert t40 > t60 > t80

    # Higher RPM extends time-to-85 C at fixed power
    t60_hi = by_key[(5600.0, 60.0)].time_to_85c_s
    assert t60_hi is not None and t60_hi > t60


def test_time_to_85_map_continues_integration_through_full_horizon_after_crossing() -> None:
    """Regression test for Codex Blocker 1: record first 85 C crossing AND integrate full 1800 s."""
    params = TwoNodeParams(
        c_die=4.04481,
        c_ch=1002.51895,
        r_dc=0.62162,
        r_da_inf=1.43835,
        r_da_0=0.75048,
        r_ca_inf=9.99265,
        r_ca_0=1.21150,
        alpha=0.96150,
    )
    pts = compute_time_to_85_map(params, horizon_s=1800.0, dt_s=0.5)
    assert len(pts) == 48
    by_key = {(pt.rpm, pt.power_w): pt for pt in pts}

    # Verify every single sweep entry matches exact analytical 1,800 s temperature (<0.01 C)
    crossing_count = 0
    for pt in pts:
        td0, tc0 = params.steady_state_temps(11.5, pt.rpm, pt.t_amb_c)
        td_1800_exact, _ = analytical_two_node_step(
            params, 1800.0, td0, tc0, pt.power_w, pt.rpm, pt.t_amb_c
        )
        assert pt.horizon_s == 1800.0
        assert pt.first_85c_crossing_s == pt.time_to_85c_s
        assert pt.unmitigated_horizon_peak_c == pt.peak_t_die_within_horizon_c
        assert abs(pt.unmitigated_horizon_peak_c - td_1800_exact) < 0.01
        if pt.reaches_85c_within_horizon:
            crossing_count += 1
            assert pt.first_85c_crossing_s is not None
            assert pt.unmitigated_horizon_peak_c > HARD_STOP_CEILING_C

    assert crossing_count == 36
    # Specific Codex benchmark point: 1,680 RPM and 50 W -> crosses 85 C at ~171.0 s,
    # continues to ~119.88 C at 1,800 s (NOT truncated at 85.01 C!)
    pt_50 = by_key[(1680.0, 50.0)]
    assert pt_50.first_85c_crossing_s is not None
    assert 150.0 < pt_50.first_85c_crossing_s < 200.0
    assert abs(pt_50.unmitigated_horizon_peak_c - 119.88) < 0.05
    d50 = pt_50.to_dict()
    assert d50["first_85c_crossing_s"] == d50["time_to_85c_s"]
    assert d50["unmitigated_horizon_peak_c"] == d50["peak_t_die_within_horizon_c"]
    assert d50["unmitigated_horizon_peak_c"] > 119.8


def test_cli_report_generates_valid_json_memo_and_zero_network_html(
    tmp_path: pathlib.Path,
) -> None:
    rc = cli_main(["report", "--output-dir", str(tmp_path), "--dt-opt", "2.0", "--dt-eval", "1.0"])
    assert rc == 0

    json_path = tmp_path / "thermal_twin_report.json"
    md_path = tmp_path / "THERMAL_TWIN_MEMO.md"
    html_path = tmp_path / "thermal_twin_report.html"
    assert json_path.is_file()
    assert md_path.is_file()
    assert html_path.is_file()

    # Validate strict JSON structure & mandatory non-clearance labels
    doc = json.loads(json_path.read_text(encoding="utf-8"))
    assert doc["simulation_provenance"] == SIMULATION_LABEL
    assert doc["live_clearance_granted"] is False
    assert doc["hard_stop_ceiling_c"] == 85.0
    assert doc["live_mutations"] == 0
    assert len(doc["simulated_scenarios"]["scenarios"]) == 17
    for sc in doc["simulated_scenarios"]["scenarios"]:
        assert sc["simulation_provenance"] == SIMULATION_LABEL
        assert sc["live_clearance_granted"] is False
        assert sc["trajectory"]["simulation_provenance"] == SIMULATION_LABEL

    # Validate full-horizon peak reporting on Time-to-85 C sweep (Codex Blocker 1)
    t85_pts = {
        (pt["rpm"], pt["power_w"]): pt for pt in doc["simulated_time_to_85c_map"]["points"]
    }
    assert len(t85_pts) == 48
    assert t85_pts[(1680.0, 50.0)]["first_85c_crossing_s"] is not None
    assert t85_pts[(1680.0, 50.0)]["unmitigated_horizon_peak_c"] > 119.0
    assert (
        t85_pts[(1680.0, 50.0)]["unmitigated_horizon_peak_c"]
        == t85_pts[(1680.0, 50.0)]["peak_t_die_within_horizon_c"]
    )

    # Validate Markdown memo contains key forensic + LONO + disclaimer elements & rigorous claims
    md_text = md_path.read_text(encoding="utf-8")
    assert SIMULATION_LABEL in md_text
    assert "05:22:32Z" in md_text
    assert "bm-qbm01" in md_text
    assert "90.0 °C" in md_text
    assert "MT-01" in md_text
    assert "Root Cause Confirmed Quantitatively" not in md_text
    assert "irreducible ~3.5-4.5" not in md_text
    assert "quantitatively consistent" in md_text
    assert "5,601.5" not in md_text
    assert "5601.5" not in md_text

    # Validate zero-network pure-SVG HTML report
    html_text = html_path.read_text(encoding="utf-8")
    assert SIMULATION_LABEL in html_text
    assert "default-src 'none'" in html_text
    assert "base-uri 'none'" in html_text
    assert "form-action 'none'" in html_text
    assert "--safe:" not in html_text
    assert html_text.count("<svg ") == 3
    assert re.search(r"https?://", html_text) is None
    assert "<script" not in html_text.lower()
