"""Tests for 60 s vs 120 s telemetry cadence, progressive (24 -> 28 -> 32) thermal
hysteresis, slow-poll timeout fault injection, python3 -O safety, and OPSEC hygiene."""

from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import re
import subprocess
import sys
from dataclasses import replace

import pytest

from qbm_thermal_twin.cadence_hysteresis import (
    CALIBRATED_REFERENCE_TWO_NODE_PARAMS,
    DEFAULT_COMPUTE_NODES,
    DEFAULT_CONCURRENCY_LADDER,
    DEFAULT_HYPERVISOR_INLETS,
    ComputeNodeProfile,
    ProgressiveHysteresisPolicy,
    RackInletReading,
    SlowPollFault,
    TelemetryCadenceConfig,
    WorkloadLoadProfile,
    _rk4_step_node,
    analytical_worst_case_age_s,
    compare_60s_vs_120s_cadence,
    default_compute_node_profiles,
    default_rack_inlet_readings,
    distribute_slots_across_nodes,
    make_back_to_back_slow_poll_faults,
    resolve_valid_rack_ambient_c,
    simulate_cadence_and_hysteresis,
)
from qbm_thermal_twin.cli import main as cli_main
from qbm_thermal_twin.safety import (
    ELECTRICAL_CLEARANCE_STATUS,
    FRESHNESS_ABORT_CEILING_S,
    HARD_STOP_CEILING_C,
    LIVE_MUTATIONS,
    SIMULATION_LABEL,
    ThermalSafetyError,
    dumps_strict_json,
    require_freshness_abort_ceiling,
)
from qbm_thermal_twin.scenarios import AutoEcFanCurve

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
EXPECTED_LICENSE_SHA256 = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"


def test_analytical_worst_case_age_proves_60s_vs_120s_margin_and_3x_abort() -> None:
    # Healthy baseline (0 faults)
    assert analytical_worst_case_age_s(60.0, 0, 68.0, 4.0) == pytest.approx(64.0)
    assert analytical_worst_case_age_s(120.0, 0, 68.0, 4.0) == pytest.approx(124.0)

    # Single 68 s slow-poll timeout: 60 s recovers at 132 s; 120 s already exceeds 240 s (244 s)
    assert analytical_worst_case_age_s(60.0, 1, 68.0, 4.0, all_timed_out=True) == pytest.approx(
        132.0
    )
    assert analytical_worst_case_age_s(120.0, 1, 68.0, 4.0, all_timed_out=True) == pytest.approx(
        244.0
    )

    # Back-to-back 2x 68 s slow-poll timeouts: 60 s = 200 s (< 240 s), 120 s = 364 s (>= 240 s)
    age_60_2x = analytical_worst_case_age_s(60.0, 2, 68.0, 4.0, all_timed_out=True)
    age_120_2x = analytical_worst_case_age_s(120.0, 2, 68.0, 4.0, all_timed_out=True)
    assert age_60_2x == pytest.approx(200.0)
    assert age_60_2x < FRESHNESS_ABORT_CEILING_S
    assert age_120_2x == pytest.approx(364.0)
    assert age_120_2x >= FRESHNESS_ABORT_CEILING_S

    # Mixed 2x 68 s (1 timeout + 1 slow 68 s commit): 60 s = 196 s (< 240 s), 120 s = 308 s
    assert analytical_worst_case_age_s(60.0, 2, 68.0, 4.0, all_timed_out=False) == pytest.approx(
        196.0
    )
    assert analytical_worst_case_age_s(120.0, 2, 68.0, 4.0, all_timed_out=False) == pytest.approx(
        308.0
    )

    # Negative control: 3x 68 s consecutive timeouts MUST breach 240 s even at 60 s cadence
    age_60_3x = analytical_worst_case_age_s(60.0, 3, 68.0, 4.0, all_timed_out=True)
    assert age_60_3x == pytest.approx(268.0)
    assert age_60_3x >= FRESHNESS_ABORT_CEILING_S


def test_60s_eliminates_false_stale_trip_under_back_to_back_68s_polls_while_120s_aborts() -> None:
    report = compare_60s_vs_120s_cadence()

    assert report.simulation_provenance == SIMULATION_LABEL
    assert report.live_clearance_granted is False
    assert report.electrical_clearance_status == ELECTRICAL_CLEARANCE_STATUS
    assert report.live_mutations == LIVE_MUTATIONS == 0

    r60 = report.cadence_60s_back_to_back_68s
    r120 = report.cadence_120s_back_to_back_68s

    # Positive control (60 s): survives back-to-back 68 s slow-poll timeouts, scales 24->28->32
    assert r60.stale_abort_triggered is False
    assert r60.thermal_abort_triggered is False
    assert r60.abort_reason == "NONE"
    assert r60.peak_telemetry_age_s == pytest.approx(200.0)
    assert r60.freshness_headroom_s == pytest.approx(40.0)
    assert r60.concurrency_sequence == (24, 28, 32)
    assert r60.reached_max_stage is True
    assert r60.final_concurrency == 32
    assert r60.breached_85c is False
    assert r60.peak_true_t_die_c < HARD_STOP_CEILING_C
    assert r60.simulation_provenance == SIMULATION_LABEL
    assert r60.live_clearance_granted is False

    # Contrast (120 s): identical 2x 68 s fault triggers false-positive STALE_TELEMETRY_ABORT
    assert r120.stale_abort_triggered is True
    assert r120.stale_abort_time_s == pytest.approx(FRESHNESS_ABORT_CEILING_S)
    assert r120.thermal_abort_triggered is False
    assert r120.abort_reason == "STALE_TELEMETRY_ABORT"
    assert r120.peak_telemetry_age_s == pytest.approx(364.0)
    assert r120.freshness_headroom_s < 0.0
    assert r120.final_concurrency == 0
    assert r120.reached_max_stage is False
    assert r120.breached_85c is False  # Thermally healthy: proves false-positive stale trip!
    assert r120.peak_true_t_die_c < 75.0


def test_mid_run_and_mixed_back_to_back_68s_faults_preserve_60s_advantage() -> None:
    # Mid-run injection (after healthy polls 1..2): still exact 200 s peak age on 60 s, abort on 120
    mid_faults = make_back_to_back_slow_poll_faults(start_poll_index=3, count=2, duration_s=68.0)
    res_60_mid = simulate_cadence_and_hysteresis(
        TelemetryCadenceConfig(cadence_s=60.0, faults=mid_faults),
        scenario_id="mid_run_60s",
        duration_s=900.0,
    )
    res_120_mid = simulate_cadence_and_hysteresis(
        TelemetryCadenceConfig(cadence_s=120.0, faults=mid_faults),
        scenario_id="mid_run_120s",
        duration_s=900.0,
    )
    assert res_60_mid.stale_abort_triggered is False
    assert res_60_mid.peak_telemetry_age_s == pytest.approx(200.0)
    assert res_60_mid.concurrency_sequence == (24, 28, 32)
    assert res_120_mid.stale_abort_triggered is True
    assert res_120_mid.abort_reason == "STALE_TELEMETRY_ABORT"

    # Mixed 2x 68 s (poll 1 times out at 68 s, poll 2 commits late at 68 s)
    mixed_faults = (
        SlowPollFault(poll_index=1, duration_s=68.0, timed_out=True, label="timeout_68s"),
        SlowPollFault(poll_index=2, duration_s=68.0, timed_out=False, label="late_commit_68s"),
    )
    res_60_mix = simulate_cadence_and_hysteresis(
        TelemetryCadenceConfig(cadence_s=60.0, faults=mixed_faults),
        scenario_id="mixed_60s",
        duration_s=600.0,
    )
    res_120_mix = simulate_cadence_and_hysteresis(
        TelemetryCadenceConfig(cadence_s=120.0, faults=mixed_faults),
        scenario_id="mixed_120s",
        duration_s=600.0,
    )
    assert res_60_mix.stale_abort_triggered is False
    assert res_60_mix.peak_telemetry_age_s == pytest.approx(196.0)
    assert res_120_mix.stale_abort_triggered is True
    assert res_120_mix.stale_abort_time_s == pytest.approx(240.0)
    assert res_120_mix.peak_telemetry_age_s == pytest.approx(308.0)


def test_60s_cadence_preserves_240s_freshness_abort_on_triple_68s_and_hard_outage() -> None:
    report = compare_60s_vs_120s_cadence()
    r3 = report.cadence_60s_triple_68s_freshness_control
    assert r3.stale_abort_triggered is True
    assert r3.stale_abort_time_s == pytest.approx(240.0)
    assert r3.abort_reason == "STALE_TELEMETRY_ABORT"
    assert r3.peak_telemetry_age_s == pytest.approx(268.0)
    assert r3.final_concurrency == 0
    assert r3.concurrency_sequence == (24, 0)

    # Hard collector outage starting at t = 120 s (after healthy poll 1 sampled at t = 60 s)
    r_outage = simulate_cadence_and_hysteresis(
        TelemetryCadenceConfig(cadence_s=60.0, collector_outage_start_s=120.0),
        scenario_id="collector_outage_60s",
        duration_s=600.0,
    )
    assert r_outage.stale_abort_triggered is True
    # Last fresh sample was t = 60.0 s -> freshness abort MUST fire at 60 + 240 = 300.0 s
    assert r_outage.stale_abort_time_s == pytest.approx(300.0)
    assert r_outage.abort_reason == "STALE_TELEMETRY_ABORT"
    assert r_outage.final_concurrency == 0


def test_no_premature_promotion_during_overdue_slow_poll_blind_gap() -> None:
    faults = make_back_to_back_slow_poll_faults(start_poll_index=1, count=2, duration_s=68.0)
    res = simulate_cadence_and_hysteresis(
        TelemetryCadenceConfig(cadence_s=60.0, faults=faults),
        scenario_id="blind_gap_dwell_guard",
        policy=ProgressiveHysteresisPolicy(promote_dwell_s=90.0),
        duration_s=600.0,
    )
    # Blind gap runs from t = 64 s until poll 3 commits at t = 200 s.
    # No PROMOTE transition may occur during the blind gap or on the first recovery commit alone
    # because overdue time must not be credited as verified cool dwell.
    promote_times = [tr.time_s for tr in res.transitions if tr.action == "PROMOTE"]
    assert len(promote_times) == 2
    assert promote_times[0] > 200.0
    assert res.concurrency_sequence == (24, 28, 32)


def test_progressive_hysteresis_steps_down_under_thermal_stress_and_avoids_85c_breach() -> None:
    report = compare_60s_vs_120s_cadence()
    rs = report.cadence_60s_thermal_stress_hysteresis
    assert rs.reached_max_stage is True
    assert rs.step_down_count >= 1
    assert rs.breached_85c is False
    assert rs.peak_true_t_die_c < HARD_STOP_CEILING_C
    assert rs.abort_reason == "NONE"
    assert rs.stale_abort_triggered is False
    assert rs.peak_telemetry_age_s == pytest.approx(200.0)
    # Must ramp 24->28->32, then step down on stress, then recover at least one rung after wave
    assert rs.concurrency_sequence[:3] == (24, 28, 32)
    assert min(rs.concurrency_sequence[3:]) < 32

    # Direct A/B control under strong stress: hysteresis stays < 85 C, fixed C=32 breaches 85 C!
    strong_stress = WorkloadLoadProfile(
        per_slot_power_w=5.2,
        ambient_step_c=8.5,
        ambient_step_start_s=420.0,
        ambient_step_end_s=720.0,
        slot_power_surge_w=3.2,
        surge_start_s=420.0,
        surge_end_s=720.0,
        fan_mode="auto_ec",
    )
    cad_cfg = TelemetryCadenceConfig(cadence_s=60.0)
    with_hyst = simulate_cadence_and_hysteresis(
        cad_cfg,
        scenario_id="strong_stress_with_hysteresis",
        policy=ProgressiveHysteresisPolicy(use_hysteresis=True),
        load=strong_stress,
        duration_s=1020.0,
    )
    fixed_32 = simulate_cadence_and_hysteresis(
        cad_cfg,
        scenario_id="strong_stress_fixed_32",
        policy=ProgressiveHysteresisPolicy(use_hysteresis=False),
        load=strong_stress,
        initial_concurrency=32,
        duration_s=1020.0,
    )
    assert with_hyst.breached_85c is False
    assert with_hyst.thermal_abort_triggered is False
    assert with_hyst.peak_true_t_die_c < HARD_STOP_CEILING_C
    assert with_hyst.step_down_count + with_hyst.shed_count >= 1

    assert fixed_32.breached_85c is True
    assert fixed_32.thermal_abort_triggered is True
    assert fixed_32.abort_reason == "THERMAL_85C_ABORT"
    assert fixed_32.final_concurrency == 0


def test_hysteresis_shed_and_recovery_from_shed() -> None:
    # Transient pulse pushes observed T_die into [82 C, 85 C) -> triggers SHED -> RECOVER_FROM_SHED
    shed_load = WorkloadLoadProfile(
        per_slot_power_w=5.0,
        ambient_step_c=8.0,
        ambient_step_start_s=240.0,
        ambient_step_end_s=360.0,
        slot_power_surge_w=5.0,
        surge_start_s=240.0,
        surge_end_s=360.0,
        fan_mode="auto_ec",
    )
    res = simulate_cadence_and_hysteresis(
        TelemetryCadenceConfig(cadence_s=30.0),
        scenario_id="shed_and_recover",
        policy=ProgressiveHysteresisPolicy(
            step_up_max_c=74.0,
            step_down_c=79.0,
            shed_c=82.0,
            shed_concurrency=16,
            promote_dwell_s=60.0,
            step_down_cooldown_s=60.0,
        ),
        load=shed_load,
        duration_s=900.0,
    )
    actions = [tr.action for tr in res.transitions]
    assert "SHED" in actions
    assert "RECOVER_FROM_SHED" in actions
    assert res.concurrency_sequence == (24, 28, 32, 16, 24, 28, 32)
    assert res.shed_count >= 1
    assert res.breached_85c is False
    assert res.final_concurrency == 32


def test_85c_thermal_abort_intact_for_local_trip_telemetry_trip_and_t0_overheat() -> None:
    report = compare_60s_vs_120s_cadence()
    ro = report.cadence_60s_overload_85c_control
    assert ro.breached_85c is True
    assert ro.thermal_abort_triggered is True
    assert ro.thermal_abort_time_s is not None and ro.thermal_abort_time_s < 30.0
    assert ro.thermal_abort_host in DEFAULT_COMPUTE_NODES
    assert ro.abort_reason == "THERMAL_85C_ABORT"
    assert ro.final_concurrency == 0
    assert ro.final_max_t_die_c < 70.0  # Shedding load cools nodes well below 85 C

    # Telemetry-poll thermal abort path (local hardware trip disabled -> commits >= 85 C on poll)
    res_telem = simulate_cadence_and_hysteresis(
        TelemetryCadenceConfig(cadence_s=60.0),
        scenario_id="overload_telemetry_trip",
        load=WorkloadLoadProfile(per_slot_power_w=16.0, fan_mode="locked_1680"),
        duration_s=300.0,
        local_hardware_trip_enabled=False,
    )
    assert res_telem.breached_85c is True
    assert res_telem.thermal_abort_triggered is True
    assert res_telem.thermal_abort_time_s == pytest.approx(64.0)  # Poll 1 commits at 60 + 4 s
    assert res_telem.abort_reason == "THERMAL_85C_ABORT"
    assert res_telem.final_concurrency == 0

    # Immediate fail-closed latch at t = 0 when initial idle state already >= 85 C
    hot_nodes = (ComputeNodeProfile(host="qbm-01", idle_power_w=30.0),)
    res_t0 = simulate_cadence_and_hysteresis(
        TelemetryCadenceConfig(cadence_s=60.0),
        scenario_id="t0_overheat_latch",
        nodes=hot_nodes,
        load=WorkloadLoadProfile(per_slot_power_w=5.0, fan_mode="locked_1680"),
        duration_s=120.0,
    )
    assert res_t0.breached_85c is True
    assert res_t0.thermal_abort_triggered is True
    assert res_t0.thermal_abort_time_s == pytest.approx(0.0)
    assert res_t0.final_concurrency == 0
    assert res_t0.sampled_concurrency[0] == 0


def test_rack_inlet_quarantine_and_slot_distribution_invariants() -> None:
    ambient_c, quarantined = resolve_valid_rack_ambient_c(default_rack_inlet_readings())
    assert quarantined == ("hv-01",)
    assert ambient_c == pytest.approx((23.0 + 25.0 + 26.0) / 3.0)
    assert tuple(r.sensor_id for r in default_rack_inlet_readings()) == DEFAULT_HYPERVISOR_INLETS
    assert tuple(n.host for n in default_compute_node_profiles()) == DEFAULT_COMPUTE_NODES

    # Unquarantined faulty -3.0 C probe MUST fail closed!
    with pytest.raises(ThermalSafetyError, match="out-of-range"):
        resolve_valid_rack_ambient_c(
            (
                RackInletReading(sensor_id="hv-01", temp_c=-3.0, quarantined=False),
                RackInletReading(sensor_id="hv-02", temp_c=24.0, quarantined=False),
            )
        )
    # All-quarantined or duplicate sensor IDs fail closed
    with pytest.raises(ThermalSafetyError, match="quarantined"):
        resolve_valid_rack_ambient_c(
            (RackInletReading(sensor_id="hv-01", temp_c=-3.0, quarantined=True),)
        )
    with pytest.raises(ThermalSafetyError, match="Duplicate"):
        resolve_valid_rack_ambient_c(
            (
                RackInletReading(sensor_id="hv-02", temp_c=24.0),
                RackInletReading(sensor_id="hv-02", temp_c=25.0),
            )
        )

    assert DEFAULT_CONCURRENCY_LADDER == (24, 28, 32)
    assert distribute_slots_across_nodes(24, 8) == (3, 3, 3, 3, 3, 3, 3, 3)
    assert distribute_slots_across_nodes(28, 8) == (4, 4, 4, 4, 3, 3, 3, 3)
    assert distribute_slots_across_nodes(32, 8) == (4, 4, 4, 4, 4, 4, 4, 4)
    assert distribute_slots_across_nodes(0, 8) == (0, 0, 0, 0, 0, 0, 0, 0)


@pytest.mark.parametrize("bad_freshness", [240.01, 241.0, 300.0, math.inf, math.nan, 0.0, -1.0])
def test_freshness_abort_ceiling_cannot_be_weakened_above_240s(bad_freshness: float) -> None:
    assert FRESHNESS_ABORT_CEILING_S == 240.0
    assert require_freshness_abort_ceiling(240.0) == 240.0
    assert require_freshness_abort_ceiling(180.0) == 180.0

    with pytest.raises(ThermalSafetyError):
        require_freshness_abort_ceiling(bad_freshness)
    with pytest.raises(ThermalSafetyError):
        TelemetryCadenceConfig(cadence_s=60.0, freshness_abort_s=bad_freshness)


def test_cadence_and_policy_fail_closed_validation() -> None:
    # Weakening 85 C hard stop fails closed
    for bad_hs in (85.01, 86.0, 90.0, math.inf, math.nan):
        with pytest.raises(ThermalSafetyError):
            ProgressiveHysteresisPolicy(hard_stop_c=bad_hs)

    # Inverted thresholds, non-increasing ladder, bool inputs, duplicate faults all fail closed
    with pytest.raises(ThermalSafetyError):
        ProgressiveHysteresisPolicy(step_up_max_c=80.0, step_down_c=79.0)
    with pytest.raises(ThermalSafetyError):
        ProgressiveHysteresisPolicy(concurrency_ladder=(24, 24, 32))
    with pytest.raises(ThermalSafetyError):
        ProgressiveHysteresisPolicy(concurrency_ladder=(32, 28, 24))
    with pytest.raises(ThermalSafetyError):
        ProgressiveHysteresisPolicy(shed_concurrency=24)
    with pytest.raises(ThermalSafetyError):
        TelemetryCadenceConfig(cadence_s=240.0, freshness_abort_s=240.0)
    with pytest.raises(ThermalSafetyError):
        TelemetryCadenceConfig(cadence_s=True)
    with pytest.raises(ThermalSafetyError):
        TelemetryCadenceConfig(
            cadence_s=60.0,
            faults=(
                SlowPollFault(poll_index=1, duration_s=68.0),
                SlowPollFault(poll_index=1, duration_s=68.0),
            ),
        )
    with pytest.raises(ThermalSafetyError):
        SlowPollFault(poll_index=0, duration_s=68.0)
    with pytest.raises(ThermalSafetyError):
        WorkloadLoadProfile(fan_mode="invalid_mode")
    with pytest.raises(ThermalSafetyError):
        simulate_cadence_and_hysteresis(
            TelemetryCadenceConfig(cadence_s=60.0),
            dt_s=120.0,
        )
    with pytest.raises(ThermalSafetyError):
        simulate_cadence_and_hysteresis(
            TelemetryCadenceConfig(cadence_s=60.0),
            nodes=(ComputeNodeProfile(host="qbm-01"), ComputeNodeProfile(host="qbm-01")),
        )


def test_python_dash_o_preserves_all_fail_closed_guards_and_invariants() -> None:
    """Prove every guard and invariant remains active under ``python3 -O`` (asserts stripped)."""
    probe = """
from qbm_thermal_twin.cadence_hysteresis import (
    ProgressiveHysteresisPolicy,
    TelemetryCadenceConfig,
    WorkloadLoadProfile,
    compare_60s_vs_120s_cadence,
    simulate_cadence_and_hysteresis,
)
from qbm_thermal_twin.safety import (
    ThermalSafetyError,
    require_freshness_abort_ceiling,
    require_hard_stop_ceiling,
)

if __debug__:
    raise SystemExit("positive_control_failed: __debug__ was True under -O")

for fn in (
    lambda: require_freshness_abort_ceiling(240.1),
    lambda: TelemetryCadenceConfig(cadence_s=60.0, freshness_abort_s=300.0),
    lambda: require_hard_stop_ceiling(85.1),
    lambda: ProgressiveHysteresisPolicy(hard_stop_c=86.0),
):
    try:
        fn()
    except ThermalSafetyError:
        pass
    else:
        raise SystemExit("fail_closed_guard_bypassed_under_dash_O")

rep = compare_60s_vs_120s_cadence()
if rep.cadence_60s_back_to_back_68s.abort_reason != "NONE":
    raise SystemExit("unexpected_60s_abort")
if rep.cadence_60s_back_to_back_68s.concurrency_sequence != (24, 28, 32):
    raise SystemExit("unexpected_60s_ladder")
if rep.cadence_120s_back_to_back_68s.abort_reason != "STALE_TELEMETRY_ABORT":
    raise SystemExit("expected_120s_stale_abort")
if rep.cadence_60s_triple_68s_freshness_control.abort_reason != "STALE_TELEMETRY_ABORT":
    raise SystemExit("expected_60s_3x68s_stale_abort")
if rep.cadence_60s_overload_85c_control.abort_reason != "THERMAL_85C_ABORT":
    raise SystemExit("expected_85c_thermal_abort")

# Chronological stale-deadline enforcement under coarse dt_s with post-deadline surge
for dt in (0.25, 1.0, 29.0, 30.0):
    res_stale = simulate_cadence_and_hysteresis(
        TelemetryCadenceConfig(60.0, collector_outage_start_s=0.0),
        dt_s=dt,
        duration_s=261.0,
        load=WorkloadLoadProfile(slot_power_surge_w=20.0, surge_start_s=241.0),
    )
    if res_stale.abort_reason != "STALE_TELEMETRY_ABORT":
        raise SystemExit(f"stale_abort_mismatch_dt_{dt}:{res_stale.abort_reason}")
    if res_stale.stale_abort_time_s != 240.0 or res_stale.thermal_abort_triggered:
        raise SystemExit(f"stale_timing_or_thermal_trip_dt_{dt}")
    if abs(res_stale.peak_true_t_die_c - 69.685275) > 0.005:
        raise SystemExit(f"stale_peak_temp_mismatch_dt_{dt}:{res_stale.peak_true_t_die_c}")
    if [(tr.time_s, tr.action) for tr in res_stale.transitions] != [
        (240.0, "STALE_TELEMETRY_ABORT")
    ]:
        raise SystemExit(f"stale_transitions_mismatch_dt_{dt}")

rep_30 = compare_60s_vs_120s_cadence(dt_s=30.0)
if rep_30.cadence_60s_back_to_back_68s.concurrency_sequence != (24, 28, 32):
    raise SystemExit("coarse_dt_30_failed_ladder_progression")
print("DASH_O_OK")
"""
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run(
        [sys.executable, "-O", "-c", probe],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0, (
        f"python3 -O probe failed: stdout={proc.stdout} stderr={proc.stderr}"
    )
    assert proc.stdout.strip() == "DASH_O_OK"


def test_cli_cadence_sim_emits_strict_json_with_provenance_and_zero_opsec_leaks(
    tmp_path: pathlib.Path,
) -> None:
    out_file = tmp_path / "cadence_sim.json"
    rc = cli_main(["cadence-sim", "--output", str(out_file)])
    assert rc == 0
    raw = out_file.read_text(encoding="utf-8")
    doc = json.loads(raw)

    # Strict JSON round-trip and non-clearance metadata
    assert dumps_strict_json(doc).startswith("{")
    assert doc["simulation_provenance"] == SIMULATION_LABEL
    assert doc["live_clearance_granted"] is False
    assert doc["electrical_clearance_status"] == ELECTRICAL_CLEARANCE_STATUS
    assert doc["live_mutations"] == 0
    assert doc["immutable_invariants"] == {
        "freshness_abort_ceiling_s": 240.0,
        "hard_stop_ceiling_c": 85.0,
    }
    assert doc["runs"]["cadence_60s_back_to_back_68s"]["abort_reason"] == "NONE"
    assert doc["runs"]["cadence_120s_back_to_back_68s"]["abort_reason"] == "STALE_TELEMETRY_ABORT"
    assert (
        doc["runs"]["cadence_60s_triple_68s_freshness_control"]["abort_reason"]
        == "STALE_TELEMETRY_ABORT"
    )
    assert doc["runs"]["cadence_60s_overload_85c_control"]["abort_reason"] == "THERMAL_85C_ABORT"

    # Full trajectory serialization check
    full_doc = simulate_cadence_and_hysteresis(
        TelemetryCadenceConfig(cadence_s=60.0),
        base_params=CALIBRATED_REFERENCE_TWO_NODE_PARAMS,
        duration_s=180.0,
    ).to_full_dict()
    full_raw = dumps_strict_json(full_doc)
    assert full_doc["trajectory"]["simulation_provenance"] == SIMULATION_LABEL

    # Pattern scan for private addresses, local paths, email addresses, and internal hostnames
    # (paired with synthetic positive controls to verify each detector matches).
    scanners: tuple[tuple[str, re.Pattern[str]], ...] = (
        (
            "rfc1918_ip",
            re.compile(
                r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
                r"|192\.168\.\d{1,3}\.\d{1,3}"
                r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
            ),
        ),
        ("home_path", re.compile(r"/" + r"home/|/" + r"Users/")),
        ("email", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
        ("bare_metal_host", re.compile(r"(?<![A-Za-z0-9])bm-[a-z0-9]+", re.IGNORECASE)),
        ("hypervisor_host", re.compile(r"esxi[-_]?\d+", re.IGNORECASE)),
        ("numbered_node_host", re.compile(r"node[-_]?\d+", re.IGNORECASE)),
    )
    positive_samples = {
        "rfc1918_ip": "10." + "0.0.41",
        "home_path": "/" + "home/operator/secret",
        "email": "operator" + "@example.org",
        "bare_metal_host": "bm-" + "example99",
        "hypervisor_host": "esx" + "i99",
        "numbered_node_host": "node" + "99",
    }
    scanner_map = dict(scanners)
    for label, sample in positive_samples.items():
        assert scanner_map[label].search(sample) is not None

    targets = {
        "cadence_sim.json": raw,
        "full_dict.json": full_raw,
        "cadence_hysteresis.py": (
            REPO_ROOT / "src" / "qbm_thermal_twin" / "cadence_hysteresis.py"
        ).read_text(encoding="utf-8"),
        "test_cadence_and_progressive_hysteresis.py": pathlib.Path(__file__).read_text(
            encoding="utf-8"
        ),
    }
    for name, text in targets.items():
        for label, rx in scanners:
            m = rx.search(text)
            assert m is None, f"OPSEC leak {label} in {name}: {m.group(0)!r}"

    # Verify LICENSE is preserved byte-for-byte
    license_sha = hashlib.sha256((REPO_ROOT / "LICENSE").read_bytes()).hexdigest()
    assert license_sha == EXPECTED_LICENSE_SHA256


@pytest.mark.parametrize("dt_s", [8.0, 10.0, 20.0, 30.0])
def test_large_dt_substepping_preserves_85c_abort_and_stability(dt_s: float) -> None:
    """Regression: coarse caller dt_s must never destabilize RK4 or miss the 85 C abort."""
    overload_load = WorkloadLoadProfile(per_slot_power_w=16.0, fan_mode="locked_1680")
    ref = simulate_cadence_and_hysteresis(
        TelemetryCadenceConfig(cadence_s=60.0),
        scenario_id="overload_ref_1s",
        load=overload_load,
        duration_s=300.0,
        dt_s=1.0,
    )
    coarse = simulate_cadence_and_hysteresis(
        TelemetryCadenceConfig(cadence_s=60.0),
        scenario_id=f"overload_dt_{dt_s}",
        load=overload_load,
        duration_s=300.0,
        dt_s=dt_s,
    )
    assert coarse.breached_85c is True
    assert coarse.thermal_abort_triggered is True
    assert coarse.abort_reason == "THERMAL_85C_ABORT"
    assert coarse.final_concurrency == 0
    assert coarse.thermal_abort_time_s == pytest.approx(ref.thermal_abort_time_s, abs=0.25)
    assert coarse.peak_true_t_die_c == pytest.approx(ref.peak_true_t_die_c, abs=0.5)
    assert coarse.final_max_t_die_c == pytest.approx(ref.final_max_t_die_c, abs=0.5)

    # Non-overload fixed-concurrency run at coarse dt_s must stay finite, plausible, and match
    # dt_s=1.0 closely (isolating RK4 ODE accuracy from discrete-event poll quantization).
    nom_policy = ProgressiveHysteresisPolicy(use_hysteresis=False)
    nom_ref = simulate_cadence_and_hysteresis(
        TelemetryCadenceConfig(cadence_s=60.0),
        scenario_id="nominal_ref_1s",
        policy=nom_policy,
        duration_s=300.0,
        dt_s=1.0,
    )
    nom_coarse = simulate_cadence_and_hysteresis(
        TelemetryCadenceConfig(cadence_s=60.0),
        scenario_id=f"nominal_dt_{dt_s}",
        policy=nom_policy,
        duration_s=300.0,
        dt_s=dt_s,
    )
    assert nom_coarse.abort_reason == "NONE"
    assert nom_coarse.breached_85c is False
    assert -50.0 <= nom_coarse.final_max_t_die_c <= 300.0
    assert nom_coarse.peak_true_t_die_c == pytest.approx(nom_ref.peak_true_t_die_c, abs=0.1)
    assert nom_coarse.final_max_t_die_c == pytest.approx(nom_ref.final_max_t_die_c, abs=0.1)


def test_direct_rk4_step_node_substeps_large_dt_accurately() -> None:
    curve = AutoEcFanCurve()
    td_fine, tc_fine, rpm_fine = 60.0, 40.0, 1680.0
    for _ in range(120):
        td_fine, tc_fine, rpm_fine = _rk4_step_node(
            CALIBRATED_REFERENCE_TWO_NODE_PARAMS,
            td_fine,
            tc_fine,
            rpm_fine,
            40.0,
            40.0,
            40.0,
            25.0,
            25.0,
            25.0,
            0.25,
            "auto_ec",
            curve,
            1.0,
        )
    td_big, tc_big, rpm_big = _rk4_step_node(
        CALIBRATED_REFERENCE_TWO_NODE_PARAMS,
        60.0,
        40.0,
        1680.0,
        40.0,
        40.0,
        40.0,
        25.0,
        25.0,
        25.0,
        30.0,
        "auto_ec",
        curve,
        1.0,
    )
    assert td_big == pytest.approx(td_fine, abs=0.1)
    assert tc_big == pytest.approx(tc_fine, abs=0.1)
    assert rpm_big == pytest.approx(rpm_fine, abs=5.0)


@pytest.mark.parametrize("bad_temp", [-50.01, -1e18, 300.01, 1e6, math.nan, math.inf, -math.inf])
def test_implausible_or_nonfinite_temperatures_fail_closed(bad_temp: float) -> None:
    curve = AutoEcFanCurve()
    with pytest.raises(ThermalSafetyError):
        _rk4_step_node(
            CALIBRATED_REFERENCE_TWO_NODE_PARAMS,
            bad_temp,
            30.0,
            1680.0,
            10.0,
            10.0,
            10.0,
            25.0,
            25.0,
            25.0,
            1.0,
            "locked_1680",
            curve,
            1.0,
        )


def test_simulation_fails_closed_on_extreme_temperatures() -> None:
    # Extreme power forcing pushing T_die > 300 C mid-integration must fail closed
    with pytest.raises(ThermalSafetyError, match="physically plausible"):
        simulate_cadence_and_hysteresis(
            TelemetryCadenceConfig(cadence_s=60.0),
            scenario_id="extreme_power_overtemp",
            load=WorkloadLoadProfile(per_slot_power_w=200.0, fan_mode="locked_1680"),
            duration_s=30.0,
            dt_s=1.0,
            local_hardware_trip_enabled=False,
        )
    # Extreme cold initial steady state (< -50 C) must fail closed at t = 0
    with pytest.raises(ThermalSafetyError, match="physically plausible"):
        simulate_cadence_and_hysteresis(
            TelemetryCadenceConfig(cadence_s=60.0),
            scenario_id="extreme_cold_t0",
            nodes=(ComputeNodeProfile(host="qbm-01", ambient_offset_c=-120.0),),
            duration_s=10.0,
            dt_s=1.0,
        )


def test_cli_cadence_sim_dt_s_10_aborts_overload_and_fails_closed_if_unaborted(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Subprocess check: cadence-sim --dt-s 10 must properly abort the overload control
    out_file = tmp_path / "cadence_dt10.json"
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run(
        [
            sys.executable,
            "-O",
            "-m",
            "qbm_thermal_twin",
            "cadence-sim",
            "--dt-s",
            "10",
            "--output",
            str(out_file),
        ],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}"
    doc = json.loads(out_file.read_text(encoding="utf-8"))
    ovl = doc["runs"]["cadence_60s_overload_85c_control"]
    assert ovl["breached_85c"] is True
    assert ovl["thermal_abort_triggered"] is True
    assert ovl["abort_reason"] == "THERMAL_85C_ABORT"
    assert ovl["final_concurrency"] == 0
    assert 85.0 <= ovl["peak_true_t_die_c"] <= 90.0
    assert doc["runs"]["cadence_60s_back_to_back_68s"]["abort_reason"] == "NONE"
    assert doc["runs"]["cadence_120s_back_to_back_68s"]["abort_reason"] == "STALE_TELEMETRY_ABORT"

    # Negative control: if the overload control ever fails open, CLI must raise fail-closed
    real_report = compare_60s_vs_120s_cadence(duration_s=60.0, dt_s=10.0)
    fake_unaborted = replace(
        real_report.cadence_60s_overload_85c_control,
        breached_85c=False,
        thermal_abort_triggered=False,
        abort_reason="NONE",
    )
    fake_report = replace(real_report, cadence_60s_overload_85c_control=fake_unaborted)
    monkeypatch.setattr(
        "qbm_thermal_twin.cli.compare_60s_vs_120s_cadence",
        lambda **_kwargs: fake_report,
    )
    with pytest.raises(ThermalSafetyError, match="failed to abort"):
        cli_main(["cadence-sim", "--dt-s", "10"])


def test_coarse_dt_stops_powered_integration_at_exact_freshness_deadline_before_surge() -> None:
    """Regression: coarse dt_s must enforce stale shutdown chronologically at t=240 s,
    never continuing powered integration into a post-deadline power surge or backdating aborts."""
    surge_load = WorkloadLoadProfile(slot_power_surge_w=20.0, surge_start_s=241.0)
    ref = simulate_cadence_and_hysteresis(
        TelemetryCadenceConfig(60.0, collector_outage_start_s=0.0),
        scenario_id="outage_surge_ref_0_25",
        load=surge_load,
        duration_s=261.0,
        dt_s=0.25,
    )
    assert ref.abort_reason == "STALE_TELEMETRY_ABORT"
    assert ref.stale_abort_triggered is True
    assert ref.stale_abort_time_s == pytest.approx(240.0)
    assert ref.thermal_abort_triggered is False
    assert ref.breached_85c is False
    assert ref.final_concurrency == 0
    assert ref.peak_true_t_die_c == pytest.approx(69.685, abs=0.005)
    assert len(ref.transitions) == 1
    assert ref.transitions[0].time_s == pytest.approx(240.0)
    assert ref.transitions[0].action == "STALE_TELEMETRY_ABORT"

    for dt_s in (0.25, 1.0, 15.0, 29.0, 30.0):
        res = simulate_cadence_and_hysteresis(
            TelemetryCadenceConfig(60.0, collector_outage_start_s=0.0),
            scenario_id=f"outage_surge_dt_{dt_s}",
            load=surge_load,
            duration_s=261.0,
            dt_s=dt_s,
        )
        assert res.abort_reason == "STALE_TELEMETRY_ABORT"
        assert res.stale_abort_triggered is True
        assert res.stale_abort_time_s == pytest.approx(240.0)
        assert res.thermal_abort_triggered is False
        assert res.breached_85c is False
        assert res.final_concurrency == 0
        assert res.peak_true_t_die_c == pytest.approx(ref.peak_true_t_die_c, abs=1e-4)
        assert res.final_max_t_die_c == pytest.approx(ref.final_max_t_die_c, abs=1e-4)
        assert len(res.transitions) == 1
        assert res.transitions[0].time_s == pytest.approx(240.0)
        assert res.transitions[0].action == "STALE_TELEMETRY_ABORT"

    # Boundary stress: extreme surge starting AT the exact freshness deadline (t=240.0 s)
    # must not bleed into the pre-deadline RK4 step before concurrency drops to 0.
    boundary_surge = WorkloadLoadProfile(slot_power_surge_w=500.0, surge_start_s=240.0)
    for dt_s in (1.0, 29.0, 30.0):
        res_boundary = simulate_cadence_and_hysteresis(
            TelemetryCadenceConfig(60.0, collector_outage_start_s=0.0),
            scenario_id=f"outage_boundary_surge_dt_{dt_s}",
            load=boundary_surge,
            duration_s=261.0,
            dt_s=dt_s,
        )
        assert res_boundary.abort_reason == "STALE_TELEMETRY_ABORT"
        assert res_boundary.thermal_abort_triggered is False
        assert res_boundary.breached_85c is False
        assert res_boundary.peak_true_t_die_c == pytest.approx(ref.peak_true_t_die_c, abs=1e-4)
        assert res_boundary.final_max_t_die_c == pytest.approx(ref.final_max_t_die_c, abs=1e-4)


def test_coarse_dt_outage_without_surge_cools_after_freshness_deadline() -> None:
    """Regression: under collector outage with no surge, coarse dt_s must shed load at t=240 s
    and cool down identically to fine dt_s rather than matching the continuously powered control."""
    powered_ctrl = simulate_cadence_and_hysteresis(
        TelemetryCadenceConfig(60.0),
        scenario_id="powered_ctrl_dt_29",
        policy=ProgressiveHysteresisPolicy(use_hysteresis=False),
        duration_s=261.0,
        dt_s=29.0,
    )
    assert powered_ctrl.abort_reason == "NONE"

    ref = simulate_cadence_and_hysteresis(
        TelemetryCadenceConfig(60.0, collector_outage_start_s=0.0),
        scenario_id="outage_no_surge_ref",
        duration_s=261.0,
        dt_s=0.25,
    )
    for dt_s in (1.0, 29.0, 30.0):
        outage = simulate_cadence_and_hysteresis(
            TelemetryCadenceConfig(60.0, collector_outage_start_s=0.0),
            scenario_id=f"outage_no_surge_dt_{dt_s}",
            duration_s=261.0,
            dt_s=dt_s,
        )
        assert outage.abort_reason == "STALE_TELEMETRY_ABORT"
        assert outage.stale_abort_time_s == pytest.approx(240.0)
        assert outage.final_concurrency == 0
        assert outage.peak_true_t_die_c == pytest.approx(ref.peak_true_t_die_c, abs=1e-4)
        assert outage.final_max_t_die_c == pytest.approx(ref.final_max_t_die_c, abs=1e-4)
        # Must cool substantially below the continuously powered control after t=240 s
        assert outage.final_max_t_die_c < powered_ctrl.final_max_t_die_c - 5.0

    # Mid-run collector outage (after healthy poll 1 at t=60 s -> deadline at 300.0 s)
    mid_surge = WorkloadLoadProfile(slot_power_surge_w=20.0, surge_start_s=301.0)
    mid_ref = simulate_cadence_and_hysteresis(
        TelemetryCadenceConfig(60.0, collector_outage_start_s=120.0),
        scenario_id="mid_outage_ref",
        load=mid_surge,
        duration_s=330.0,
        dt_s=1.0,
    )
    mid_coarse = simulate_cadence_and_hysteresis(
        TelemetryCadenceConfig(60.0, collector_outage_start_s=120.0),
        scenario_id="mid_outage_dt_29",
        load=mid_surge,
        duration_s=330.0,
        dt_s=29.0,
    )
    assert mid_coarse.abort_reason == "STALE_TELEMETRY_ABORT"
    assert mid_coarse.stale_abort_time_s == pytest.approx(300.0)
    assert mid_coarse.thermal_abort_triggered is False
    assert mid_coarse.peak_true_t_die_c == pytest.approx(mid_ref.peak_true_t_die_c, abs=1e-4)
    assert mid_coarse.final_max_t_die_c == pytest.approx(mid_ref.final_max_t_die_c, abs=1e-4)


def test_canonical_comparison_coarse_dt_30_and_29_match_fine_dt_progression() -> None:
    """Regression: canonical 60 s vs 120 s comparison at coarse dt_s (29 s, 30 s) must match
    dt_s=1 s identically, including full 24 -> 28 -> 32 progression and exact transition times."""
    ref = compare_60s_vs_120s_cadence(dt_s=1.0)
    coarse_30 = compare_60s_vs_120s_cadence(dt_s=30.0)

    for attr in (
        "cadence_60s_back_to_back_68s",
        "cadence_120s_back_to_back_68s",
        "cadence_60s_triple_68s_freshness_control",
        "cadence_60s_thermal_stress_hysteresis",
        "cadence_60s_overload_85c_control",
    ):
        r_ref = getattr(ref, attr)
        r_30 = getattr(coarse_30, attr)
        assert r_30.abort_reason == r_ref.abort_reason
        assert r_30.concurrency_sequence == r_ref.concurrency_sequence
        assert r_30.final_concurrency == r_ref.final_concurrency
        assert r_30.reached_max_stage == r_ref.reached_max_stage
        assert r_30.breached_85c == r_ref.breached_85c
        assert r_30.peak_telemetry_age_s == pytest.approx(r_ref.peak_telemetry_age_s, abs=1e-6)
        assert r_30.peak_true_t_die_c == pytest.approx(r_ref.peak_true_t_die_c, abs=1e-3)
        assert r_30.final_max_t_die_c == pytest.approx(r_ref.final_max_t_die_c, abs=1e-3)
        assert [(round(t.time_s, 3), t.action, t.to_concurrency) for t in r_30.transitions] == [
            (round(t.time_s, 3), t.action, t.to_concurrency) for t in r_ref.transitions
        ]
        # Every recorded transition timestamp must be monotonically non-decreasing
        times = [t.time_s for t in r_30.transitions]
        assert times == sorted(times)

    assert coarse_30.cadence_60s_back_to_back_68s.concurrency_sequence == (24, 28, 32)
    assert coarse_30.cadence_60s_back_to_back_68s.final_concurrency == 32

    # Non-divisor coarse dt_s=29 s must also preserve exact 60 s progression and 120 s peak age
    faults_2x = make_back_to_back_slow_poll_faults(start_poll_index=1, count=2, duration_s=68.0)
    r60_29 = simulate_cadence_and_hysteresis(
        TelemetryCadenceConfig(cadence_s=60.0, faults=faults_2x),
        scenario_id="cadence_60s_2x_dt29",
        duration_s=900.0,
        dt_s=29.0,
    )
    r120_29 = simulate_cadence_and_hysteresis(
        TelemetryCadenceConfig(cadence_s=120.0, faults=faults_2x),
        scenario_id="cadence_120s_2x_dt29",
        duration_s=900.0,
        dt_s=29.0,
    )
    assert r60_29.concurrency_sequence == (24, 28, 32)
    assert r60_29.final_concurrency == 32
    assert r60_29.peak_telemetry_age_s == pytest.approx(200.0)
    assert r60_29.peak_true_t_die_c == pytest.approx(
        ref.cadence_60s_back_to_back_68s.peak_true_t_die_c, abs=1e-3
    )
    assert r120_29.abort_reason == "STALE_TELEMETRY_ABORT"
    assert r120_29.stale_abort_time_s == pytest.approx(240.0)
    assert r120_29.peak_telemetry_age_s == pytest.approx(364.0)
    assert r120_29.peak_true_t_die_c == pytest.approx(
        ref.cadence_120s_back_to_back_68s.peak_true_t_die_c, abs=1e-3
    )
