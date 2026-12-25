"""Fail-closed, hysteresis, rollback and determinism tests for the predictive admission guard."""

from __future__ import annotations

import ast
import itertools
import json
import math
import pathlib
import random
import re
from dataclasses import replace
from typing import Any

import pytest

from qbm_thermal_twin import admission_guard as guard
from qbm_thermal_twin.cli import main as cli_main
from qbm_thermal_twin.model import analytical_two_node_step
from qbm_thermal_twin.safety import SIMULATION_LABEL, ThermalSafetyError, dumps_strict_json

PROFILE = guard.HostThermalProfile("host-a")
CONFIG = guard.AdmissionGuardConfig()


def _sample(host: str = "host-a", **changes: Any) -> guard.HostTelemetry:
    base = guard.HostTelemetry(host, 0.0, 45.0, 43.0, 24.0, 5600.0)
    return replace(base, **changes)


def _decide(
    now_s: float,
    sample: guard.HostTelemetry | None,
    state: guard.HostRecoveryState | None = None,
    config: guard.AdmissionGuardConfig = CONFIG,
    profile: guard.HostThermalProfile = PROFILE,
) -> guard.HostAdmissionDecision:
    plan = guard.plan_progressive_recovery(
        [profile],
        [] if sample is None else [sample],
        now_s=now_s,
        states=() if state is None else (state,),
        config=config,
    )
    return plan.decisions[0]


def _running(slots: int = 2) -> guard.HostRecoveryState:
    name = {1: guard.CANARY_1, 2: guard.STEP_2}.get(slots, guard.STEADY)
    return guard.HostRecoveryState("host-a", name, slots, last_sample_s=0.0, last_now_s=0.0)


def _assert_shed(decision: guard.HostAdmissionDecision, reason: str) -> None:
    assert decision.admission == guard.ADMIT_ZERO
    assert decision.reason == reason
    assert decision.admitted_slots == 0
    assert decision.next_state.state == guard.COOLDOWN_SHED
    assert decision.next_state.soak_started_s is None


@pytest.mark.parametrize(
    "changes",
    [
        {"age_s": 90.001},
        {"age_s": -0.001},
        *(
            {name: bad}
            for name in ("age_s", "t_die_c", "t_chassis_c", "t_amb_c", "rpm")
            for bad in (None, math.nan, math.inf, -math.inf, True, 10**400)
        ),
        {"rpm": 0.0},
        {"rpm": -5600.0},
        {"rpm": 1_000_000.0},
        {"t_die_c": 1000.0},
        {"t_chassis_c": -273.0},
    ],
)
def test_untrustworthy_telemetry_rolls_back_to_zero(changes: dict[str, Any]) -> None:
    decision = _decide(30.0, _sample(**changes), _running(3))
    _assert_shed(decision, guard.HOLD_STALE_TELEMETRY)
    assert decision.previous_slots == 3
    assert decision.predicted_peak_die_c is None and decision.headroom_c is None


def test_missing_telemetry_and_backwards_clocks_fail_closed() -> None:
    _assert_shed(_decide(30.0, None, _running()), guard.HOLD_STALE_TELEMETRY)
    later = replace(_running(), last_sample_s=100.0, last_now_s=100.0)
    # Planning clock moves backwards.
    _assert_shed(_decide(99.0, _sample(), later), guard.HOLD_STALE_TELEMETRY)
    # Sample is older than one already accepted (out of order).
    _assert_shed(_decide(130.0, _sample(age_s=60.0), later), guard.HOLD_STALE_TELEMETRY)
    assert _decide(130.0, _sample(age_s=30.0), later).admitted_slots == 2


@pytest.mark.parametrize("ceiling", [85.001, 90.0, 200.0, math.inf, math.nan, True])
def test_hard_ceiling_cannot_be_raised(ceiling: float) -> None:
    with pytest.raises(ThermalSafetyError):
        guard.AdmissionGuardConfig(hard_ceiling_c=ceiling)
    with pytest.raises(ThermalSafetyError):
        replace(CONFIG, hard_ceiling_c=ceiling)


@pytest.mark.parametrize(
    "changes",
    [
        {"safety_margin_c": 0.0},
        {"safety_margin_c": -1.0},
        {"safety_margin_c": 85.0},
        {"horizon_s": 0.0},
        {"horizon_s": math.inf},
        {"max_telemetry_age_s": 240.001},
        {"soak_s": 0.0},
        {"rearm_die_c": 80.0},
        {"rearm_chassis_c": 80.0},
    ],
)
def test_unsafe_config_is_rejected(changes: dict[str, float]) -> None:
    with pytest.raises(ThermalSafetyError):
        replace(CONFIG, **changes)


@pytest.mark.parametrize(
    ("state", "slots"),
    [
        (guard.RECONTAINED, 1),
        (guard.COOLDOWN_SHED, 2),
        (guard.CANARY_1, 0),
        (guard.STEADY, 2),
        ("UNKNOWN", 3),
    ],
)
def test_inconsistent_state_is_rejected(state: str, slots: int) -> None:
    with pytest.raises(ThermalSafetyError):
        guard.HostRecoveryState("host-a", state, slots)


def test_fleet_configuration_errors_raise() -> None:
    plan = guard.plan_progressive_recovery
    with pytest.raises(ThermalSafetyError):
        plan([], [], now_s=0.0)
    with pytest.raises(ThermalSafetyError):
        plan([PROFILE, PROFILE], [], now_s=0.0)
    with pytest.raises(ThermalSafetyError):
        plan([PROFILE], [_sample("host-z")], now_s=0.0)
    with pytest.raises(ThermalSafetyError):
        plan([PROFILE], [_sample(), _sample()], now_s=0.0)
    with pytest.raises(ThermalSafetyError):
        plan([PROFILE], [], now_s=math.nan)
    with pytest.raises(ThermalSafetyError):
        plan([PROFILE], [], now_s=0.0, states=(guard.HostRecoveryState("host-z"),))
    with pytest.raises(ThermalSafetyError):
        plan([replace(PROFILE, max_slots=1)], [], now_s=0.0, states=(_running(2),))


def test_predicted_peak_catches_interior_maximum() -> None:
    horizon = 3000.0
    peak = guard.predict_peak_die_c(
        PROFILE,
        t_die_c=45.0,
        t_chassis_c=78.0,
        t_amb_c=24.0,
        rpm=5600.0,
        slots=0,
        horizon_s=horizon,
    )
    dense = [
        analytical_two_node_step(
            PROFILE.params, i * 0.05, 45.0, 78.0, PROFILE.power_w(0), 5600.0, 24.0
        )[0]
        for i in range(int(horizon / 0.05) + 1)
    ]
    assert max(dense) > max(dense[0], dense[-1]) + 1.0  # the maximum really is interior
    assert max(dense) - 1e-9 <= peak <= max(dense) + 0.01


def test_chassis_heat_soak_denies_a_cool_die() -> None:
    cool = _sample(rpm=1200.0)
    hot_chassis = replace(cool, t_chassis_c=79.0)
    assert _decide(30.0, cool, _running(2)).admitted_slots == 2
    decision = _decide(30.0, hot_chassis, _running(2))
    _assert_shed(decision, guard.DENY_PREDICTED_CEILING)
    assert decision.candidate_peak_die_c is not None
    assert decision.candidate_peak_die_c > CONFIG.admission_limit_c

    # Below the predicted limit, a warm chassis still blocks re-arm however long it waits.
    state: guard.HostRecoveryState | None = None
    for i in range(20):
        step = _decide(i * 60.0, _sample(t_chassis_c=72.0), state)
        assert (step.admitted_slots, step.reason) == (0, guard.HOLD_COOLDOWN)
        state = step.next_state


@pytest.mark.parametrize("field", ["t_die_c", "t_chassis_c"])
def test_observed_ceiling_approach_sheds_immediately(field: str) -> None:
    at_limit: dict[str, Any] = {field: CONFIG.admission_limit_c}
    decision = _decide(30.0, _sample(**at_limit), _running(4))
    _assert_shed(decision, guard.DENY_OBSERVED_CEILING)


def test_concurrency_steps_by_one_only_after_full_soak() -> None:
    state: guard.HostRecoveryState | None = None
    seen: list[tuple[float, int, str]] = []
    for i in range(19):
        now = i * 30.0
        decision = _decide(now, _sample(), state)
        assert decision.admitted_slots - decision.previous_slots in (0, 1)
        state = decision.next_state
        seen.append((now, decision.admitted_slots, state.state))
    step_times = [b[0] for a, b in itertools.pairwise(seen) if b[1] > a[1]]
    # First step needs 120 s of soak; later ones restart from the first post-step sample.
    assert step_times == [120.0, 270.0, 420.0]
    assert [s for _, s, _ in seen][-1] == 3
    assert {(s, name) for _, s, name in seen} == {
        (0, guard.RECONTAINED),
        (1, guard.CANARY_1),
        (2, guard.STEP_2),
        (3, guard.STEADY),
    }


def test_frozen_sample_and_blind_gap_earn_no_soak() -> None:
    state = _decide(60.0, _sample()).next_state
    # The same sample re-presented as it ages.
    for now in (90.0, 120.0, 150.0):
        frozen = _decide(now, _sample(age_s=now - 60.0), state)
        assert (frozen.admitted_slots, frozen.reason) == (0, guard.HOLD_SOAK)
        state = frozen.next_state
    # A long gap between samples restarts the soak.
    gapped = _decide(1000.0, _sample(), state)
    assert (gapped.admitted_slots, gapped.reason) == (0, guard.HOLD_SOAK)
    assert gapped.next_state.soak_started_s == 1000.0


def test_samples_taken_before_a_cap_change_do_not_count_towards_soak() -> None:
    shed = _decide(100.0, None).next_state
    old = _decide(130.0, _sample(age_s=60.0), shed)
    assert old.next_state.soak_started_s is None
    fresh = _decide(160.0, _sample(), old.next_state)
    assert fresh.next_state.soak_started_s == 160.0


def test_step_up_refused_on_prediction_keeps_current_slots() -> None:
    peaks = [
        guard.predict_peak_die_c(
            PROFILE,
            t_die_c=40.0,
            t_chassis_c=38.0,
            t_amb_c=24.0,
            rpm=5600.0,
            slots=slots,
            horizon_s=CONFIG.horizon_s,
        )
        for slots in (1, 2)
    ]
    config = replace(
        CONFIG,
        safety_margin_c=85.0 - sum(peaks) / 2.0,
        rearm_die_c=41.0,
        rearm_chassis_c=41.0,
    )
    state: guard.HostRecoveryState | None = _running(1)
    for i in range(1, 8):
        decision = _decide(i * 30.0, _sample(t_die_c=40.0, t_chassis_c=38.0), state, config)
        state = decision.next_state
        assert decision.admitted_slots == 1
    assert decision.reason == guard.DENY_PREDICTED_CEILING
    assert decision.candidate_slots == 2
    assert decision.candidate_peak_die_c == pytest.approx(peaks[1])
    assert decision.headroom_c is not None and decision.headroom_c > 0.0


@pytest.mark.parametrize("breach", [{"t_die_c": 82.0}, {"age_s": 500.0}])
def test_rollback_requires_a_fresh_soak_to_recover(breach: dict[str, Any]) -> None:
    state = _decide(30.0, _sample(**breach), _running(3)).next_state
    assert (state.state, state.slots) == (guard.COOLDOWN_SHED, 0)
    recovered: list[int] = []
    for now in (60.0, 120.0, 180.0):
        decision = _decide(now, _sample(), state)
        state = decision.next_state
        recovered.append(decision.admitted_slots)
    assert recovered == [0, 0, 1]
    assert state.state == guard.CANARY_1


def test_heterogeneous_fleet_is_deterministic_bounded_and_tagged() -> None:
    hot = replace(PROFILE.params, r_da_inf=4.0, r_ca_inf=20.0)
    profiles = [
        guard.HostThermalProfile("host-b", params=hot, per_slot_power_w=30.0),
        PROFILE,
        guard.HostThermalProfile("host-c"),
    ]
    telemetry = [_sample("host-b"), _sample()]
    states = [
        guard.HostRecoveryState("host-b", guard.STEP_2, 2),
        _running(2),
    ]
    plan = guard.plan_progressive_recovery(profiles, telemetry, now_s=30.0, states=states)
    again = guard.plan_progressive_recovery(
        profiles[::-1], telemetry[::-1], now_s=30.0, states=states[::-1]
    )
    assert plan == again
    text = dumps_strict_json(plan.to_dict())
    assert text == dumps_strict_json(again.to_dict())

    assert plan.concurrency_caps() == {"host-a": 2, "host-b": 0, "host-c": 0}
    assert [d.reason for d in plan.decisions] == [
        guard.HOLD_SOAK,
        guard.DENY_PREDICTED_CEILING,
        guard.HOLD_STALE_TELEMETRY,
    ]
    doc = json.loads(text)
    assert doc["simulation_only"] is True
    assert doc["live_actuator_writes"] == 0
    assert doc["live_clearance_granted"] is False
    assert doc["simulation_provenance"] == SIMULATION_LABEL
    assert all(h["rollback_triggers"] and h["max_slots"] == 4 for h in doc["hosts"])


def test_cli_admission_sim_is_repeatable_and_opsec_clean(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli_main(["admission-sim"]) == 0
    first = capsys.readouterr().out
    out = tmp_path / "sim.json"
    assert cli_main(["admission-sim", "--output", str(out)]) == 0
    assert out.read_text(encoding="utf-8") == first

    doc = json.loads(first)
    assert doc["live_actuator_writes"] == 0 and doc["simulation_only"] is True
    history = doc["history"]
    for before, after in itertools.pairwise(history):
        for host, slots in after["slots"].items():
            assert slots == 0 or slots - before["slots"][host] in (0, 1)
    assert history[-1]["slots"]["host-a"] == 4
    assert history[-1]["slots"]["host-d"] == 0
    path_markers = ("/" + "home/", "/tmp/", "@")
    assert not any(marker in first for marker in path_markers)
    assert re.search(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", first) is None


def test_module_has_no_bare_asserts_in_the_package() -> None:
    package = pathlib.Path(guard.__file__).parent
    offenders = [
        f"{path.name}:{node.lineno}"
        for path in sorted(package.rglob("*.py"))
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Assert)
    ]
    assert offenders == []


def test_float_drifted_aging_sample_stays_monotonic_and_sheds_overheated_peer() -> None:
    assert 30.2 - 30.1 < 0.2 - 0.1  # IEEE-754 negative drift on the exact aging sample

    host_a = guard.HostThermalProfile("host-a")
    host_b = guard.HostThermalProfile("host-b")
    profiles = [host_a, host_b]

    first = guard.plan_progressive_recovery(
        profiles,
        [_sample("host-a", age_s=0.1), _sample("host-b", age_s=0.0)],
        now_s=0.2,
        states=(
            guard.HostRecoveryState("host-b", guard.STEADY, 3, last_sample_s=0.0, last_now_s=0.0),
        ),
    )
    second = guard.plan_progressive_recovery(
        profiles,
        [_sample("host-a", age_s=30.1), _sample("host-b", age_s=0.0, t_die_c=95.0)],
        now_s=30.2,
        states=tuple(first.next_states().values()),
    )
    by_host = {d.host_id: d for d in second.decisions}
    assert (by_host["host-a"].admitted_slots, by_host["host-a"].reason) == (0, guard.HOLD_SOAK)
    assert by_host["host-a"].next_state.soak_started_s == pytest.approx(0.1)
    assert by_host["host-a"].next_state.last_sample_s == pytest.approx(0.1)
    _assert_shed(by_host["host-b"], guard.DENY_OBSERVED_CEILING)

    rng = random.Random(20261225)
    negative_drift_trials = 0
    for _ in range(1000):
        base_t = rng.uniform(0.0, 10_000.0)
        age0 = rng.uniform(0.01, 20.0)
        dt = rng.uniform(0.1, 69.0)
        now1 = base_t + age0
        now2 = now1 + dt
        age1 = age0 + dt
        if (now2 - age1) < (now1 - age0):
            negative_drift_trials += 1

        step1 = guard.plan_progressive_recovery(
            profiles,
            [_sample("host-a", age_s=age0), _sample("host-b", age_s=0.0)],
            now_s=now1,
            states=(
                guard.HostRecoveryState(
                    "host-b",
                    guard.STEADY,
                    3,
                    last_sample_s=now1 - 1.0,
                    last_now_s=now1 - 1.0,
                ),
            ),
        )
        step2 = guard.plan_progressive_recovery(
            profiles,
            [_sample("host-a", age_s=age1), _sample("host-b", age_s=0.0, t_die_c=95.0)],
            now_s=now2,
            states=tuple(step1.next_states().values()),
        )
        decisions = {d.host_id: d for d in step2.decisions}
        assert (decisions["host-a"].admitted_slots, decisions["host-a"].reason) == (
            0,
            guard.HOLD_SOAK,
        )
        ns_a = decisions["host-a"].next_state
        assert ns_a.soak_started_s is not None and ns_a.last_sample_s is not None
        assert ns_a.last_sample_s >= ns_a.soak_started_s
        _assert_shed(decisions["host-b"], guard.DENY_OBSERVED_CEILING)
    assert negative_drift_trials >= 100


def test_frozen_collector_cap_change_instant_sample_does_not_anchor_soak() -> None:
    state: guard.HostRecoveryState | None = None
    for now in (0.0, 60.0):
        state = _decide(now, _sample(), state).next_state
    step_up = _decide(120.0, _sample(), state)
    assert (step_up.admitted_slots, step_up.reason) == (1, guard.STEP_UP)
    assert step_up.next_state.changed_at_s == 120.0
    assert step_up.next_state.soak_started_s is None

    # Re-presenting the cap-change-instant sample (t=120.0) at t=150.0 must not anchor soak.
    frozen = _decide(150.0, _sample(age_s=30.0), step_up.next_state)
    assert (frozen.admitted_slots, frozen.reason) == (1, guard.HOLD_SOAK)
    assert frozen.next_state.soak_started_s is None

    # First strictly post-change sample anchors soak at t=180.0; t=240.0 must still hold.
    first_post = _decide(180.0, _sample(), frozen.next_state)
    assert first_post.next_state.soak_started_s == 180.0
    still_soaking = _decide(240.0, _sample(), first_post.next_state)
    assert (still_soaking.admitted_slots, still_soaking.reason) == (1, guard.HOLD_SOAK)
    second_step = _decide(300.0, _sample(), still_soaking.next_state)
    assert (second_step.admitted_slots, second_step.reason) == (2, guard.STEP_UP)

    # Same invariant after a shed: re-presenting a sample from the shed instant earns no soak.
    shed = _decide(100.0, _sample(t_die_c=82.0), _running(2)).next_state
    assert shed.changed_at_s == 100.0
    frozen_after_shed = _decide(130.0, _sample(age_s=30.0), shed)
    assert frozen_after_shed.next_state.soak_started_s is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"simulation_only": False},
        {"simulation_only": 1},
        {"live_actuator_writes": 7},
        {"live_actuator_writes": -1},
        {"live_actuator_writes": False},
        {"live_clearance_granted": True},
        {"live_clearance_granted": 0},
        {"now_s": math.nan},
    ],
)
def test_recovery_plan_rejects_forged_non_simulation_fields(kwargs: dict[str, Any]) -> None:
    valid = guard.ProgressiveRecoveryPlan(now_s=0.0, config=CONFIG, decisions=())
    assert valid.simulation_only is True
    assert valid.live_actuator_writes == 0
    assert valid.live_clearance_granted is False

    base: dict[str, Any] = {"now_s": 0.0, "config": CONFIG, "decisions": ()}
    with pytest.raises(ThermalSafetyError):
        guard.ProgressiveRecoveryPlan(**{**base, **kwargs})
    with pytest.raises(ThermalSafetyError):
        replace(valid, **kwargs)


def test_implausible_high_fan_rpm_fails_closed() -> None:
    _assert_shed(
        _decide(30.0, _sample(rpm=1_000_000.0), _running(3)),
        guard.HOLD_STALE_TELEMETRY,
    )
    _assert_shed(
        _decide(30.0, _sample(rpm=guard.MAX_PLAUSIBLE_RPM + 0.001), _running(3)),
        guard.HOLD_STALE_TELEMETRY,
    )
    # Even near the ceiling where huge RPM would falsely claim rapid cooling, fail closed.
    _assert_shed(
        _decide(30.0, _sample(t_die_c=78.0, t_chassis_c=70.0, rpm=1_000_000.0), _running(3)),
        guard.HOLD_STALE_TELEMETRY,
    )
    # Exact upper bound remains accepted on a healthy sample.
    at_bound = _decide(30.0, _sample(rpm=guard.MAX_PLAUSIBLE_RPM), _running(3))
    assert at_bound.admitted_slots == 3
    with pytest.raises(ThermalSafetyError):
        guard.predict_peak_die_c(
            PROFILE,
            t_die_c=45.0,
            t_chassis_c=43.0,
            t_amb_c=24.0,
            rpm=1_000_000.0,
            slots=1,
            horizon_s=CONFIG.horizon_s,
        )


def test_sample_age_lead_compensation_catches_heating_during_age_window() -> None:
    peak_without_lead = guard.predict_peak_die_c(
        PROFILE,
        t_die_c=60.0,
        t_chassis_c=65.0,
        t_amb_c=24.0,
        rpm=1680.0,
        slots=4,
        horizon_s=CONFIG.horizon_s,
        lead_s=0.0,
        lead_slots=4,
    )
    peak_with_lead = guard.predict_peak_die_c(
        PROFILE,
        t_die_c=60.0,
        t_chassis_c=65.0,
        t_amb_c=24.0,
        rpm=1680.0,
        slots=4,
        horizon_s=CONFIG.horizon_s,
        lead_s=60.0,
        lead_slots=4,
    )
    assert peak_without_lead < CONFIG.admission_limit_c < peak_with_lead

    fresh = _decide(
        70.0,
        _sample(age_s=0.0, t_die_c=60.0, t_chassis_c=65.0, rpm=1680.0),
        _running(4),
    )
    assert (fresh.admitted_slots, fresh.reason) == (4, guard.HOLD_AT_MAX)
    assert fresh.predicted_peak_die_c == pytest.approx(peak_without_lead)

    aged = _decide(
        70.0,
        _sample(age_s=60.0, t_die_c=60.0, t_chassis_c=65.0, rpm=1680.0),
        _running(4),
    )
    _assert_shed(aged, guard.DENY_PREDICTED_CEILING)
    assert aged.candidate_peak_die_c == pytest.approx(peak_with_lead)

    # Active lead_slots during the age window is also captured even when candidate slots=0.
    idle_no_lead = guard.predict_peak_die_c(
        PROFILE,
        t_die_c=74.0,
        t_chassis_c=70.0,
        t_amb_c=24.0,
        rpm=1680.0,
        slots=0,
        horizon_s=CONFIG.horizon_s,
        lead_s=0.0,
        lead_slots=4,
    )
    idle_with_lead = guard.predict_peak_die_c(
        PROFILE,
        t_die_c=74.0,
        t_chassis_c=70.0,
        t_amb_c=24.0,
        rpm=1680.0,
        slots=0,
        horizon_s=CONFIG.horizon_s,
        lead_s=60.0,
        lead_slots=4,
    )
    assert idle_no_lead < CONFIG.admission_limit_c < idle_with_lead


def test_recovery_state_rejects_soak_anchor_at_or_before_changed_at() -> None:
    # Caller-supplied state with soak_started_s == changed_at_s (or within _TIME_EPS_S)
    # must be rejected rather than allowing a premature STEP_UP.
    for bad_soak in (100.0, 120.0, 120.0 + 1e-12):
        with pytest.raises(ThermalSafetyError, match="strictly greater than changed_at_s"):
            guard.HostRecoveryState(
                host_id="host-a",
                slots=1,
                state=guard.CANARY_1,
                changed_at_s=120.0,
                soak_started_s=bad_soak,
                last_sample_s=180.0,
                last_now_s=180.0,
            )

    # Positive control: strictly post-change soak_started_s=180.0 is accepted and holds soak.
    valid = guard.HostRecoveryState(
        host_id="host-a",
        slots=1,
        state=guard.CANARY_1,
        changed_at_s=120.0,
        soak_started_s=180.0,
        last_sample_s=180.0,
        last_now_s=180.0,
    )
    decision = _decide(
        240.0,
        _sample(age_s=0.0, t_die_c=55.0, t_chassis_c=45.0, rpm=1680.0),
        valid,
    )
    assert decision.admission == guard.ADMIT
    assert decision.reason == guard.HOLD_SOAK
    assert decision.admitted_slots == 1

