"""Public-release OPSEC, provenance verification (B1/B2), and HTML label safety (B3) tests."""

from __future__ import annotations

import hashlib
import json
import pathlib
import re

import pytest

from qbm_thermal_twin.calibration import run_full_calibration_and_lono_cv
from qbm_thermal_twin.reporting import render_html_report
from qbm_thermal_twin.safety import ThermalSafetyError
from qbm_thermal_twin.scenarios import run_scenario_suite
from qbm_thermal_twin.telemetry import (
    BUNDLED_SNAPSHOT_PATH,
    extract_real_telemetry_from_disk,
    load_bundled_telemetry,
    parse_q74_breach_temps_from_reason,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
FORBIDDEN_CACHE_NAMES = {"__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache"}

_HOME_PATH_RE = re.compile(r"/" + r"home/|/" + r"Users/")
_RFC1918_RE = re.compile(
    r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
    r"|192\.168\.\d{1,3}\.\d{1,3}"
    r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
)
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_UUID_RE = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.IGNORECASE
)
_DOT_TAG_RE = re.compile(r"DOT" + r"139", re.IGNORECASE)


def test_no_residual_cache_dirs_or_bytecode() -> None:
    found: list[str] = []
    for p in REPO_ROOT.rglob("*"):
        if ".git" in p.parts:
            continue
        if p.name in FORBIDDEN_CACHE_NAMES or p.suffix in {".pyc", ".pyo"}:
            found.append(str(p.relative_to(REPO_ROOT)))
    assert found == [], f"Residual cache/bytecode artifacts present: {found}"


def test_repo_files_free_of_opsec_leaks() -> None:
    hits: list[str] = []
    for p in sorted(REPO_ROOT.rglob("*")):
        if ".git" in p.parts or not p.is_file():
            continue
        if p.name in FORBIDDEN_CACHE_NAMES or p.suffix in {".pyc", ".pyo"}:
            continue
        text = p.read_text(encoding="utf-8")
        rel = str(p.relative_to(REPO_ROOT))
        for label, rx in (
            ("home_path", _HOME_PATH_RE),
            ("rfc1918_ip", _RFC1918_RE),
            ("email", _EMAIL_RE),
            ("uuid", _UUID_RE),
            ("dot_tag", _DOT_TAG_RE),
        ):
            m = rx.search(text)
            if m is not None:
                hits.append(f"{rel}: {label} ({m.group(0)!r})")
    assert hits == [], f"OPSEC violations found: {hits}"


def test_snapshot_source_provenance_uses_basenames_only() -> None:
    doc = json.loads(BUNDLED_SNAPSHOT_PATH.read_text(encoding="utf-8"))
    sp = doc["source_provenance"]
    for key, val in sp.items():
        if key == "power_telemetry_logs":
            assert isinstance(val, list)
            for item in val:
                path_val = str(item["path"])
                assert "/" not in path_val and "\\" not in path_val
        else:
            path_val = str(val["path"])
            assert "/" not in path_val and "\\" not in path_val
    # Opus Advisory 2: redacted basename on Phase 2 fan rollout receipt is explicitly flagged
    assert sp["q75_phase2_fans"]["filename_redacted"] is True
    assert "redacted" in str(sp["q75_phase2_fans"]["note"]).lower()


def test_parse_q74_breach_temps_from_reason_valid_and_fail_closed() -> None:
    good = (
        "PERSISTENT_48_GUARD_BREACH:"
        "['node17_TEMP_85.0C>=85.0C', 'bm-qbm01_TEMP_90.0C>=85.0C', 'bm-qbm02_TEMP_86.0C>=85.0C']"
    )
    assert parse_q74_breach_temps_from_reason(good) == {
        "node17": 85.0,
        "bm-qbm01": 90.0,
        "bm-qbm02": 86.0,
    }
    for bad in (
        "STALE_ILO5_JSON_PAYLOAD",
        "",
        "PERSISTENT_48_GUARD_BREACH:[]",
        "PERSISTENT_48_GUARD_BREACH:['unknown-host_TEMP_91.0C>=85.0C']",
        "PERSISTENT_48_GUARD_BREACH:['node17_TEMP_84.9C>=85.0C']",
        "PERSISTENT_48_GUARD_BREACH:['node17_TEMP_85.0C>=85.0C', 'node17_TEMP_86.0C>=85.0C']",
        "PERSISTENT_48_GUARD_BREACH:['node17_TEMP_85.0C>=85.0C'] trailing_junk",
        "PERSISTENT_48_GUARD_BREACH:['node17_TEMP_85.0C>=85.0C', 'GARBAGE']",
    ):
        with pytest.raises(ThermalSafetyError):
            parse_q74_breach_temps_from_reason(bad)


def test_extract_fails_closed_on_overwritten_heartbeat(tmp_path: pathlib.Path) -> None:
    """Regression test for Opus Advisory 1: heartbeat SHA-256 and UTC timestamp are pinned."""
    wave6 = tmp_path / "wave6"
    power = tmp_path / "power"
    env = tmp_path / "operating_envelope_v1.json"
    power.mkdir()
    env.write_text("{}", encoding="utf-8")

    rec_payload = json.dumps(
        {
            "recontained_utc": "2026-12-25T05:22:32Z",
            "reason": (
                "PERSISTENT_48_GUARD_BREACH:"
                "['node17_TEMP_85.0C>=85.0C', 'bm-qbm01_TEMP_90.0C>=85.0C', "
                "'bm-qbm02_TEMP_86.0C>=85.0C']"
            ),
            "kill_internal_s": 15.045,
            "clean_f1_zero": True,
        }
    )
    rec_sha = hashlib.sha256(rec_payload.encode("utf-8")).hexdigest()

    overwritten_hb = json.dumps({"heartbeat_utc": "2026-12-25T07:02:47Z", "dell_hosts": {}})
    overwritten_hb_sha = hashlib.sha256(overwritten_hb.encode("utf-8")).hexdigest()

    rel_receipts: dict[str, str] = {
        "q74_mono16_bd32_and_fans_0212Z/Q74_48_RECONTAINMENT_RECEIPT.json": rec_payload,
        "q74_mono16_bd32_and_fans_0212Z/PERSISTENT_48_GUARD_HEARTBEAT.json": overwritten_hb,
        "q74_mono16_bd32_and_fans_0212Z/Q74_48_ACTIVATION_RECEIPT.json": "{}",
        "q75_fan_rollout/PHASE2_COHORT_AND_8QBM_RECEIPT.json": '{"hosts": []}',
        "q68_1_stage_g_c4_split_0043Z/Q68_1_STAGE_G_C4_TRACE.json": "{}",
        "q70_stage_g_c8_all_qbm_0108Z/Q70_C8_STAGE_G_TRACE.json": "{}",
        "q71_stage_g_c16_all_qbm_0127Z/Q71_C16_STAGE_G_TRACE.json": "{}",
        "q62_1_live_f1_f2_soak_0023Z/q60_3_stage_f1_node5_c1_receipt.json": "{}",
    }
    for rel, raw in rel_receipts.items():
        fp = wave6 / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(raw, encoding="utf-8")

    # Even with a valid recontainment receipt, an overwritten heartbeat fails closed on SHA-256
    with pytest.raises(ThermalSafetyError, match="heartbeat receipt SHA-256 mismatch"):
        extract_real_telemetry_from_disk(
            wave6,
            power,
            env,
            expected_recontainment_sha256=rec_sha,
        )

    # Even if SHA-256 matches, a wrong heartbeat_utc fails closed on timestamp mismatch
    with pytest.raises(ThermalSafetyError, match="heartbeat receipt timestamp mismatch"):
        extract_real_telemetry_from_disk(
            wave6,
            power,
            env,
            expected_recontainment_sha256=rec_sha,
            expected_heartbeat_sha256=overwritten_hb_sha,
        )


def test_extract_fails_closed_on_overwritten_receipt(tmp_path: pathlib.Path) -> None:
    wave6 = tmp_path / "wave6"
    power = tmp_path / "power"
    env = tmp_path / "operating_envelope_v1.json"
    power.mkdir()
    env.write_text("{}", encoding="utf-8")

    rel_receipts = {
        "q74_mono16_bd32_and_fans_0212Z/Q74_48_RECONTAINMENT_RECEIPT.json": {
            "recontained_utc": "2026-12-25T06:36:10Z",
            "reason": "STALE_ILO5_JSON_PAYLOAD",
            "kill_internal_s": 0.0,
            "clean_f1_zero": True,
        },
        "q74_mono16_bd32_and_fans_0212Z/PERSISTENT_48_GUARD_HEARTBEAT.json": {},
        "q74_mono16_bd32_and_fans_0212Z/Q74_48_ACTIVATION_RECEIPT.json": {},
        "q75_fan_rollout/PHASE2_COHORT_AND_8QBM_RECEIPT.json": {"hosts": []},
        "q68_1_stage_g_c4_split_0043Z/Q68_1_STAGE_G_C4_TRACE.json": {},
        "q70_stage_g_c8_all_qbm_0108Z/Q70_C8_STAGE_G_TRACE.json": {},
        "q71_stage_g_c16_all_qbm_0127Z/Q71_C16_STAGE_G_TRACE.json": {},
        "q62_1_live_f1_f2_soak_0023Z/q60_3_stage_f1_node5_c1_receipt.json": {},
    }
    for rel, payload in rel_receipts.items():
        fp = wave6 / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ThermalSafetyError, match="SHA-256 mismatch"):
        extract_real_telemetry_from_disk(wave6, power, env)


def test_html_report_avoids_unsafe_safe_labels_and_tightens_csp() -> None:
    ds = load_bundled_telemetry()
    cal = run_full_calibration_and_lono_cv(ds, dt_opt=2.0, dt_eval=1.0)
    scenarios, t85 = run_scenario_suite(cal.two_node_params, ds)
    html_text = render_html_report(ds, cal, scenarios, t85)

    assert "base-uri 'none'" in html_text
    assert "form-action 'none'" in html_text
    assert "&gt;1,800 s safe" not in html_text
    assert ">Safe<" not in html_text
    assert "row-safe" not in html_text
    assert "not reached within 1,800 s" in html_text
    assert "No simulated breach" in html_text
    assert "within ±" in html_text
    assert "--safe:" not in html_text
