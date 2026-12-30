"""Public-release OPSEC, provenance verification, and HTML label safety tests."""

from __future__ import annotations

import ast
import hashlib
import json
import pathlib
import re
import subprocess

import pytest

from qbm_thermal_twin.calibration import run_full_calibration_and_lono_cv
from qbm_thermal_twin.cli import main as cli_main
from qbm_thermal_twin.reporting import render_html_report
from qbm_thermal_twin.safety import ThermalSafetyError
from qbm_thermal_twin.scenarios import run_scenario_suite
from qbm_thermal_twin.telemetry import (
    BUNDLED_SNAPSHOT_PATH,
    INLET_IDS,
    QBM_HOSTS,
    RECEIPT_LAYOUT,
    QbmTelemetryDataset,
    _make_pseudonymizer,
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
_OCTET_TAG_RE = re.compile(r"\bDOT\d{1,3}\b", re.IGNORECASE)

# Internal-identifier denylist. Every pattern is a purely generic shape — no real hostname,
# guard unit name, private repo, username, or campaign tag appears here even in split form.
_INTERNAL_IDENTIFIER_RES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("bare_metal_host", re.compile(r"(?<![A-Za-z0-9])bm-[a-z0-9]+", re.IGNORECASE)),
    ("numbered_node_host", re.compile(r"node[-_]?\d+", re.IGNORECASE)),
    ("hypervisor_host", re.compile(r"esxi[-_]?\d+", re.IGNORECASE)),
    ("unprefixed_host_suffix", re.compile(r"qbm_?0\d", re.IGNORECASE)),
    ("internal_unit_name", re.compile(r"(?<![A-Za-z0-9])bd[-_][a-z0-9]+", re.IGNORECASE)),
    (
        "internal_guard_name",
        re.compile(
            r"\b[A-Z]+_\d+_GUARD(?:_BREACH)?\b"
            r"|\bfleet-[a-z0-9]+-guard\b"
            r"|\brecontain_all_to_[a-z0-9_]+\b",
            re.IGNORECASE,
        ),
    ),
    (
        "internal_campaign_tag",
        re.compile(
            r"(?<![A-Za-z0-9])Q\d{2}[-_]\d{1,2}(?![0-9A-Za-z])",
            re.IGNORECASE,
        ),
    ),
    ("internal_mesh_host", re.compile(r"\b[a-z0-9]+-mesh\b", re.IGNORECASE)),
    (
        "internal_monorepo_ref",
        re.compile(r"\b[a-z0-9]+-monorepo(?:-[a-z0-9-]+)?\b", re.IGNORECASE),
    ),
    (
        "internal_user_ref",
        re.compile(
            r"(?<![A-Za-z0-9._-])~[a-z][a-z0-9_-]{1,31}/"
            r"|(?<![A-Za-z0-9._-])(?:username|acct|account|user_id|owner_user)"
            r"\s*[:=]\s*['\"]?[a-z][a-z0-9._-]{2,31}"
            r"|(?<![A-Za-z0-9._-])git@[a-z0-9.-]+:[a-z0-9._-]+/",
            re.IGNORECASE,
        ),
    ),
    ("internal_rack_slot", re.compile(r"\bSlot\s+\d+\b")),
    (
        "ci_run_or_pr_ref",
        re.compile(
            r"runs?(?:[ _]?id)?\W{0,3}\d{8,}|\bPR\s*`?#\s*\d+|\bpull/\d+", re.IGNORECASE
        ),
    ),
    ("campaign_name", re.compile(r"(?<![A-Za-z0-9])wave[-_]?\d", re.IGNORECASE)),
    ("review_comment_tag", re.compile(r"(?:Advisory|Blocker)\s*\d", re.IGNORECASE)),
    (
        "campaign_receipt_dir",
        re.compile(
            r"(?<![A-Za-z0-9])q\d{2}_(?:\d_)?(?:[a-z0-9]+_)*?(?:\d{4}Z|fan_rollout)",
            re.IGNORECASE,
        ),
    ),
)


def _repo_files() -> list[pathlib.Path]:
    out: list[pathlib.Path] = []
    for p in sorted(REPO_ROOT.rglob("*")):
        rel_parts = p.relative_to(REPO_ROOT).parts
        if (
            ".git" in rel_parts
            or any(part in FORBIDDEN_CACHE_NAMES for part in rel_parts)
            or any(part.endswith(".egg-info") for part in rel_parts)
            or not p.is_file()
            or p.suffix in {".pyc", ".pyo"}
        ):
            continue
        out.append(p)
    return out


def test_no_residual_cache_dirs_or_bytecode() -> None:
    proc = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=REPO_ROOT,
        capture_output=True,
        check=True,
    )
    tracked = [entry.decode("utf-8") for entry in proc.stdout.split(b"\x00") if entry]
    found: list[str] = []
    for rel in tracked:
        rel_path = pathlib.PurePosixPath(rel)
        if any(part in FORBIDDEN_CACHE_NAMES for part in rel_path.parts) or rel_path.suffix in {
            ".pyc",
            ".pyo",
        }:
            found.append(rel)
    assert found == [], f"Tracked residual cache/bytecode artifacts present: {found}"


def test_repo_files_free_of_opsec_leaks() -> None:
    hits: list[str] = []
    for p in _repo_files():
        text = p.read_text(encoding="utf-8")
        rel = str(p.relative_to(REPO_ROOT))
        for label, rx in (
            ("home_path", _HOME_PATH_RE),
            ("rfc1918_ip", _RFC1918_RE),
            ("email", _EMAIL_RE),
            ("uuid", _UUID_RE),
            ("octet_tag", _OCTET_TAG_RE),
        ):
            m = rx.search(text)
            if m is not None:
                hits.append(f"{rel}: {label} ({m.group(0)!r})")
    assert hits == [], f"OPSEC violations found: {hits}"


def test_repo_free_of_internal_identifiers() -> None:
    files = _repo_files()
    assert BUNDLED_SNAPSHOT_PATH in files  # the scan really covers the data snapshot
    hits: list[str] = []
    for p in files:
        rel = str(p.relative_to(REPO_ROOT))
        haystack = f"{rel}\n{p.read_text(encoding='utf-8')}"
        for label, rx in _INTERNAL_IDENTIFIER_RES:
            m = rx.search(haystack)
            if m is not None:
                hits.append(f"{rel}: {label} ({m.group(0)!r})")
    assert hits == [], f"Internal identifiers found: {hits}"


def _eval_const_str(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _eval_const_str(node.left)
        right = _eval_const_str(node.right)
        if left is not None and right is not None:
            return left + right
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "join"
        and len(node.args) == 1
        and not node.keywords
    ):
        sep = _eval_const_str(node.func.value)
        seq = node.args[0]
        if sep is not None and isinstance(seq, (ast.List, ast.Tuple)):
            parts: list[str] = []
            for elt in seq.elts:
                val = _eval_const_str(elt)
                if val is None:
                    return None
                parts.append(val)
            return sep.join(parts)
    return None


def _reconstructed_py_strings(
    source: str,
    *,
    skip_funcs: frozenset[str] = frozenset(),
    skip_assigns: frozenset[str] = frozenset(),
) -> list[str]:
    tree = ast.parse(source)
    out: list[str] = []

    def _visit(node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in skip_funcs:
            return
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in skip_assigns
        ):
            return
        val = _eval_const_str(node)
        if val is not None:
            out.append(val)
            return
        for child in ast.iter_child_nodes(node):
            _visit(child)

    _visit(tree)
    return out


_SYNTHETIC_CONTROL_FUNCS_BY_FILE: dict[str, frozenset[str]] = {
    "tests/test_opsec_and_provenance.py": frozenset(
        {
            "test_internal_identifier_denylist_positive_controls",
            "test_denylist_and_generic_scanners_controls",
            "test_parse_q74_breach_temps_from_reason_valid_and_fail_closed",
            "test_ast_split_literal_reconstructor_catches_obfuscated_literals",
            "test_extract_rejects_legacy_prefix_on_unpinned_sha256",
            "_write_synthetic_campaign",
        }
    ),
    "tests/test_cadence_and_progressive_hysteresis.py": frozenset(
        {"test_cli_cadence_sim_emits_strict_json_with_provenance_and_zero_opsec_leaks"}
    ),
    "tests/test_predictive_admission_guard.py": frozenset(
        {"test_cli_admission_sim_is_repeatable_and_opsec_clean"}
    ),
}
_SYNTHETIC_CONTROL_ASSIGNS_BY_FILE: dict[str, frozenset[str]] = {
    "tests/test_opsec_and_provenance.py": frozenset({"_HOME_PATH_RE"}),
}


def _scan_text_for_opsec_and_ids(text: str) -> list[str]:
    found: list[str] = []
    for label, rx in (
        ("home_path", _HOME_PATH_RE),
        ("rfc1918_ip", _RFC1918_RE),
        ("email", _EMAIL_RE),
        ("uuid", _UUID_RE),
        ("octet_tag", _OCTET_TAG_RE),
        *_INTERNAL_IDENTIFIER_RES,
    ):
        m = rx.search(text)
        if m is not None:
            found.append(f"{label} ({m.group(0)!r})")
    return found


def test_repo_python_reconstructed_literals_clean() -> None:
    hits: list[str] = []
    py_files = [p for p in _repo_files() if p.suffix == ".py"]
    assert pathlib.Path(__file__).resolve() in py_files
    for p in py_files:
        rel = p.relative_to(REPO_ROOT).as_posix()
        skip = _SYNTHETIC_CONTROL_FUNCS_BY_FILE.get(rel, frozenset())
        skip_assigns = _SYNTHETIC_CONTROL_ASSIGNS_BY_FILE.get(rel, frozenset())
        reconstructed_list = _reconstructed_py_strings(
            p.read_text(encoding="utf-8"), skip_funcs=skip, skip_assigns=skip_assigns
        )
        for reconstructed in reconstructed_list:
            for hit in _scan_text_for_opsec_and_ids(reconstructed):
                hits.append(f"{rel}: reconstructed {hit}")
    assert hits == [], f"Reconstructed Python literal leaks found: {hits}"


def test_ast_split_literal_reconstructor_catches_obfuscated_literals() -> None:
    synthetic_src = (
        'a = "bm-" + "example01"\n'
        'b = "".join(["qbm", "09"])\n'
        'c = "acme-" + "monorepo"\n'
        'd = "~demo" + "/work"\n'
        'e = "git" + "@" + "example.invalid:" + "acct/repo.git"\n'
    )
    vals = _reconstructed_py_strings(synthetic_src)
    hits = [h for v in vals for h in _scan_text_for_opsec_and_ids(v)]
    assert any("bare_metal_host" in h for h in hits)
    assert any("unprefixed_host_suffix" in h for h in hits)
    assert any("internal_monorepo_ref" in h for h in hits)
    assert any("internal_user_ref" in h for h in hits)


@pytest.mark.parametrize(
    ("label", "sample"),
    [
        ("bare_metal_host", "INTERNAL_HOST_EXAMPLE bm-" + "example01"),
        ("numbered_node_host", "host node" + "99__campaign"),
        ("hypervisor_host", "esx" + "i99=-3.0"),
        ("internal_unit_name", "bd-" + "example-guard.service"),
        ("internal_guard_name", "LEGACY" + "_99_GUARD_BREACH:[]"),
        ("internal_guard_name", "fleet-" + "example-guard.service"),
        ("internal_guard_name", "recontain_all_to_" + "zero_example"),
        ("internal_campaign_tag", "Q99" + "_88_RECONTAINMENT"),
        ("internal_campaign_tag", "Q99" + "-88 trip"),
        ("internal_mesh_host", "example-" + "mesh"),
        ("internal_monorepo_ref", "acme-" + "monorepo-example"),
        ("internal_user_ref", "~demo" + "_user/work"),
        ("internal_user_ref", "username=" + "demo_user"),
        ("internal_user_ref", "git" + "@" + "example.invalid:" + "demo_user/repo.git"),
        ("internal_rack_slot", "Sl" + "ot 99 / Sl" + "ot 100"),
        ("ci_run_or_pr_ref", "(run " + "12345678901)"),
        ("ci_run_or_pr_ref", "PR `#" + "1234`"),
        ("ci_run_or_pr_ref", "actions/runs/" + "12345678901"),
        ("ci_run_or_pr_ref", "pull/" + "1234"),
        ("unprefixed_host_suffix", "qbm" + "09 86C"),
        ("campaign_name", "--wave" + "9-dir"),
        ("review_comment_tag", "Reviewer Blocker " + "7"),
        ("campaign_receipt_dir", "q99_" + "synthetic_stage_0000Z/x.json"),
        ("campaign_receipt_dir", "q99_" + "fan_rollout/x.json"),
    ],
)
def test_internal_identifier_denylist_positive_controls(label: str, sample: str) -> None:
    assert dict(_INTERNAL_IDENTIFIER_RES)[label].search(sample) is not None


def test_denylist_and_generic_scanners_controls() -> None:
    public = "qbm-01 inlet-01 2-node 8-node LONO thermal-guard.service q75_phase2_fans"
    assert not any(rx.search(public) for _, rx in _INTERNAL_IDENTIFIER_RES)
    assert _OCTET_TAG_RE.search("host DOT" + "7") is not None
    assert _RFC1918_RE.search("addr 10." + "0.0.1") is not None
    assert _RFC1918_RE.search("addr 192." + "0.2.1") is None


def test_snapshot_source_provenance_uses_basenames_only() -> None:
    doc = json.loads(BUNDLED_SNAPSHOT_PATH.read_text(encoding="utf-8"))
    sp = doc["source_provenance"]
    for key, val in sp.items():
        if key == "pseudonymization":
            continue
        if key == "power_telemetry_logs":
            assert isinstance(val, list)
            for item in val:
                path_val = str(item["path"])
                assert "/" not in path_val and "\\" not in path_val
        else:
            path_val = str(val["path"])
            assert "/" not in path_val and "\\" not in path_val
    # All 8 renamed receipt basenames carry uniform public-alias provenance annotations
    for key in RECEIPT_LAYOUT:
        assert sp[key]["filename_redacted"] is True
        note = str(sp[key]["note"]).lower()
        assert "public alias" in note and "original" in note
    assert sp["pseudonymization"]["applied"] is True
    assert "pseudonym" in str(sp["pseudonymization"]["note"]).lower()


def test_parse_q74_breach_temps_from_reason_valid_and_fail_closed() -> None:
    good = (
        "THERMAL_GUARD_BREACH:"
        "['qbm-04_TEMP_85.0C>=85.0C', 'qbm-05_TEMP_90.0C>=85.0C', 'qbm-06_TEMP_86.0C>=85.0C']"
    )
    assert parse_q74_breach_temps_from_reason(good) == {
        "qbm-04": 85.0,
        "qbm-05": 90.0,
        "qbm-06": 86.0,
    }
    for bad in (
        "STALE_ILO5_JSON_PAYLOAD",
        "",
        "SYNTHETIC" + "_99_GUARD_BREACH:['qbm-05_TEMP_90.0C>=85.0C']",
        "UNAPPROVED" + "_1_GUARD_BREACH:['qbm-05_TEMP_90.0C>=85.0C']",
        "THERMAL_GUARD_BREACH:[]",
        "THERMAL_GUARD_BREACH:['unknown-host_TEMP_91.0C>=85.0C']",
        "THERMAL_GUARD_BREACH:['qbm-04_TEMP_84.9C>=85.0C']",
        "THERMAL_GUARD_BREACH:['qbm-04_TEMP_85.0C>=85.0C', 'qbm-04_TEMP_86.0C>=85.0C']",
        "THERMAL_GUARD_BREACH:['qbm-04_TEMP_85.0C>=85.0C'] trailing_junk",
        "THERMAL_GUARD_BREACH:['qbm-04_TEMP_85.0C>=85.0C', 'GARBAGE']",
    ):
        with pytest.raises(ThermalSafetyError):
            parse_q74_breach_temps_from_reason(bad)


def test_extract_fails_closed_on_overwritten_heartbeat(tmp_path: pathlib.Path) -> None:
    """Regression test: heartbeat SHA-256 and UTC timestamp are pinned."""
    receipts = tmp_path / "receipts"
    power = tmp_path / "power"
    env = tmp_path / "operating_envelope_v1.json"
    power.mkdir()
    env.write_text("{}", encoding="utf-8")

    rec_payload = json.dumps(
        {
            "recontained_utc": "2026-12-25T05:22:32Z",
            "reason": (
                "THERMAL_GUARD_BREACH:"
                "['qbm-04_TEMP_85.0C>=85.0C', 'qbm-05_TEMP_90.0C>=85.0C', "
                "'qbm-06_TEMP_86.0C>=85.0C']"
            ),
            "kill_internal_s": 15.045,
            "clean_f1_zero": True,
        }
    )
    rec_sha = hashlib.sha256(rec_payload.encode("utf-8")).hexdigest()

    overwritten_hb = json.dumps({"heartbeat_utc": "2026-12-25T07:02:47Z", "dell_hosts": {}})
    overwritten_hb_sha = hashlib.sha256(overwritten_hb.encode("utf-8")).hexdigest()

    rel_receipts: dict[str, str] = {
        RECEIPT_LAYOUT["q74_recontainment"]: rec_payload,
        RECEIPT_LAYOUT["q74_heartbeat"]: overwritten_hb,
        RECEIPT_LAYOUT["q74_activation"]: "{}",
        RECEIPT_LAYOUT["q75_phase2_fans"]: '{"hosts": []}',
        RECEIPT_LAYOUT["q69_c4_trace"]: "{}",
        RECEIPT_LAYOUT["q70_c8_trace"]: "{}",
        RECEIPT_LAYOUT["q71_c16_trace"]: "{}",
        RECEIPT_LAYOUT["f1_c1_receipt"]: "{}",
    }
    for rel, raw in rel_receipts.items():
        fp = receipts / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(raw, encoding="utf-8")

    # Even with a valid recontainment receipt, an overwritten heartbeat fails closed on SHA-256
    with pytest.raises(ThermalSafetyError, match="heartbeat receipt SHA-256 mismatch"):
        extract_real_telemetry_from_disk(
            receipts,
            power,
            env,
            expected_recontainment_sha256=rec_sha,
        )

    # Even if SHA-256 matches, a wrong heartbeat_utc fails closed on timestamp mismatch
    with pytest.raises(ThermalSafetyError, match="heartbeat receipt timestamp mismatch"):
        extract_real_telemetry_from_disk(
            receipts,
            power,
            env,
            expected_recontainment_sha256=rec_sha,
            expected_heartbeat_sha256=overwritten_hb_sha,
        )


def test_extract_fails_closed_on_overwritten_receipt(tmp_path: pathlib.Path) -> None:
    receipts = tmp_path / "receipts"
    power = tmp_path / "power"
    env = tmp_path / "operating_envelope_v1.json"
    power.mkdir()
    env.write_text("{}", encoding="utf-8")

    rel_receipts = {
        RECEIPT_LAYOUT["q74_recontainment"]: {
            "recontained_utc": "2026-12-25T06:36:10Z",
            "reason": "STALE_ILO5_JSON_PAYLOAD",
            "kill_internal_s": 0.0,
            "clean_f1_zero": True,
        },
        RECEIPT_LAYOUT["q74_heartbeat"]: {},
        RECEIPT_LAYOUT["q74_activation"]: {},
        RECEIPT_LAYOUT["q75_phase2_fans"]: {"hosts": []},
        RECEIPT_LAYOUT["q69_c4_trace"]: {},
        RECEIPT_LAYOUT["q70_c8_trace"]: {},
        RECEIPT_LAYOUT["q71_c16_trace"]: {},
        RECEIPT_LAYOUT["f1_c1_receipt"]: {},
    }
    for rel, payload in rel_receipts.items():
        fp = receipts / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ThermalSafetyError, match="SHA-256 mismatch"):
        extract_real_telemetry_from_disk(receipts, power, env)


_RAW_HOSTS = tuple(f"rawhost-{c}" for c in "abcdefgh")
_RAW_INLETS = tuple(f"rawprobe-{c}" for c in "abcd")
_ALIASES = dict(zip(_RAW_HOSTS + _RAW_INLETS, QBM_HOSTS + INLET_IDS, strict=True))


def _write_synthetic_campaign(root: pathlib.Path) -> dict[str, str]:
    """Write minimal synthetic receipts that use raw (non-public) identifiers."""
    inlets = dict(zip(_RAW_INLETS, (99.0, 23.0, 25.0, 26.0), strict=True))
    temps = {h: {"max_temp_c": 60.0} for h in _RAW_HOSTS}
    breach = f"['{_RAW_HOSTS[4]}_TEMP_90.0C>=85.0C']"
    trace = [{"ts_utc": "2026-12-25T01:00:00Z", "hosts": temps}]
    fan_hosts = [
        {
            "role": "qbm",
            "host": h,
            "completed_utc": "2026-12-25T01:00:00Z",
            "pre": {"fan_ctrl_ovrd": "Enabled", "pwm1": 255, "rpm": 5600, "max_temp_c": 50.0},
            "post": {
                "fan_ctrl_ovrd": "Disabled",
                "pwm1": 128,
                "rpm": 1680,
                "max_temp_c": 60.0,
                "uptime": f"{h} up 1 minute",
            },
        }
        for h in _RAW_HOSTS
    ]
    docs: dict[str, object] = {
        "q74_recontainment": {
            "recontained_utc": "2026-12-25T05:22:32Z",
            "reason": "SYNTHETIC" + "_99_GUARD_BREACH:" + breach,
            "kill_internal_s": 15.0,
            "clean_f1_zero": True,
        },
        "q74_heartbeat": {
            "heartbeat_utc": "2026-12-25T05:21:59Z",
            "dell_hosts": temps,
            "esxi_inlets_c": inlets,
        },
        "q74_activation": {
            "post_telemetry": {
                "ts_utc": "2026-12-25T03:31:24Z",
                "hosts": temps,
                "esxi_inlets_c": inlets,
            }
        },
        "q75_phase2_fans": {"hosts": fan_hosts},
        "q69_c4_trace": trace,
        "q70_c8_trace": trace,
        "q71_c16_trace": trace,
        "f1_c1_receipt": {
            "samples": [{"utc": "2026-12-25T00:30:00Z", "hosts": temps, "esxi_inlet_c": inlets}]
        },
    }
    shas: dict[str, str] = {}
    for key, rel in RECEIPT_LAYOUT.items():
        fp = root / "receipts" / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps(docs[key]).encode("utf-8")
        fp.write_bytes(raw)
        shas[key] = hashlib.sha256(raw).hexdigest()

    (root / "power").mkdir()
    watts = {h: {"power_watts": 40.0, "psys_watts": 60.0} for h in _RAW_HOSTS}
    trip_stamps = ("21:49", "22:01", "22:13", "22:25", "22:37", "22:49")
    stamps = ("00:30:00", "01:00:00", "01:10:00", "01:30:00", *(f"05:{m}" for m in trip_stamps))
    (root / "power" / "power_telemetry.jsonl").write_text(
        "".join(
            json.dumps({"timestamp_utc": f"2026-12-25T{t}Z", "hosts": watts}) + "\n"
            for t in stamps
        ),
        encoding="utf-8",
    )
    (root / "envelope.json").write_text("{}", encoding="utf-8")
    return shas


def test_extract_applies_private_aliases_and_fails_closed_without_them(
    tmp_path: pathlib.Path,
) -> None:
    shas = _write_synthetic_campaign(tmp_path)

    def _extract(aliases: dict[str, str] | None) -> QbmTelemetryDataset:
        return extract_real_telemetry_from_disk(
            tmp_path / "receipts",
            tmp_path / "power",
            tmp_path / "envelope.json",
            expected_recontainment_sha256=shas["q74_recontainment"],
            expected_heartbeat_sha256=shas["q74_heartbeat"],
            host_aliases=aliases,
        )

    ds = _extract(_ALIASES)
    dumped = json.dumps(ds.to_dict())
    assert "rawhost" not in dumped and "rawprobe" not in dumped
    assert [h.host for h in ds.q74_trip_hosts] == list(QBM_HOSTS)
    assert ds.q74_trip_summary["breaching_hosts"] == {"qbm-05": 90.0}
    assert ds.q74_trip_summary["reason"].startswith("THERMAL_GUARD_BREACH:")
    assert list(ds.q74_trip_summary["esxi_inlets_052159z_c"]) == list(INLET_IDS)
    # The faulty probe is quarantined by pseudonym even when its reading looks positive
    assert ds.q74_trip_summary["valid_inlet_proxy_052159z_c"] == 24.67
    assert ds.source_provenance["pseudonymization"]["applied"] is True
    assert ds.source_provenance["q74_heartbeat"]["sha256"] == shas["q74_heartbeat"]

    with pytest.raises(ThermalSafetyError, match="Unknown host"):
        _extract(None)
    without_probe = {k: v for k, v in _ALIASES.items() if k != _RAW_INLETS[0]}
    with pytest.raises(ThermalSafetyError, match="Unknown inlet sensor"):
        _extract(without_probe)
    without_host = {k: v for k, v in _ALIASES.items() if k != _RAW_HOSTS[0]}
    with pytest.raises(ThermalSafetyError, match="Unknown qbm host"):
        _extract(without_host)
    for bad in (
        {**_ALIASES, _RAW_HOSTS[0]: "qbm-02"},
        {**_ALIASES, _RAW_HOSTS[0]: "not-a-pseudonym"},
        {"": "qbm-01"},
    ):
        with pytest.raises(ThermalSafetyError, match="one-to-one"):
            _extract(bad)


def test_extract_rejects_surviving_raw_identifier(tmp_path: pathlib.Path) -> None:
    shas = _write_synthetic_campaign(tmp_path)
    leaky = tmp_path / f"{_RAW_HOSTS[0].upper()}_envelope.json"
    leaky.write_text("{}", encoding="utf-8")
    with pytest.raises(ThermalSafetyError, match="survived pseudonymization"):
        extract_real_telemetry_from_disk(
            tmp_path / "receipts",
            tmp_path / "power",
            leaky,
            expected_recontainment_sha256=shas["q74_recontainment"],
            expected_heartbeat_sha256=shas["q74_heartbeat"],
            host_aliases=_ALIASES,
        )


def test_pseudonymizer_matches_whole_names_only_and_rejects_collisions() -> None:
    rewrite = _make_pseudonymizer({"h1": "qbm-01", "h1_b": "qbm-02", "h10": "qbm-03"})
    assert rewrite(["h1_TEMP", "h1_b", "h10", "h1x", "xh1", "h1-mgmt"]) == [
        "qbm-01_TEMP",
        "qbm-02",
        "qbm-03",
        "h1x",
        "xh1",
        "h1-mgmt",
    ]
    with pytest.raises(ThermalSafetyError, match="collide"):
        rewrite({"h1": 1, "qbm-01": 2})


@pytest.mark.parametrize("command", [["extract"], ["report", "--from-disk"]])
def test_cli_passes_host_aliases_to_extractor(
    command: list[str], tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    alias = tmp_path / "aliases.json"
    alias.write_text(json.dumps(_ALIASES), encoding="utf-8")
    seen: list[object] = []

    def _capture(*_args: object, **kwargs: object) -> None:
        seen.append(kwargs["host_aliases"])
        raise ThermalSafetyError("stop after capture")

    monkeypatch.setattr("qbm_thermal_twin.cli.extract_real_telemetry_from_disk", _capture)
    argv = [*command, "--receipts-dir", str(tmp_path), "--power-dir", str(tmp_path)]
    argv += ["--envelope-json", str(alias), "--host-alias-json", str(alias)]
    with pytest.raises(ThermalSafetyError, match="stop after capture"):
        cli_main(argv)
    assert seen == [_ALIASES]


def test_cli_rejects_malformed_host_alias_json(tmp_path: pathlib.Path) -> None:
    alias = tmp_path / "aliases.json"
    alias.write_text('["not", "an", "object"]', encoding="utf-8")
    argv = ["extract", "--receipts-dir", str(tmp_path), "--power-dir", str(tmp_path)]
    argv += ["--envelope-json", str(alias), "--output", str(tmp_path / "out.json")]
    with pytest.raises(ThermalSafetyError, match="JSON object"):
        cli_main([*argv, "--host-alias-json", str(alias)])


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


def test_receipt_layout_documented_in_readme() -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    for key, rel_path in RECEIPT_LAYOUT.items():
        assert key in readme, f"RECEIPT_LAYOUT key {key!r} missing from README.md"
        assert rel_path in readme, f"RECEIPT_LAYOUT path {rel_path!r} missing from README.md"


def test_extract_rejects_legacy_prefix_on_unpinned_sha256(tmp_path: pathlib.Path) -> None:
    """Legacy breach-reason normalization must never bypass SHA-256 receipt pinning."""
    receipts = tmp_path / "receipts"
    power = tmp_path / "power"
    env = tmp_path / "operating_envelope_v1.json"
    power.mkdir()
    env.write_text("{}", encoding="utf-8")

    legacy_rec = json.dumps(
        {
            "recontained_utc": "2026-12-25T05:22:32Z",
            "reason": "LEGACY" + "_99_GUARD_BREACH:['qbm-04_TEMP_85.0C>=85.0C']",
            "kill_internal_s": 15.045,
            "clean_f1_zero": True,
        }
    )
    rel_receipts: dict[str, str] = {
        RECEIPT_LAYOUT["q74_recontainment"]: legacy_rec,
        RECEIPT_LAYOUT["q74_heartbeat"]: (
            '{"heartbeat_utc": "2026-12-25T05:21:59Z", "dell_hosts": {}}'
        ),
        RECEIPT_LAYOUT["q74_activation"]: "{}",
        RECEIPT_LAYOUT["q75_phase2_fans"]: '{"hosts": []}',
        RECEIPT_LAYOUT["q69_c4_trace"]: "{}",
        RECEIPT_LAYOUT["q70_c8_trace"]: "{}",
        RECEIPT_LAYOUT["q71_c16_trace"]: "{}",
        RECEIPT_LAYOUT["f1_c1_receipt"]: "{}",
    }
    for rel, raw in rel_receipts.items():
        fp = receipts / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(raw, encoding="utf-8")

    with pytest.raises(ThermalSafetyError, match="SHA-256 mismatch"):
        extract_real_telemetry_from_disk(receipts, power, env)
