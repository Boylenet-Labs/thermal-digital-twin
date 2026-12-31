"""Command-line interface for the QBM1250 Lumped-Capacitance RC Thermal Digital Twin."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from collections.abc import Sequence

from .admission_guard import AdmissionGuardConfig, simulate_progressive_recovery
from .cadence_hysteresis import compare_60s_vs_120s_cadence
from .calibration import run_full_calibration_and_lono_cv
from .reporting import (
    build_json_report,
    render_html_report,
    render_markdown_memo,
    resolve_generated_utc,
)
from .safety import SIMULATION_LABEL, ThermalSafetyError, dumps_strict_json
from .scenarios import run_scenario_suite
from .telemetry import (
    BUNDLED_SNAPSHOT_PATH,
    extract_real_telemetry_from_disk,
    load_bundled_telemetry,
    save_telemetry_snapshot,
)


def _load_host_aliases(path: str | None) -> dict[str, str] | None:
    """Load the optional raw-name -> pseudonym JSON object used during extraction."""
    if path is None:
        return None
    doc = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or not all(isinstance(v, str) for v in doc.values()):
        raise ThermalSafetyError("--host-alias-json must be a JSON object of string values")
    return doc


def _cmd_extract(args: argparse.Namespace) -> int:
    dataset = extract_real_telemetry_from_disk(
        receipts_dir=pathlib.Path(args.receipts_dir),
        power_dir=pathlib.Path(args.power_dir),
        envelope_json=pathlib.Path(args.envelope_json),
        host_aliases=_load_host_aliases(args.host_alias_json),
    )
    out = pathlib.Path(args.output)
    save_telemetry_snapshot(dataset, out)
    print(
        f"[extract] wrote {out} | calibration_obs={dataset.total_calibration_obs} "
        f"holdout_obs={dataset.total_holdout_obs} gaps={len(dataset.missing_telemetry_gaps)}"
    )
    return 0


def _cmd_report(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if args.from_disk:
        if not (args.receipts_dir and args.power_dir and args.envelope_json):
            parser.error("--from-disk requires --receipts-dir, --power-dir, and --envelope-json.")
        dataset = extract_real_telemetry_from_disk(
            receipts_dir=pathlib.Path(args.receipts_dir),
            power_dir=pathlib.Path(args.power_dir),
            envelope_json=pathlib.Path(args.envelope_json),
            host_aliases=_load_host_aliases(args.host_alias_json),
        )
    else:
        snap_path = pathlib.Path(args.snapshot) if args.snapshot else BUNDLED_SNAPSHOT_PATH
        dataset = load_bundled_telemetry(snap_path)

    cal = run_full_calibration_and_lono_cv(dataset, dt_opt=args.dt_opt, dt_eval=args.dt_eval)
    scenarios, t85 = run_scenario_suite(cal.two_node_params, dataset)

    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gen_utc = resolve_generated_utc(args.generated_utc)
    json_doc = build_json_report(dataset, cal, scenarios, t85, generated_utc=gen_utc)
    json_path = out_dir / "thermal_twin_report.json"
    md_path = out_dir / "THERMAL_TWIN_MEMO.md"
    html_path = out_dir / "thermal_twin_report.html"

    json_path.write_text(dumps_strict_json(json_doc), encoding="utf-8")
    md_path.write_text(render_markdown_memo(dataset, cal, scenarios, t85), encoding="utf-8")
    html_path.write_text(
        render_html_report(dataset, cal, scenarios, t85, generated_utc=gen_utc),
        encoding="utf-8",
    )

    m2 = cal.two_node.lono_overall_metrics
    m1 = cal.one_node.lono_overall_metrics
    print(
        f"[report] {SIMULATION_LABEL} | "
        f"2-node LONO RMSE={m2.rmse_c:.3f}C (1-node={m1.rmse_c:.3f}C, "
        f"-{cal.lono_rmse_reduction_pct:.1f}%) | "
        f"MAE={m2.mae_c:.3f}C | max={m2.max_abs_error_c:.2f}C | "
        f"PI95=±{m2.pi95_symmetric_halfwidth_c:.2f}C"
    )
    print(f"  JSON: {json_path}")
    print(f"  MEMO: {md_path}")
    print(f"  HTML: {html_path}")
    return 0


def _cmd_cadence_sim(args: argparse.Namespace) -> int:
    report = compare_60s_vs_120s_cadence(
        duration_s=args.duration_s,
        dt_s=args.dt_s,
        slow_poll_duration_s=args.slow_poll_s,
        nominal_poll_duration_s=args.nominal_poll_s,
    )
    if args.duration_s >= 30.0:
        overload = report.cadence_60s_overload_85c_control
        if not overload.breached_85c or overload.abort_reason != "THERMAL_85C_ABORT":
            raise ThermalSafetyError(
                "Overload 85.0 C negative control failed to abort "
                f"(breached_85c={overload.breached_85c}, abort_reason={overload.abort_reason!r}); "
                "refusing to emit fail-open simulation output"
            )
    payload = dumps_strict_json(report.to_dict())
    if args.output:
        out_path = pathlib.Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload, encoding="utf-8")
        print(
            f"[cadence-sim] {SIMULATION_LABEL} | wrote {out_path} | "
            f"60s peak_age={report.cadence_60s_back_to_back_68s.peak_telemetry_age_s:.1f}s "
            f"(abort={report.cadence_60s_back_to_back_68s.abort_reason}) vs "
            f"120s peak_age={report.cadence_120s_back_to_back_68s.peak_telemetry_age_s:.1f}s "
            f"(abort={report.cadence_120s_back_to_back_68s.abort_reason})"
        )
    else:
        print(payload, end="")
    return 0


def _cmd_admission_sim(args: argparse.Namespace) -> int:
    config = AdmissionGuardConfig(safety_margin_c=args.safety_margin_c, horizon_s=args.horizon_s)
    payload = dumps_strict_json(
        simulate_progressive_recovery(cycles=args.cycles, tick_s=args.tick_s, config=config)
    )
    if args.output:
        out_path = pathlib.Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload, encoding="utf-8")
        print(f"[admission-sim] {SIMULATION_LABEL} | wrote {out_path}")
    else:
        print(payload, end="")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qbm-thermal-twin",
        description=(
            "Pure-stdlib QBM1250 Lumped-Capacitance RC Thermal Digital Twin "
            "(strictly offline simulation; no live clearance)."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ext = sub.add_parser(
        "extract",
        help="Read-only extract real Boylenet QBM1250 telemetry snapshot from on-disk receipts.",
    )
    p_ext.add_argument(
        "--receipts-dir",
        required=True,
        help="Directory containing campaign receipt subdirectories (read-only).",
    )
    p_ext.add_argument(
        "--power-dir",
        required=True,
        help="Directory containing power_telemetry.jsonl* logs (read-only).",
    )
    p_ext.add_argument(
        "--envelope-json",
        required=True,
        help="Path to operating_envelope_v1.json receipt (read-only).",
    )
    p_ext.add_argument(
        "--host-alias-json",
        default=None,
        help="JSON object mapping raw host/inlet names to qbm-NN / inlet-NN (keep private).",
    )
    p_ext.add_argument(
        "--output",
        default=str(BUNDLED_SNAPSHOT_PATH),
        help="Destination path for extracted JSON telemetry snapshot.",
    )
    p_ext.set_defaults(func=_cmd_extract)

    p_rep = sub.add_parser(
        "report",
        help="Run calibration, 8-fold LONO CV, scenario suite, and generate JSON/MD/HTML reports.",
    )
    p_rep.add_argument(
        "--output-dir",
        default=".",
        help="Directory for thermal_twin_report.{json,html} and THERMAL_TWIN_MEMO.md.",
    )
    p_rep.add_argument(
        "--snapshot",
        default=None,
        help="Optional telemetry snapshot JSON path (defaults to bundled immutable snapshot).",
    )
    p_rep.add_argument(
        "--from-disk",
        action="store_true",
        help=(
            "Read directly from local receipts/logs "
            "(requires --receipts-dir, --power-dir, and --envelope-json)."
        ),
    )
    p_rep.add_argument("--receipts-dir", default=None, help="Receipt directory for --from-disk.")
    p_rep.add_argument("--power-dir", default=None, help="Power log directory for --from-disk.")
    p_rep.add_argument(
        "--envelope-json", default=None, help="operating_envelope_v1.json path for --from-disk."
    )
    p_rep.add_argument(
        "--host-alias-json", default=None, help="Private raw-name mapping for --from-disk."
    )
    p_rep.add_argument(
        "--dt-opt",
        type=float,
        default=2.0,
        help="RK4 time step [s] during Nelder-Mead/coordinate-descent optimization (default 2.0).",
    )
    p_rep.add_argument(
        "--dt-eval",
        type=float,
        default=1.0,
        help="RK4 time step [s] during final prediction/LONO evaluation (default 1.0).",
    )
    p_rep.add_argument(
        "--generated-utc",
        default=None,
        help=(
            "Deterministic UTC timestamp (YYYY-MM-DDTHH:MM:SSZ) for JSON/HTML reports; "
            "falls back to SOURCE_DATE_EPOCH when unset."
        ),
    )
    p_rep.set_defaults(func=_cmd_report)

    p_cad = sub.add_parser(
        "cadence-sim",
        help=(
            "Run the offline 60 s vs 120 s telemetry cadence and progressive concurrency "
            "(24 -> 28 -> 32) thermal hysteresis comparison suite."
        ),
    )
    p_cad.add_argument(
        "--output",
        default=None,
        help="Optional output path for strict JSON summary (prints to stdout if omitted).",
    )
    p_cad.add_argument(
        "--duration-s",
        type=float,
        default=900.0,
        help="Baseline simulation horizon [s] (default 900.0).",
    )
    p_cad.add_argument(
        "--dt-s",
        type=float,
        default=1.0,
        help="RK4 integration time step [s] (default 1.0).",
    )
    p_cad.add_argument(
        "--slow-poll-s",
        type=float,
        default=68.0,
        help="Injected back-to-back slow-poll timeout duration [s] (default 68.0).",
    )
    p_cad.add_argument(
        "--nominal-poll-s",
        type=float,
        default=4.0,
        help="Healthy telemetry poll latency [s] (default 4.0).",
    )
    p_cad.set_defaults(func=_cmd_cadence_sim)

    p_adm = sub.add_parser(
        "admission-sim",
        help="Run the offline predictive admission and progressive recovery demo (strict JSON).",
    )
    p_adm.add_argument("--output", default=None, help="Output JSON path (default: stdout).")
    p_adm.add_argument("--cycles", type=int, default=20, help="Planning cycles (default 20).")
    p_adm.add_argument(
        "--tick-s", type=float, default=60.0, help="Seconds between cycles (default 60.0)."
    )
    p_adm.add_argument(
        "--horizon-s", type=float, default=300.0, help="Prediction horizon [s] (default 300.0)."
    )
    p_adm.add_argument(
        "--safety-margin-c",
        type=float,
        default=5.0,
        help="Margin below the immutable 85 C ceiling (default 5.0).",
    )
    p_adm.set_defaults(func=_cmd_admission_sim)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "report":
        return _cmd_report(args, parser)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
