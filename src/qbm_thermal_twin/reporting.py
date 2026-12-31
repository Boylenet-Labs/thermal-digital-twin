"""Report generators: strict JSON, Markdown engineering memo, and zero-network pure-SVG HTML.

Every simulated value in every output format is explicitly labeled
``SIMULATED_OFFLINE_NO_LIVE_CLEARANCE`` and separated from measured telemetry.
"""

from __future__ import annotations

import datetime as dt
import html
import math
import os
import re
from typing import Any

from .calibration import FullCalibrationSuite
from .safety import (
    ELECTRICAL_CLEARANCE_STATUS,
    HARD_STOP_CEILING_C,
    LIVE_MUTATIONS,
    SIMULATION_LABEL,
    ThermalSafetyError,
)
from .scenarios import ScenarioResult, TimeTo85Point
from .telemetry import QbmTelemetryDataset

_UTC_STAMP_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$", re.ASCII)


def resolve_generated_utc(generated_utc: str | None = None) -> str:
    """Resolve deterministic report timestamp from explicit value or ``SOURCE_DATE_EPOCH``.

    Rejects malformed timestamps or invalid ``SOURCE_DATE_EPOCH`` values fail-closed.
    """
    if generated_utc is not None:
        if not _UTC_STAMP_RE.fullmatch(generated_utc):
            raise ThermalSafetyError(
                f"generated_utc must match YYYY-MM-DDTHH:MM:SSZ, got {generated_utc!r}"
            )
        try:
            dt.datetime.strptime(generated_utc, "%Y-%m-%dT%H:%M:%SZ")
        except ValueError as exc:
            raise ThermalSafetyError(
                f"generated_utc is not a valid UTC timestamp: {generated_utc!r}"
            ) from exc
        return generated_utc

    if "SOURCE_DATE_EPOCH" in os.environ:
        env_epoch = os.environ["SOURCE_DATE_EPOCH"]
        raw_epoch = env_epoch.strip()
        if not (raw_epoch.isascii() and raw_epoch.isdigit()):
            raise ThermalSafetyError(
                f"SOURCE_DATE_EPOCH must be a non-negative integer, got {env_epoch!r}"
            )
        try:
            parsed = dt.datetime.fromtimestamp(int(raw_epoch), tz=dt.UTC)
        except (OverflowError, OSError, ValueError) as exc:
            raise ThermalSafetyError(f"SOURCE_DATE_EPOCH out of range: {raw_epoch!r}") from exc
        return parsed.strftime("%Y-%m-%dT%H:%M:%SZ")

    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _esc(text: Any) -> str:
    return html.escape(str(text), quote=True)


def build_json_report(
    dataset: QbmTelemetryDataset,
    calibration: FullCalibrationSuite,
    scenarios: tuple[ScenarioResult, ...],
    time_to_85: tuple[TimeTo85Point, ...],
    *,
    generated_utc: str | None = None,
) -> dict[str, Any]:
    """Assemble the complete strict-JSON engineering report."""
    p2 = calibration.two_node_params
    rpm_characterization = []
    for rpm in (1680.0, 3200.0, 4500.0, 5600.0):
        tau_fast, tau_slow = p2.time_constants_s(rpm)
        td_idle, tc_idle = p2.steady_state_temps(11.5, rpm, 25.0)
        td_45, _ = p2.steady_state_temps(45.0, rpm, 25.0)
        rpm_characterization.append(
            {
                "rpm": rpm,
                "r_da_k_per_w": round(p2.r_da(rpm), 4),
                "r_ca_k_per_w": round(p2.r_ca(rpm), 4),
                "r_steady_state_k_per_w": round(p2.r_steady_state(rpm), 4),
                "r_fast_transient_k_per_w": round(p2.r_fast_transient(rpm), 4),
                "tau_fast_s": round(tau_fast, 2),
                "tau_slow_s": round(tau_slow, 2),
                "idle_11_5w_25c_t_die_c": round(td_idle, 2),
                "idle_11_5w_25c_t_ch_c": round(tc_idle, 2),
                "sustained_45w_25c_t_die_ss_c": round(td_45, 2),
                "rpm_regime_basis": (
                    "MEASURED_REGIME" if rpm in (1680.0, 5600.0) else "POWER_LAW_INTERPOLATED"
                ),
                "simulation_provenance": SIMULATION_LABEL,
                "live_clearance_granted": False,
            }
        )

    return {
        "schema": "boylenet.qbm1250.thermal_digital_twin_report.v1",
        "generated_utc": resolve_generated_utc(generated_utc),
        "simulation_provenance": SIMULATION_LABEL,
        "live_clearance_granted": False,
        "electrical_clearance_status": ELECTRICAL_CLEARANCE_STATUS,
        "hard_stop_ceiling_c": HARD_STOP_CEILING_C,
        "live_mutations": LIVE_MUTATIONS,
        "non_clearance_notice": (
            "STRICTLY OFFLINE SIMULATION. Every simulated temperature, trajectory, and "
            "time-to-85 C estimate is labeled SIMULATED_OFFLINE_NO_LIVE_CLEARANCE and "
            "NEVER grants live electrical or thermal operating clearance."
        ),
        "measured_telemetry_summary": {
            "telemetry_schema": dataset.schema,
            "extracted_utc": dataset.extracted_utc,
            "calibration_episodes_count": len(dataset.calibration_episodes),
            "calibration_observations_count": dataset.total_calibration_obs,
            "external_holdout_observations_count": dataset.total_holdout_obs,
            "source_provenance": dataset.source_provenance,
            "q74_trip_summary": dataset.q74_trip_summary,
            "q74_trip_hosts": [
                {
                    "host": h.host,
                    "rpm_post_phase2": h.rpm_post_phase2,
                    "rpm_during_burst": h.rpm_during_burst,
                    "rpm_during_burst_status": h.rpm_during_burst_status,
                    "t_idle_0331z_c": h.t_idle_0331z_c,
                    "t_pre_052149z_c": h.t_pre_052149z_c,
                    "t_pre_052149z_status": h.t_pre_052149z_status,
                    "t_hb_052159z_c": h.t_hb_052159z_c,
                    "t_breach_052215z_c": h.t_breach_052215z_c,
                    "t_breach_052215z_status": h.t_breach_052215z_status,
                    "breached_85c": h.breached_85c,
                    "p_pkg_052149z_w": h.p_pkg_052149z_w,
                    "p_pkg_052201z_w": h.p_pkg_052201z_w,
                    "p_pkg_052213z_w": h.p_pkg_052213z_w,
                    "p_pkg_052225z_w": h.p_pkg_052225z_w,
                }
                for h in dataset.q74_trip_hosts
            ],
            "missing_telemetry_gaps": [
                {
                    "gap_id": g.gap_id,
                    "signal": g.signal,
                    "status": g.status,
                    "impact": g.impact,
                    "handling_in_twin": g.handling_in_twin,
                }
                for g in dataset.missing_telemetry_gaps
            ],
        },
        "calibration_and_lono_cv": calibration.to_dict(),
        "calibrated_rpm_characterization": rpm_characterization,
        "simulated_scenarios": {
            "simulation_provenance": SIMULATION_LABEL,
            "live_clearance_granted": False,
            "hard_stop_ceiling_c": HARD_STOP_CEILING_C,
            "scenarios": [s.to_full_dict() for s in scenarios],
        },
        "simulated_time_to_85c_map": {
            "simulation_provenance": SIMULATION_LABEL,
            "live_clearance_granted": False,
            "hard_stop_ceiling_c": HARD_STOP_CEILING_C,
            "horizon_s": time_to_85[0].horizon_s if time_to_85 else 1800.0,
            "integration_note": (
                "Each sweep point records first_85c_crossing_s (time_to_85c_s) upon first "
                "reaching HARD_STOP_CEILING_C (85.0 C) and continues unmitigated RK4 "
                "integration through the full horizon_s so unmitigated_horizon_peak_c "
                "(peak_t_die_within_horizon_c) reports the true full-horizon unmitigated peak. "
                "HARD_STOP_CEILING_C = 85.0 C remains immutable."
            ),
            "points": [pt.to_dict() for pt in time_to_85],
        },
    }


def render_markdown_memo(
    dataset: QbmTelemetryDataset,
    calibration: FullCalibrationSuite,
    scenarios: tuple[ScenarioResult, ...],
    time_to_85: tuple[TimeTo85Point, ...],
) -> str:
    """Render the complete engineering memo in Markdown."""
    p2 = calibration.two_node_params
    m1_lono = calibration.one_node.lono_overall_metrics
    m2_full = calibration.two_node.full_fit_metrics
    m2_lono = calibration.two_node.lono_overall_metrics
    m2_ext = calibration.two_node.external_holdout_metrics
    m1_ext = calibration.one_node.external_holdout_metrics
    pi_hw = m2_lono.pi95_symmetric_halfwidth_c
    t_idle_5600, _ = p2.steady_state_temps(11.5, 5600.0, 25.0)
    t_idle_1680, _ = p2.steady_state_temps(11.5, 1680.0, 25.0)
    soak_delta_c = t_idle_1680 - t_idle_5600
    headroom_5600_c = HARD_STOP_CEILING_C - t_idle_5600
    soak_headroom_pct = (soak_delta_c / headroom_5600_c) * 100.0 if headroom_5600_c > 0 else 0.0
    holdout_note = (
        f" (`{m2_ext.rmse_c:.3f} °C` 2-node vs `{m1_ext.rmse_c:.3f} °C` 1-node; "
        "note `qbm-01` is also in the calibration set, so this holdout is not host-unseen)"
        if (m2_ext is not None and m1_ext is not None)
        else ""
    )

    lines: list[str] = [
        "# Proposal F2 — QBM1250 Lumped-Capacitance RC Thermal Digital Twin (Engineering Memo)",
        "",
        f"> **NON-CLEARANCE CLASSIFICATION:** `{SIMULATION_LABEL}`  ",
        f"> **Live Mutations:** `{LIVE_MUTATIONS}` | **Electrical Clearance:** "
        f"`{ELECTRICAL_CLEARANCE_STATUS}` | **Immutable Hardware Ceiling:** "
        f"`{HARD_STOP_CEILING_C:.1f} °C` (NEVER weakened)  ",
        "> **Strictly Offline Simulation:** Every simulated temperature, trajectory, and "
        "time-to-85 °C projection below is offline-modeled and NEVER grants live thermal or "
        "electrical clearance.",
        "",
        "---",
        "",
        "## 1. Executive Summary",
        "",
        "On `2026-12-25T05:22:32Z`, the Boylenet thermal guard (`thermal-guard.service`) "
        "executed an automatic emergency thermal recontainment across all 8 Dell QBM1250 "
        "bare-metal hosts "
        "(`48 -> 0` runners, `kill_internal_s = 15.045 s`, `clean_f1_zero = True`) after a "
        "16-shard CI burst was dispatched (`C=16`, 2 slots/host) under "
        "`FanCtrlOvrd=Disabled` (`pwm1=128`, BIOS idle `~1,680 RPM`). Three hosts simultaneously "
        "breached the `85.0 °C` hard ceiling: **`qbm-05` (`90.0 °C`)**, **`qbm-06` "
        "(`86.0 °C`)**, and **`qbm-04` (`85.0 °C`)**.",
        "",
        "This pure-Python-stdlib thermal digital twin calibrates a **2-node lumped-capacitance RC "
        "network (CPU die + chassis heat-soak)** against **`267` real measured QBM1250 temperature "
        "observations** paired with 12-second RAPL package power telemetry across all 8 physical "
        "hosts and both measured fan regimes (`~5,600 RPM` and `~1,680 RPM`), validated via strict "
        "**8-fold Leave-One-Node-Out (LONO) cross-validation** and an additional external holdout "
        "on the 17.6-minute `F1` (`C=1`) soak (`n = 63` observations on `qbm-01`, which also "
        "appears in calibration):",
        "",
        f"- **2-Node LONO Cross-Validation (`n = {m2_lono.n_obs}` unseen-host points):** "
        f"RMSE = **`{m2_lono.rmse_c:.3f} °C`**, MAE = **`{m2_lono.mae_c:.3f} °C`**, "
        f"Max Abs Error = **`{m2_lono.max_abs_error_c:.2f} °C`**, "
        f"95% Empirical PI = **`[{m2_lono.pi95_empirical_low_c:+.2f}, "
        f"{m2_lono.pi95_empirical_high_c:+.2f}] °C`** "
        f"(symmetric 95% abs bound **`±{pi_hw:.2f} °C`**).",
        f"- **2-Node vs 1-Node LONO Comparison:** Adding the chassis heat-soak node (`C_ch = "
        f"{p2.c_ch:.1f} J/K`) cuts 8-fold LONO RMSE by "
        f"**`{calibration.lono_rmse_reduction_pct:.1f}%`** "
        f"(`{m1_lono.rmse_c:.3f} °C` 1-node -> `{m2_lono.rmse_c:.3f} °C` 2-node), consistent with "
        "two distinct thermal time scales: a fast die "
        f"transient (`tau_fast ≈ {p2.time_constants_s(1680.0)[0]:.1f} s`) riding atop a slow "
        f"chassis heat-soak (`tau_slow ≈ {p2.time_constants_s(1680.0)[1]:.0f} s`). "
        "On the single-host `F1` (`C=1`) holdout, 1-node RMSE is lower than 2-node"
        f"{holdout_note}.",
        "- **Heat-Soak Hypothesis Assessment (`05:22:32Z` Trip):** Measured settled idle "
        "temperatures at `03:31Z` (`~1,680 RPM`) were `58-62 °C` compared with `48-52 °C` "
        "pre-Phase2 across the 7 `pwm1=255` (`~5,600 RPM`) hosts. In the calibrated 2-node RC "
        f"model, steady-state `11.5 W, 25 °C` idle rises by **`+{soak_delta_c:.1f} °C`** "
        f"(`{t_idle_5600:.1f} °C` -> `{t_idle_1680:.1f} °C`), which is quantitatively consistent "
        "with the hypothesis that elevated pre-burst heat-soak left reduced headroom before the "
        "`70-80 W` simultaneous 2-slot RAPL burst pushed `qbm-05`, `qbm-06`, and `qbm-04` "
        "over `85.0 °C` in `< 25 s`. Because live burst fan RPM (`MT-01`) and physical chassis "
        "temperature (`MT-04`) were unmeasured, this model fit supports — rather than directly "
        "proves — that mechanism.",
        "",
        "---",
        "",
        "## 2. Real Measured Telemetry & `05:22:32Z` Forensic Evidence (Read-Only)",
        "",
        "### 2.1 Measured `05:21:49Z`-`05:22:32Z` Thermal Trip Evidence",
        "*(All values below are **MEASURED** from on-disk receipts & `power_telemetry.jsonl`; "
        "unavailable points are marked `UNMEASURED`.)*",
        "*Host (`qbm-NN`) and inlet-sensor (`inlet-NN`) identifiers are pseudonyms.*",
        "",
        "| Host | Phase2 Post RPM (`pwm1=128`) | Burst RPM | Settled Idle `03:31Z` | "
        "Pre `05:21:49Z` Temp | Heartbeat `05:21:59Z` | Breach `~05:22:15Z` | "
        "`P_pkg` `21:49` -> `22:01` -> `22:13` -> `22:25Z` (W) |",
        "|---|---:|---|---:|---|---:|---|---:|",
    ]
    for h in dataset.q74_trip_hosts:
        b_str = (
            f"**{h.t_breach_052215z_c:.1f} °C (BREACH)**"
            if h.t_breach_052215z_c is not None
            else "`UNMEASURED (<85.0 °C)`"
        )
        lines.append(
            f"| `{h.host}` | `{h.rpm_post_phase2:.0f}` | `UNMEASURED` | "
            f"`{h.t_idle_0331z_c:.1f} °C` | `UNMEASURED` | `{h.t_hb_052159z_c:.1f} °C` | "
            f"{b_str} | `{h.p_pkg_052149z_w:.1f} -> {h.p_pkg_052201z_w:.1f} -> "
            f"{h.p_pkg_052213z_w:.1f} -> {h.p_pkg_052225z_w:.1f}` |"
        )

    lines.extend(
        [
            "",
            f"- **Aggregate QBM8 RAPL Burst:** Package power jumped from "
            f"`{dataset.q74_trip_summary['qbm8_pkg_sum_052149z_w']:.1f} W` (`05:21:49Z`) -> "
            f"`{dataset.q74_trip_summary['qbm8_pkg_sum_052201z_w']:.1f} W` (`05:22:01Z`) -> "
            f"**`{dataset.q74_trip_summary['qbm8_pkg_sum_052213z_w']:.1f} W`** (`05:22:13Z` peak; "
            f"PSYS `{dataset.q74_trip_summary['qbm8_psys_sum_052213z_w']:.1f} W`).",
            f"- **Ambient Proxy (`05:21:59Z`):** Valid rack-inlet probes (`inlet-02=23 °C`, "
            f"`inlet-03=25 °C`, `inlet-04=26 °C`) mean = **`"
            f"{dataset.q74_trip_summary['valid_inlet_proxy_052159z_c']:.2f} °C`** "
            "(`inlet-01=-3.0 °C` faulty probe quarantined).",
            "",
            "### 2.2 Explicit Missing / Unmeasured Telemetry Inventory",
            "",
            "| Gap ID | Signal | Status | Impact & Handling in Twin |",
            "|---|---|---|---|",
        ]
    )
    for g in dataset.missing_telemetry_gaps:
        lines.append(
            f"| `{g.gap_id}` | {g.signal} | `{g.status}` | {g.impact} {g.handling_in_twin} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Lumped-Capacitance RC Thermal Model & Calibrated QBM1250 Parameters",
            "",
            "### 3.1 Governing ODEs (RK4 Pure-Stdlib Integrator)",
            "$$C_{\\text{die}} \\frac{dT_{\\text{die}}}{dt} = P_{\\text{pkg}}(t) "
            "- \\frac{T_{\\text{die}} - T_{\\text{ch}}}{R_{\\text{dc}}} "
            "- \\frac{T_{\\text{die}} - T_{\\text{amb}}}{R_{\\text{da}}(\\text{RPM})}$$",
            "$$C_{\\text{ch}} \\frac{dT_{\\text{ch}}}{dt} = "
            "\\frac{T_{\\text{die}} - T_{\\text{ch}}}{R_{\\text{dc}}} "
            "- \\frac{T_{\\text{ch}} - T_{\\text{amb}}}{R_{\\text{ca}}(\\text{RPM})}$$",
            "$$R_{\\text{th}}(\\text{RPM}) = R_{\\infty} + R_0 \\cdot "
            "\\left(\\frac{\\text{RPM}_{\\text{ref}}}{\\max(\\text{RPM}, "
            "\\text{RPM}_{\\min})}\\right)^{\\alpha}, \\quad "
            "\\text{RPM}_{\\text{ref}}=5600, \\; \\text{RPM}_{\\min}=600$$",
            "",
            "### 3.2 Full-Dataset Calibrated 2-Node Parameters (Nelder-Mead + Coordinate Descent)",
            "",
            "| Parameter | Value | Physical Interpretation |",
            "|---|---:|---|",
            f"| `C_die` | `{p2.c_die:.4f} J/K` | CPU silicon die + IHS + TIM + coldplate mass |",
            f"| `C_ch` | `{p2.c_ch:.2f} J/K` | "
            "Unobserved latent slow-node capacitance (chassis/heatsink heat-soak; `MT-04`) |",
            f"| `R_dc` | `{p2.r_dc:.4f} K/W` | Die-to-heatsink/chassis conductive resistance |",
            f"| `R_da_inf` / `R_da_0` | `{p2.r_da_inf:.4f}` / `{p2.r_da_0:.4f} K/W` | "
            "Direct die-to-ambient bypass resistance asymptote & fan-sensitive term |",
            f"| `R_ca_inf` / `R_ca_0` | `{p2.r_ca_inf:.4f}` / `{p2.r_ca_0:.4f} K/W` | "
            "Chassis/heatsink-to-ambient convection asymptote & fan-sensitive term |",
            f"| `alpha` | `{p2.alpha:.4f}` | Forced-convection fan airflow exponent |",
            "",
            "> **Parameter Identifiability Note:** With only two measured fan-speed regimes "
            "(`~1,680` and `~5,600 RPM`), individual split parameters are weakly identified: "
            f"`R_ca_inf` (`{p2.r_ca_inf:.3f} K/W`) lies near its `10.0 K/W` optimization bound, "
            "and alternative optimizer starts trade off `alpha` against `R_da_0`/`R_ca_0` at "
            "nearly identical RMSE. Treat effective total resistance `R_ss(RPM)` and time "
            "constants below — rather than individual split terms — as the robust model outputs.",
            "",
            "### 3.3 Effective Thermal Resistance & Time Constants vs Fan Speed "
            f"(`{SIMULATION_LABEL}`)",
            "",
            "| Fan RPM | Basis | `R_da` (K/W) | `R_ca` (K/W) | `R_ss` (K/W) | `R_fast` (K/W) | "
            "`tau_fast` (s) | `tau_slow` (s) | Idle `T_die` @ `11.5 W, 25 °C` (`SIMULATED`) |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for rpm in (1680.0, 3200.0, 4500.0, 5600.0):
        basis = "MEASURED_REGIME" if rpm in (1680.0, 5600.0) else "POWER_LAW_INTERPOLATED"
        tf, ts = p2.time_constants_s(rpm)
        td_i, _ = p2.steady_state_temps(11.5, rpm, 25.0)
        lines.append(
            f"| `{rpm:.0f}` | `{basis}` | `{p2.r_da(rpm):.3f}` | `{p2.r_ca(rpm):.3f}` | "
            f"`{p2.r_steady_state(rpm):.3f}` | `{p2.r_fast_transient(rpm):.3f}` | "
            f"`{tf:.2f}` | `{ts:.0f}` | `{td_i:.1f} °C` |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Leave-One-Node-Out (LONO) Cross-Validation Results",
            "",
            "### 4.1 1-Node vs 2-Node Overall Comparison (`n = 267` Real Observations, 8 Nodes)",
            "",
            "| Model | Full-Fit RMSE | **LONO RMSE** | LONO MAE | LONO Max Abs | LONO Bias | "
            "LONO 95% Empirical PI | LONO ±95% Abs Bound | External `F1` Holdout (`n=63`) |",
            "|---|---:|---:|---:|---:|---:|---|---:|---:|",
            f"| **1-Node RC** | `{calibration.one_node.full_fit_metrics.rmse_c:.3f} °C` | "
            f"`{m1_lono.rmse_c:.3f} °C` | `{m1_lono.mae_c:.3f} °C` | "
            f"`{m1_lono.max_abs_error_c:.2f} °C` | `{m1_lono.bias_c:+.2f} °C` | "
            f"`[{m1_lono.pi95_empirical_low_c:+.2f}, {m1_lono.pi95_empirical_high_c:+.2f}] °C` | "
            f"`±{m1_lono.pi95_symmetric_halfwidth_c:.2f} °C` | "
            f"`{calibration.one_node.external_holdout_metrics.rmse_c:.3f} °C` |"
            if calibration.one_node.external_holdout_metrics
            else "",
            f"| **2-Node RC (Die + Chassis)** | **`{m2_full.rmse_c:.3f} °C`** | "
            f"**`{m2_lono.rmse_c:.3f} °C`** | **`{m2_lono.mae_c:.3f} °C`** | "
            f"**`{m2_lono.max_abs_error_c:.2f} °C`** | `{m2_lono.bias_c:+.2f} °C` | "
            f"**`[{m2_lono.pi95_empirical_low_c:+.2f}, "
            f"{m2_lono.pi95_empirical_high_c:+.2f}] °C`** | "
            f"**`±{m2_lono.pi95_symmetric_halfwidth_c:.2f} °C`** | "
            f"`{m2_ext.rmse_c:.3f} °C` |"
            if m2_ext
            else "",
            "",
            "> **Holdout Note:** The `F1` (`n=63`) soak uses `qbm-01`, which also appears in the "
            "calibration set, so it is not host-unseen. On that `C=1` soak, the 1-node model has "
            "lower RMSE than the 2-node model; the 2-node improvement is established on the "
            "8-host, two-regime LONO CV (`n=267`).",
            "",
            "### 4.2 Per-Held-Out-Node 2-Node LONO Breakdown (Fold-Local Imputation)",
            "",
            "| Held-Out Host | Test `n` | Train-Fold `5600-RPM` Mean | LONO RMSE | LONO MAE | "
            "Max Abs Error | Bias | 95% Sym. Bound |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for fold in calibration.two_node.lono_folds:
        fm = fold.metrics
        fold_rpm_5600 = fold.fold_imputed_rpm_by_regime.get("5600_rpm_campaign")
        rpm_col = f"`{fold_rpm_5600:.2f}`" if fold_rpm_5600 is not None else "`N/A`"
        lines.append(
            f"| `{fold.held_out_host}` | `{fold.n_test_obs}` | {rpm_col} | "
            f"`{fm.rmse_c:.3f} °C` | `{fm.mae_c:.3f} °C` | `{fm.max_abs_error_c:.2f} °C` | "
            f"`{fm.bias_c:+.2f} °C` | `±{fm.pi95_symmetric_halfwidth_c:.2f} °C` |"
        )

    lines.extend(
        [
            "",
            "> **Zero-Leakage Preprocessing Note:** `qbm-05`'s unmeasured pre-Phase2 "
            "`5,600 RPM` tach reading (`MT-06`) is stored as `null` in the dataset and imputed "
            "strictly inside each LONO training fold from measured training-fold hosts only "
            "(never using the held-out host's RPM).",
            "",
            "### 4.3 Out-of-Sample 2-Node LONO Accuracy by Campaign Sub-Run",
            "",
            "| Sub-Run | `n` | LONO RMSE | LONO MAE | Max Abs Error | Bias |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for sub, sm in calibration.two_node.lono_by_sub_run.items():
        lines.append(
            f"| `{sub}` | `{sm.n_obs}` | `{sm.rmse_c:.3f} °C` | `{sm.mae_c:.3f} °C` | "
            f"`{sm.max_abs_error_c:.2f} °C` | `{sm.bias_c:+.2f} °C` |"
        )

    lines.extend(
        [
            "",
            "> **Residual Error Sources & Measurement Aliasing Note:** `power_telemetry.jsonl` "
            "averages RAPL package energy over 12-second intervals while "
            "`/sys/class/thermal/thermal_zone*/temp` is an instantaneous point read. During "
            "bursty CI shards, this interval-vs-point sampling mismatch — together with "
            "unmodeled host-to-host TIM/airflow variance, proxied rack-inlet ambient (`MT-04`), "
            "unmeasured burst fan RPM (`MT-01`), and lumped 2-node structural approximation — "
            f"likely contributes to the observed `{m2_lono.rmse_c:.3f} °C` 8-fold LONO RMSE. "
            "Because sub-second RAPL power was not logged (`MT-05`), any aliasing floor cannot "
            "be independently validated or decomposed from model error using this dataset.",
            "",
            "---",
            "",
            f"## 5. Offline Scenario Comparisons (`{SIMULATION_LABEL}`)",
            "",
            f"> **ALL VALUES IN THIS SECTION ARE `{SIMULATION_LABEL}` "
            "(`live_clearance_granted=False`).**  ",
            "> Immutable ceiling: `hard_stop_ceiling_c = 85.0 °C` across every scenario.",
            "",
            "| Scenario | Concurrency | Fan Policy | Stagger | Pred. Gate | Init `T_die` | "
            "**Peak `T_die`** | Peak `T_ch` | Peak RPM | Breach `>=85°C`? | `t_85` (s) | "
            "Headroom to `85°C` | Provenance |",
            "|---|---|---|---:|---|---:|---:|---:|---:|---|---:|---:|---|",
        ]
    )
    for s in scenarios:
        t85_str = f"`{s.time_to_85c_s:.1f} s`" if s.time_to_85c_s is not None else "`NONE`"
        if s.breached_85c:
            breach_str = "**YES (BREACH)**"
        elif s.headroom_to_85c_c < pi_hw:
            breach_str = f"No (within ±{pi_hw:.1f}°C PI)"
        else:
            breach_str = "No (simulated)"
        gate_str = "75/82/85°C" if s.use_predictive_gate else "Off"
        lines.append(
            f"| {s.label} | `{s.concurrency}` | `{s.fan_mode}` | `+{s.stagger_s:.0f}s` | "
            f"`{gate_str}` | `{s.t_die_init_c:.1f} °C` | **`{s.peak_t_die_c:.1f} °C`** | "
            f"`{s.peak_t_ch_c:.1f} °C` | `{s.peak_rpm:.0f}` | {breach_str} | {t85_str} | "
            f"`{s.headroom_to_85c_c:+.1f} °C` | `{s.simulation_provenance}` |"
        )

    lines.extend(
        [
            "",
            "> **Predictive Gate Modeling Caveat:** Gated scenarios scale instantaneous dynamic "
            "power (`0.65x` admit cap / `0.35x` throttle) without extending total job duration; "
            "therefore they drop work relative to ungated runs and overstate fixed-work thermal "
            "headroom. Rows marked `within ±"
            f"{pi_hw:.1f}°C PI` have simulated headroom smaller than the 2-node 95% empirical "
            "LONO error bound.",
            "",
            f"## 6. Simulated Time-to-85 °C Parametric Envelope (`{SIMULATION_LABEL}`)",
            "",
            "Constant sustained RAPL package step from equilibrium idle (`11.5 W`, "
            "`T_amb = 25.0 °C`, `1,800 s` horizon). Each grid point records the first `>= 85.0 °C` "
            "crossing time (`first_85c_crossing_s`) and continues unmitigated RK4 integration "
            "through the full `1,800 s` horizon to report `unmitigated_horizon_peak_c` "
            "(`HARD_STOP_CEILING_C = 85.0 °C` remains immutable). Every entry is "
            f"`{SIMULATION_LABEL}`.",
            "",
            "| Sustained `P_pkg` (W) | `1,680 RPM` (`t_85` / `1800s peak`) | "
            "`3,200 RPM` (`t_85` / `1800s peak`) | `4,500 RPM` (`t_85` / `1800s peak`) | "
            "`5,600 RPM` (`t_85` / `1800s peak`) | Provenance |",
            "|---:|---:|---:|---:|---:|---|",
        ]
    )
    by_p: dict[float, dict[float, TimeTo85Point]] = {}
    for pt in time_to_85:
        by_p.setdefault(pt.power_w, {})[pt.rpm] = pt
    for pw in sorted(by_p):
        row_cells = []
        for rpm in (1680.0, 3200.0, 4500.0, 5600.0):
            pt = by_p[pw][rpm]
            if pt.time_to_85c_s is None:
                if pt.t_die_steady_state_c >= HARD_STOP_CEILING_C:
                    row_cells.append(
                        f"`>1800 s ({pt.unmitigated_horizon_peak_c:.1f}°C; "
                        f"SS {pt.t_die_steady_state_c:.1f}°C ≥85°C)`"
                    )
                else:
                    row_cells.append(
                        f"`>1800 s ({pt.unmitigated_horizon_peak_c:.1f}°C; "
                        f"SS {pt.t_die_steady_state_c:.1f}°C)`"
                    )
            else:
                row_cells.append(
                    f"**`{pt.time_to_85c_s:.1f} s`** (`{pt.unmitigated_horizon_peak_c:.1f}°C`)"
                )
        lines.append(f"| `{pw:.0f} W` | {' | '.join(row_cells)} | `{SIMULATION_LABEL}` |")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 7. Engineering Conclusions & Prerequisites Before Any Live Change",
            "",
            "1. **Model-Based Consistency with Heat-Soak Hypothesis (Not Direct Causal Proof):** "
            "The calibrated 2-node RC fit is quantitatively consistent with the hypothesis that "
            "operating at `pwm1=128` (`~1,680 RPM`) raises the pre-burst thermal floor "
            f"(`+{soak_delta_c:.1f} °C` modeled at `11.5 W, 25 °C`, consuming "
            f"`~{soak_headroom_pct:.0f}%` of the `{headroom_5600_c:.1f} °C` modeled headroom "
            f"between `{t_idle_5600:.1f} °C` and `85.0 °C`) so that under a constant-RPM "
            "assumption a simultaneous 2-slot `C=16` burst (`70-80 W`) crosses `85.0 °C` in "
            "`~15-25 s` (and long 17-minute `C=1` loads continue climbing as the latent slow node "
            "warms). However, because live burst fan RPM (`MT-01`), physical chassis temperature "
            "(`MT-04`), and sub-second power (`MT-05`) were unmeasured during the `05:22:32Z` "
            "incident, this model supports — rather than directly proves — that mechanism and "
            "cannot distinguish locked fan speed from delayed EC spin-up without direct canary "
            "tachometer logging.",
            "2. **Mitigation Synergy (Offline Simulation Only):** Pairing an Auto-EC fan ramp "
            "(`1,680 -> 3,200 -> 4,500 RPM`) with `+15 s` / `+30 s` slot staggering AND a "
            "predictive hysteresis gate (`75 °C` admit cap / `82 °C` throttle / immutable "
            "`85.0 °C` hard stop) keeps simulated `C=16` peak die temperatures below `85.0 °C` "
            "while preserving quiet `1,680 RPM` idle (caveat: gated runs reduce instantaneous "
            "power without extending job duration, and margins must be weighed against the "
            f"`±{pi_hw:.2f} °C` 95% LONO error bound).",
            "3. **Strict Non-Clearance Boundary:** Simulation alone **NEVER** grants live thermal "
            "or electrical clearance. Before re-enabling any compute runners, the Operator must "
            "still: (a) complete rack circuit A / circuit B clamp-meter RMS amp verification "
            "(`ELECTRICAL_CLEARANCE`), (b) verify whether Dell EC actually ramps `fan1_input` "
            "above `1,680 RPM` under single-host canary load (`MT-01`), and (c) preserve the "
            "immutable `85.0 °C` hard stop in `thermal-guard.service`.",
            "",
        ]
    )
    return "\n".join(lines)


def _svg_trajectory_chart(scenarios: tuple[ScenarioResult, ...]) -> str:
    """Render Chart 1: Pure-SVG thermal trajectory comparison (locked 1680 vs mitigated)."""
    width, height = 960, 420
    ml, mr, mt, mb = 68, 28, 48, 56
    pw = width - ml - mr
    ph = height - mt - mb

    by_id = {s.scenario_id: s for s in scenarios}
    selected = [
        ("locked_1680_q74_burst", "#ef4444", "2.6", "", "Locked 1680 RPM | Q74 Burst (BREACH)"),
        ("locked_1680_c16", "#f97316", "2.3", "", "Locked 1680 RPM | C=16 (BREACH)"),
        ("locked_1680_c8", "#eab308", "2.0", "6,3", "Locked 1680 RPM | C=8"),
        ("auto_ec_c16_unstaggered", "#38bdf8", "2.1", "4,3", "Auto-EC (1680-4500) | C=16"),
        (
            "auto_ec_c16_stagger15_gate",
            "#22c55e",
            "2.6",
            "",
            "Auto-EC + +15s Stagger + Gate (75/82/85C) | C=16",
        ),
        (
            "auto_ec_c16_stagger30_gate",
            "#10b981",
            "2.2",
            "8,3",
            "Auto-EC + +30s Stagger + Gate (75/82/85C) | C=16",
        ),
        ("ref_locked_5600_c16", "#a78bfa", "1.9", "2,3", "Ref Locked 5600 RPM | C=16"),
    ]
    curves = [
        (by_id[sid], col, sw, dash, lbl) for sid, col, sw, dash, lbl in selected if sid in by_id
    ]

    t_max = 180.0
    y_min, y_max = 40.0, 100.0

    def sx(t_val: float) -> float:
        return ml + (min(t_val, t_max) / t_max) * pw

    def sy(temp_c: float) -> float:
        clamped = max(y_min, min(y_max, temp_c))
        return mt + (1.0 - (clamped - y_min) / (y_max - y_min)) * ph

    elems: list[str] = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" '
        'aria-label="Simulated Thermal Trajectories">',
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="10" fill="#0f172a"/>',
        f'<text x="{ml}" y="26" fill="#f8fafc" font-size="14" font-weight="700" '
        'font-family="ui-sans-serif, system-ui, sans-serif">'
        "Thermal Trajectories: Locked pwm1=128 (1,680 RPM) vs Auto-EC + Stagger + Predictive Gate"
        "</text>",
        f'<text x="{width - mr}" y="26" text-anchor="end" fill="#fbbf24" font-size="11" '
        'font-weight="700" font-family="ui-monospace, monospace">'
        f"{SIMULATION_LABEL}</text>",
    ]

    # Grid lines
    for y_tick in range(40, 105, 10):
        yy = sy(float(y_tick))
        elems.append(
            f'<line x1="{ml}" y1="{yy:.1f}" x2="{width - mr}" y2="{yy:.1f}" '
            'stroke="#1e293b" stroke-width="1"/>'
        )
        elems.append(
            f'<text x="{ml - 8}" y="{yy + 4:.1f}" text-anchor="end" fill="#94a3b8" '
            'font-size="11" font-family="ui-monospace, monospace">'
            f"{y_tick}°C</text>"
        )
    for x_tick in range(0, 181, 30):
        xx = sx(float(x_tick))
        elems.append(
            f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{mt + ph}" '
            'stroke="#1e293b" stroke-width="1"/>'
        )
        elems.append(
            f'<text x="{xx:.1f}" y="{mt + ph + 18}" text-anchor="middle" fill="#94a3b8" '
            'font-size="11" font-family="ui-monospace, monospace">'
            f"{x_tick}s</text>"
        )

    # Safety threshold horizontal lines (85C hard stop, 82C throttle, 75C admit cap)
    for thresh, col, txt in (
        (85.0, "#ef4444", "85°C IMMUTABLE HARD STOP"),
        (82.0, "#f59e0b", "82°C Throttle"),
        (75.0, "#fde047", "75°C Admit Cap"),
    ):
        yy = sy(thresh)
        elems.append(
            f'<line x1="{ml}" y1="{yy:.1f}" x2="{width - mr}" y2="{yy:.1f}" '
            f'stroke="{col}" stroke-width="1.3" stroke-dasharray="5,4" opacity="0.85"/>'
        )
        elems.append(
            f'<text x="{width - mr - 4}" y="{yy - 4:.1f}" text-anchor="end" fill="{col}" '
            'font-size="10" font-weight="600" font-family="ui-monospace, monospace">'
            f"{txt}</text>"
        )

    # Subtle watermark inside plot canvas
    elems.append(
        f'<text x="{ml + pw / 2:.1f}" y="{mt + ph / 2 + 6:.1f}" text-anchor="middle" '
        'fill="#334155" font-size="18" font-weight="700" opacity="0.35" '
        'font-family="ui-monospace, monospace">'
        f"{SIMULATION_LABEL}</text>"
    )

    # Plot curves
    for sc, col, sw, dash, _ in curves:
        pts = " ".join(
            f"{sx(t_v):.1f},{sy(td_v):.1f}"
            for t_v, td_v in zip(sc.sampled_times_s, sc.sampled_t_die_c, strict=True)
            if t_v <= t_max
        )
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        elems.append(
            f'<polyline fill="none" stroke="{col}" stroke-width="{sw}"{dash_attr} points="{pts}"/>'
        )

    # Also plot chassis heat-soak T_ch(t) for locked 1680 C=16 (thin dotted slate line)
    if "locked_1680_c16" in by_id:
        sc = by_id["locked_1680_c16"]
        pts_ch = " ".join(
            f"{sx(t_v):.1f},{sy(tc_v):.1f}"
            for t_v, tc_v in zip(sc.sampled_times_s, sc.sampled_t_ch_c, strict=True)
            if t_v <= t_max
        )
        elems.append(
            f'<polyline fill="none" stroke="#94a3b8" stroke-width="1.5" '
            f'stroke-dasharray="2,4" points="{pts_ch}"/>'
        )

    # Axes frame & label
    elems.append(
        f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" '
        'stroke="#475569" stroke-width="1.2"/>'
    )
    elems.append(
        f'<text x="{ml + pw / 2:.1f}" y="{height - 12}" text-anchor="middle" fill="#cbd5e1" '
        'font-size="12" font-family="ui-sans-serif, system-ui, sans-serif">'
        "Elapsed Simulation Time (s) — Offline RK4 2-Node RC Model</text>"
    )
    elems.append(
        f'<text x="18" y="{mt + ph / 2:.1f}" text-anchor="middle" fill="#cbd5e1" '
        f'font-size="12" transform="rotate(-90 18 {mt + ph / 2:.1f})" '
        'font-family="ui-sans-serif, system-ui, sans-serif">Die / Chassis Temperature (°C)</text>'
    )
    elems.append("</svg>")

    # Legend HTML right under SVG for clean non-overlapping readability
    legend_items = []
    for _, col, _, dash, lbl in curves:
        border_style = "dashed" if dash else "solid"
        legend_items.append(
            f'<span class="leg-item"><span class="leg-swatch" '
            f'style="border-top: 3px {border_style} {col};"></span>{_esc(lbl)}</span>'
        )
    legend_items.append(
        '<span class="leg-item"><span class="leg-swatch" '
        'style="border-top: 2px dotted #94a3b8;"></span>Chassis Heat-Soak T_ch(t) (1680 RPM C=16)'
        "</span>"
    )
    return "\n".join(elems) + f'<div class="legend">{"".join(legend_items)}</div>'


def _svg_time_to_85_chart(time_to_85: tuple[TimeTo85Point, ...]) -> str:
    """Render Chart 2: Pure-SVG Time-to-85 C (log-scale) vs Sustained Package Power across RPMs."""
    width, height = 960, 380
    ml, mr, mt, mb = 74, 30, 48, 56
    pw = width - ml - mr
    ph = height - mt - mb

    p_min, p_max = 25.0, 80.0
    # Log10 time axis from 1 s to 2000 s (None / not reached within horizon plotted at 2000 s cap)
    log_min, log_max = 0.0, math.log10(2000.0)

    def sx(p_w: float) -> float:
        return ml + ((p_w - p_min) / (p_max - p_min)) * pw

    def sy(t_s: float | None) -> float:
        val = 2000.0 if t_s is None else max(1.0, min(2000.0, t_s))
        lv = math.log10(val)
        return mt + (1.0 - (lv - log_min) / (log_max - log_min)) * ph

    elems: list[str] = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" '
        'aria-label="Simulated Time to 85C vs Package Power">',
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="10" fill="#0f172a"/>',
        f'<text x="{ml}" y="26" fill="#f8fafc" font-size="14" font-weight="700" '
        'font-family="ui-sans-serif, system-ui, sans-serif">'
        "Time-to-85°C Thermal Budget vs Sustained Package Power (25°C Ambient, Equilibrium Idle)"
        "</text>",
        f'<text x="{width - mr}" y="26" text-anchor="end" fill="#fbbf24" font-size="11" '
        'font-weight="700" font-family="ui-monospace, monospace">'
        f"{SIMULATION_LABEL}</text>",
    ]

    # Danger zone shading (<30 s trip!)
    y_30 = sy(30.0)
    y_1 = sy(1.0)
    elems.append(
        f'<rect x="{ml}" y="{y_30:.1f}" width="{pw}" height="{y_1 - y_30:.1f}" '
        'fill="#7f1d1d" opacity="0.22"/>'
    )
    elems.append(
        f'<text x="{ml + 8}" y="{y_1 - 8:.1f}" fill="#fca5a5" font-size="10" '
        'font-family="ui-monospace, monospace">'
        "FAST-BREACH ZONE (&lt;30 s — faster than 15 s guard + kill reaction)</text>"
    )

    # Y ticks (log)
    for t_tick, t_lbl in (
        (1.0, "1s"),
        (5.0, "5s"),
        (15.0, "15s"),
        (30.0, "30s"),
        (60.0, "60s"),
        (300.0, "5m"),
        (1800.0, "30m+"),
    ):
        yy = sy(t_tick)
        elems.append(
            f'<line x1="{ml}" y1="{yy:.1f}" x2="{width - mr}" y2="{yy:.1f}" '
            'stroke="#1e293b" stroke-width="1"/>'
        )
        elems.append(
            f'<text x="{ml - 8}" y="{yy + 4:.1f}" text-anchor="end" fill="#94a3b8" '
            'font-size="11" font-family="ui-monospace, monospace">'
            f"{t_lbl}</text>"
        )

    # X ticks
    for p_tick in range(25, 85, 5):
        xx = sx(float(p_tick))
        elems.append(
            f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{mt + ph}" '
            'stroke="#1e293b" stroke-width="1"/>'
        )
        elems.append(
            f'<text x="{xx:.1f}" y="{mt + ph + 18}" text-anchor="middle" fill="#94a3b8" '
            'font-size="11" font-family="ui-monospace, monospace">'
            f"{p_tick}W</text>"
        )

    # Reference vertical workload lines
    for pw_ref, lbl_ref, col_ref in (
        (49.0, "C=8 Peak (49W)", "#eab308"),
        (76.0, "C=16 Q71 Peak (76W)", "#f97316"),
        (79.7, "Q74 Trip Peak (79.7W)", "#ef4444"),
    ):
        xx = sx(pw_ref)
        elems.append(
            f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{mt + ph}" '
            f'stroke="{col_ref}" stroke-width="1.1" stroke-dasharray="4,4" opacity="0.7"/>'
        )
        elems.append(
            f'<text x="{xx - 4:.1f}" y="{mt + 14}" text-anchor="end" fill="{col_ref}" '
            'font-size="9.5" font-family="ui-monospace, monospace">'
            f"{lbl_ref}</text>"
        )

    rpm_styles = [
        (1680.0, "#ef4444", "1,680 RPM (pwm1=128 Measured)"),
        (3200.0, "#f59e0b", "3,200 RPM (Auto-EC Mid, Interpolated)"),
        (4500.0, "#22c55e", "4,500 RPM (Auto-EC High, Interpolated)"),
        (5600.0, "#38bdf8", "5,600 RPM (pwm1=255 Measured)"),
    ]
    by_rpm: dict[float, list[TimeTo85Point]] = {}
    for pt in time_to_85:
        by_rpm.setdefault(pt.rpm, []).append(pt)

    for rpm_val, col, _ in rpm_styles:
        pts_list = sorted(by_rpm.get(rpm_val, []), key=lambda x: x.power_w)
        poly = " ".join(f"{sx(pt.power_w):.1f},{sy(pt.time_to_85c_s):.1f}" for pt in pts_list)
        elems.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.5" points="{poly}"/>')
        for pt in pts_list:
            cx, cy = sx(pt.power_w), sy(pt.time_to_85c_s)
            fill_c = col if pt.reaches_85c_within_horizon else "#0f172a"
            if not pt.reaches_85c_within_horizon and pt.t_die_steady_state_c >= HARD_STOP_CEILING_C:
                elems.append(
                    f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6.2" fill="none" '
                    'stroke="#fbbf24" stroke-width="1.3" stroke-dasharray="2.5,2"/>'
                )
            elems.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.5" fill="{fill_c}" '
                f'stroke="{col}" stroke-width="1.6"/>'
            )

    elems.append(
        f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" '
        'stroke="#475569" stroke-width="1.2"/>'
    )
    elems.append(
        f'<text x="{ml + pw / 2:.1f}" y="{height - 12}" text-anchor="middle" fill="#cbd5e1" '
        'font-size="12" font-family="ui-sans-serif, system-ui, sans-serif">'
        "Sustained CPU Package Power P_pkg (W) — Hollow: not reached within 1,800 s "
        "(dashed ring: steady state ≥85°C)</text>"
    )
    elems.append(
        f'<text x="18" y="{mt + ph / 2:.1f}" text-anchor="middle" fill="#cbd5e1" '
        f'font-size="12" transform="rotate(-90 18 {mt + ph / 2:.1f})" '
        'font-family="ui-sans-serif, system-ui, sans-serif">Time to 85°C (s, log scale)</text>'
    )
    elems.append("</svg>")

    leg = "".join(
        f'<span class="leg-item"><span class="leg-swatch" '
        f'style="border-top: 3px solid {col};"></span>{_esc(lbl)}</span>'
        for _, col, lbl in rpm_styles
    )
    return "\n".join(elems) + f'<div class="legend">{leg}</div>'


def _svg_lono_parity_chart(calibration: FullCalibrationSuite) -> str:
    """Render Chart 3: Pure-SVG 8-fold LONO out-of-sample parity (Measured vs Predicted T_die)."""
    width, height = 960, 380
    ml, mr, mt, mb = 68, 28, 48, 54
    pw = width - ml - mr
    ph = height - mt - mb

    t_min, t_max = 38.0, 96.0
    m2 = calibration.two_node.lono_overall_metrics
    pi_hw = m2.pi95_symmetric_halfwidth_c

    def sx(val: float) -> float:
        return ml + ((max(t_min, min(t_max, val)) - t_min) / (t_max - t_min)) * pw

    def sy(val: float) -> float:
        return mt + (1.0 - (max(t_min, min(t_max, val)) - t_min) / (t_max - t_min)) * ph

    elems: list[str] = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" '
        'aria-label="8-Fold LONO Out-of-Sample Parity Plot">',
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="10" fill="#0f172a"/>',
        f'<text x="{ml}" y="26" fill="#f8fafc" font-size="14" font-weight="700" '
        'font-family="ui-sans-serif, system-ui, sans-serif">'
        f"2-Node 8-Fold LONO Cross-Validation Parity (n={m2.n_obs} Real Observations | "
        f"RMSE={m2.rmse_c:.2f}°C, MAE={m2.mae_c:.2f}°C, ±95% PI=±{pi_hw:.2f}°C)"
        "</text>",
    ]

    for tick in range(40, 96, 10):
        xx, yy = sx(float(tick)), sy(float(tick))
        elems.append(
            f'<line x1="{ml}" y1="{yy:.1f}" x2="{width - mr}" y2="{yy:.1f}" '
            'stroke="#1e293b" stroke-width="1"/>'
        )
        elems.append(
            f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{mt + ph}" '
            'stroke="#1e293b" stroke-width="1"/>'
        )
        elems.append(
            f'<text x="{ml - 8}" y="{yy + 4:.1f}" text-anchor="end" fill="#94a3b8" '
            'font-size="11" font-family="ui-monospace, monospace">'
            f"{tick}°C</text>"
        )
        elems.append(
            f'<text x="{xx:.1f}" y="{mt + ph + 18}" text-anchor="middle" fill="#94a3b8" '
            'font-size="11" font-family="ui-monospace, monospace">'
            f"{tick}°C</text>"
        )

    # Shaded ±95% PI band around y = x
    band_pts = [
        (t_min, t_min + pi_hw),
        (t_max - pi_hw, t_max),
        (t_max, t_max),
        (t_max, t_max - pi_hw),
        (t_min + pi_hw, t_min),
        (t_min, t_min),
    ]
    poly_band = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in band_pts)
    elems.append(f'<polygon points="{poly_band}" fill="#38bdf8" opacity="0.12"/>')

    # Identity line y = x
    elems.append(
        f'<line x1="{sx(t_min):.1f}" y1="{sy(t_min):.1f}" x2="{sx(t_max):.1f}" '
        f'y2="{sy(t_max):.1f}" stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="5,4"/>'
    )

    # 85 C threshold crosshairs
    x85, y85 = sx(85.0), sy(85.0)
    elems.append(
        f'<line x1="{ml}" y1="{y85:.1f}" x2="{width - mr}" y2="{y85:.1f}" '
        'stroke="#ef4444" stroke-width="1.1" stroke-dasharray="4,4" opacity="0.7"/>'
    )
    elems.append(
        f'<line x1="{x85:.1f}" y1="{mt}" x2="{x85:.1f}" y2="{mt + ph}" '
        'stroke="#ef4444" stroke-width="1.1" stroke-dasharray="4,4" opacity="0.7"/>'
    )

    # Scatter real LONO out-of-sample points by sub_run
    color_map = {
        "Q69_c4": "#38bdf8",
        "Q70_c8": "#60a5fa",
        "Q71_c16": "#818cf8",
        "Q74_act_idle": "#22c55e",
        "Q74_trip_hb": "#f59e0b",
        "Q74_trip_breach": "#ef4444",
    }
    for pr in calibration.two_node.lono_predictions:
        col = color_map.get(pr.sub_run, "#cbd5e1")
        r = (
            "5.0"
            if pr.sub_run == "Q74_trip_breach"
            else ("4.2" if pr.sub_run.startswith("Q74_") else "3.1")
        )
        op = "0.95" if pr.sub_run.startswith("Q74_") else "0.75"
        elems.append(
            f'<circle cx="{sx(pr.measured_c):.1f}" cy="{sy(pr.predicted_c):.1f}" '
            f'r="{r}" fill="{col}" opacity="{op}"/>'
        )

    elems.append(
        f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" '
        'stroke="#475569" stroke-width="1.2"/>'
    )
    elems.append(
        f'<text x="{ml + pw / 2:.1f}" y="{height - 10}" text-anchor="middle" fill="#cbd5e1" '
        'font-size="12" font-family="ui-sans-serif, system-ui, sans-serif">'
        "Measured Real QBM1250 Temperature (°C)</text>"
    )
    elems.append(
        f'<text x="18" y="{mt + ph / 2:.1f}" text-anchor="middle" fill="#cbd5e1" '
        f'font-size="12" transform="rotate(-90 18 {mt + ph / 2:.1f})" '
        'font-family="ui-sans-serif, system-ui, sans-serif">'
        "LONO Out-of-Sample Predicted T_die (°C)</text>"
    )
    elems.append("</svg>")

    leg = "".join(
        f'<span class="leg-item"><span class="leg-dot" style="background:{col};"></span>'
        f"{_esc(lbl)}</span>"
        for lbl, col in (
            ("Q69 C=4 (5600 RPM)", "#38bdf8"),
            ("Q70 C=8 (5600 RPM)", "#60a5fa"),
            ("Q71 C=16 (5600 RPM)", "#818cf8"),
            ("Q74 Settled Idle (1680 RPM)", "#22c55e"),
            ("Q74 05:21:59Z Heartbeat (1680 RPM)", "#f59e0b"),
            ("Q74 ~05:22:15Z 85°C+ Breach (1680 RPM)", "#ef4444"),
        )
    )
    return "\n".join(elems) + f'<div class="legend">{leg}</div>'


def render_html_report(
    dataset: QbmTelemetryDataset,
    calibration: FullCalibrationSuite,
    scenarios: tuple[ScenarioResult, ...],
    time_to_85: tuple[TimeTo85Point, ...],
    *,
    generated_utc: str | None = None,
) -> str:
    """Render zero-network, pure-SVG standalone HTML report (`thermal_twin_report.html`)."""
    m1 = calibration.one_node.lono_overall_metrics
    m2 = calibration.two_node.lono_overall_metrics
    p2 = calibration.two_node_params
    gen_utc = resolve_generated_utc(generated_utc)

    pi_hw = m2.pi95_symmetric_halfwidth_c
    scenario_rows = []
    for s in scenarios:
        within_pi = (not s.breached_85c) and (s.headroom_to_85c_c < pi_hw)
        if s.breached_85c:
            cls = "row-breach"
            status_str = "BREACH"
        elif within_pi:
            cls = "row-warn"
            status_str = f"No simulated breach (within ±{pi_hw:.1f}°C PI)"
        else:
            cls = "row-nobreach"
            status_str = "No simulated breach"
        t85_str = f"{s.time_to_85c_s:.1f} s" if s.time_to_85c_s is not None else "NONE (&gt;run)"
        gate_str = "75/82/85°C" if s.use_predictive_gate else "Off"
        scenario_rows.append(
            f'<tr class="{cls}">'
            f"<td>{_esc(s.label)}</td>"
            f"<td><code>{_esc(s.concurrency)}</code></td>"
            f"<td><code>{_esc(s.fan_mode)}</code></td>"
            f"<td>+{s.stagger_s:.0f}s</td>"
            f"<td>{gate_str}</td>"
            f"<td>{s.t_die_init_c:.1f}°C</td>"
            f"<td><strong>{s.peak_t_die_c:.1f}°C</strong></td>"
            f"<td>{s.peak_t_ch_c:.1f}°C</td>"
            f"<td>{s.peak_rpm:.0f}</td>"
            f"<td>{_esc(status_str)}</td>"
            f"<td>{t85_str}</td>"
            f"<td>{s.headroom_to_85c_c:+.1f}°C</td>"
            f'<td><span class="badge-sim">{_esc(s.simulation_provenance)}</span></td>'
            "</tr>"
        )

    fold_rows = []
    for f in calibration.two_node.lono_folds:
        fm = f.metrics
        fold_rpm_5600 = f.fold_imputed_rpm_by_regime.get("5600_rpm_campaign")
        rpm_cell = f"{fold_rpm_5600:.2f}" if fold_rpm_5600 is not None else "N/A"
        fold_rows.append(
            "<tr>"
            f"<td><code>{_esc(f.held_out_host)}</code></td>"
            f"<td>{f.n_test_obs}</td>"
            f"<td>{rpm_cell}</td>"
            f"<td>{fm.rmse_c:.3f}°C</td>"
            f"<td>{fm.mae_c:.3f}°C</td>"
            f"<td>{fm.max_abs_error_c:.2f}°C</td>"
            f"<td>{fm.bias_c:+.2f}°C</td>"
            f"<td>±{fm.pi95_symmetric_halfwidth_c:.2f}°C</td>"
            "</tr>"
        )

    trip_rows = []
    for h in dataset.q74_trip_hosts:
        b_cell = (
            f'<strong style="color:#f87171">{h.t_breach_052215z_c:.1f}°C (BREACH)</strong>'
            if h.t_breach_052215z_c is not None
            else '<span class="muted">UNMEASURED (&lt;85.0°C)</span>'
        )
        trip_rows.append(
            "<tr>"
            f"<td><code>{_esc(h.host)}</code></td>"
            f"<td>{h.rpm_post_phase2:.0f}</td>"
            '<td><span class="muted">UNMEASURED</span></td>'
            f"<td>{h.t_idle_0331z_c:.1f}°C</td>"
            f"<td>{h.t_hb_052159z_c:.1f}°C</td>"
            f"<td>{b_cell}</td>"
            f"<td>{h.p_pkg_052149z_w:.1f} → {h.p_pkg_052201z_w:.1f} → "
            f"{h.p_pkg_052213z_w:.1f} W</td>"
            "</tr>"
        )

    gap_rows = []
    for g in dataset.missing_telemetry_gaps:
        gap_rows.append(
            "<tr>"
            f"<td><code>{_esc(g.gap_id)}</code></td>"
            f"<td>{_esc(g.signal)}</td>"
            f"<td><code>{_esc(g.status)}</code></td>"
            f"<td>{_esc(g.handling_in_twin)}</td>"
            "</tr>"
        )

    csp = (
        "default-src 'none'; style-src 'unsafe-inline'; img-src data:; "
        "base-uri 'none'; form-action 'none';"
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta http-equiv="Content-Security-Policy" content="{csp}"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Proposal F2 — QBM1250 Lumped-Capacitance RC Thermal Digital Twin</title>
<style>
  :root {{
    --bg: #020617;
    --panel: #0f172a;
    --border: #1e293b;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --warn: #fbbf24;
    --danger: #f87171;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 24px; background: var(--bg); color: var(--text);
    font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    line-height: 1.5;
  }}
  .wrap {{ max-width: 1180px; margin: 0 auto; }}
  .banner {{
    background: #451a03; border: 1.5px solid #f59e0b; color: #fef3c7;
    padding: 12px 16px; border-radius: 10px; margin-bottom: 20px; font-size: 13px;
  }}
  .banner strong {{ color: #fbbf24; }}
  h1 {{ margin: 0 0 6px; font-size: 24px; color: #f8fafc; }}
  h2 {{
    margin: 28px 0 12px; font-size: 18px; color: #f8fafc;
    border-bottom: 1px solid var(--border); padding-bottom: 6px;
  }}
  .sub {{ color: var(--muted); font-size: 13px; margin-bottom: 18px; }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 12px; margin-bottom: 20px;
  }}
  .kpi {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px;
  }}
  .kpi .k-lbl {{
    font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em;
  }}
  .kpi .k-val {{ font-size: 22px; font-weight: 700; color: #f8fafc; margin-top: 4px; }}
  .kpi .k-sub {{ font-size: 12px; color: var(--muted); margin-top: 2px; }}
  .card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 16px; margin-bottom: 18px; overflow-x: auto;
  }}
  .legend {{
    display: flex; flex-wrap: wrap; gap: 10px 18px;
    margin-top: 10px; font-size: 12px; color: #cbd5e1;
  }}
  .leg-item {{ display: inline-flex; align-items: center; gap: 6px; }}
  .leg-swatch {{ display: inline-block; width: 20px; height: 0; }}
  .leg-dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 50%; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th, td {{ padding: 8px 9px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ color: #94a3b8; font-weight: 600; background: #0b1220; }}
  tr.row-breach td {{ background: rgba(127, 29, 29, 0.22); }}
  tr.row-warn td {{ background: rgba(120, 53, 15, 0.25); }}
  tr.row-nobreach td {{ background: rgba(20, 83, 45, 0.10); }}
  code {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11.5px; color: #cbd5e1;
  }}
  .badge-sim {{
    display: inline-block; padding: 2px 6px; border-radius: 4px; font-size: 10px;
    font-family: ui-monospace, monospace; background: #451a03;
    color: #fde68a; border: 1px solid #b45309;
  }}
  .muted {{ color: var(--muted); font-style: italic; }}
  .footer {{ margin-top: 28px; color: var(--muted); font-size: 12px; text-align: center; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="banner">
    <strong>{SIMULATION_LABEL}</strong> &mdash;
    Strictly offline pure-stdlib numerical simulation (<code>live_clearance_granted=false</code>,
    <code>electrical_clearance={ELECTRICAL_CLEARANCE_STATUS}</code>,
    <code>live_mutations={LIVE_MUTATIONS}</code>).
    Immutable hardware thermal stop ceiling: <strong>{HARD_STOP_CEILING_C:.1f}°C</strong>
    (NEVER weakened). Zero external network assets loaded (strict CSP).
  </div>

  <h1>Proposal F2: QBM1250 Lumped-Capacitance RC Thermal Digital Twin</h1>
  <div class="sub">
    Generated UTC: <code>{gen_utc}</code> | Real Telemetry Dataset:
    <code>n={dataset.total_calibration_obs}</code> measured observations across 8 QBM1250 hosts +
    <code>n={dataset.total_holdout_obs}</code> external <code>F1</code> holdout
    (<code>qbm-01</code>, also in calibration) |
    2-Node RC (<code>C_die={p2.c_die:.2f} J/K</code>, <code>C_ch={p2.c_ch:.1f} J/K</code>,
    <code>R_dc={p2.r_dc:.3f} K/W</code>, <code>alpha={p2.alpha:.3f}</code>)
  </div>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="k-lbl">2-Node 8-Fold LONO RMSE</div>
      <div class="k-val" style="color:#4ade80">{m2.rmse_c:.3f}°C</div>
      <div class="k-sub">MAE {m2.mae_c:.3f}°C | Max {m2.max_abs_error_c:.2f}°C</div>
    </div>
    <div class="kpi">
      <div class="k-lbl">2-Node vs 1-Node Gain</div>
      <div class="k-val" style="color:#38bdf8">-{calibration.lono_rmse_reduction_pct:.1f}%</div>
      <div class="k-sub">1-Node LONO RMSE: {m1.rmse_c:.3f}°C</div>
    </div>
    <div class="kpi">
      <div class="k-lbl">LONO 95% Prediction Interval</div>
      <div class="k-val">±{m2.pi95_symmetric_halfwidth_c:.2f}°C</div>
      <div class="k-sub">
        Signed: [{m2.pi95_empirical_low_c:+.2f}, {m2.pi95_empirical_high_c:+.2f}]°C
      </div>
    </div>
    <div class="kpi">
      <div class="k-lbl">Real 05:22:32Z Trip Peak</div>
      <div class="k-val" style="color:#f87171">90.0°C</div>
      <div class="k-sub">qbm-05 90°C, qbm-06 86°C, qbm-04 85°C</div>
    </div>
  </div>

  <h2>1. Simulated Thermal Trajectories ({SIMULATION_LABEL})</h2>
  <div class="card">
    {_svg_trajectory_chart(scenarios)}
  </div>

  <h2>2. Simulated Time-to-85°C Envelope vs Power &amp; Fan RPM ({SIMULATION_LABEL})</h2>
  <div class="card">
    {_svg_time_to_85_chart(time_to_85)}
  </div>

  <h2>3. Real Telemetry Validation &mdash; 8-Fold LONO Parity Plot</h2>
  <div class="card">
    {_svg_lono_parity_chart(calibration)}
  </div>

  <h2>4. Offline Scenario Matrix &mdash; Locked 1,680 RPM vs Mitigated ({SIMULATION_LABEL})</h2>
  <div class="card">
    <table>
      <thead>
        <tr>
          <th>Scenario</th><th>Conc.</th><th>Fan</th><th>Stagger</th><th>Gate</th>
          <th>Init T_die</th><th>Peak T_die</th><th>Peak T_ch</th><th>Peak RPM</th>
          <th>≥85°C?</th><th>t_85</th><th>Headroom</th><th>Provenance</th>
        </tr>
      </thead>
      <tbody>{"".join(scenario_rows)}</tbody>
    </table>
    <p class="sub" style="margin:10px 0 0;">
      Note: Headroom is compared against the 2-node LONO 95% symmetric error bound
      (<code>±{pi_hw:.2f}°C</code>). Gated scenarios scale instantaneous dynamic power
      (<code>0.65x</code> admit cap / <code>0.35x</code> throttle) without extending total job
      duration, so they overstate fixed-work thermal headroom.
    </p>
  </div>

  <h2>5. Per-Host 8-Fold LONO Cross-Validation (2-Node RC Model)</h2>
  <div class="card">
    <table>
      <thead>
        <tr>
          <th>Held-Out Host</th><th>Test n</th><th>Train-Fold 5600-RPM Mean</th>
          <th>LONO RMSE</th><th>LONO MAE</th><th>Max Abs Error</th><th>Bias</th>
          <th>±95% Sym. Bound</th>
        </tr>
      </thead>
      <tbody>{"".join(fold_rows)}</tbody>
    </table>
    <p class="sub" style="margin:10px 0 0;">
      Zero-leakage preprocessing: <code>qbm-05</code>'s unmeasured pre-Phase2 5,600-RPM tach
      reading (<code>MT-06</code>) is stored as <code>null</code> and imputed strictly inside each
      LONO training fold from measured training-fold hosts only.
    </p>
  </div>

  <h2>6. Real Measured 05:22:32Z Thermal Trip Evidence (Read-Only)</h2>
  <div class="card">
    <table>
      <thead>
        <tr>
          <th>Host</th><th>Post-Phase2 RPM</th><th>Burst RPM</th><th>Idle 03:31Z</th>
          <th>Heartbeat 05:21:59Z</th><th>Breach ~05:22:15Z</th>
          <th>RAPL P_pkg (21:49→22:01→22:13Z)</th>
        </tr>
      </thead>
      <tbody>{"".join(trip_rows)}</tbody>
    </table>
  </div>

  <h2>7. Explicit Missing / Unmeasured Telemetry Gaps</h2>
  <div class="card">
    <table>
      <thead>
        <tr><th>ID</th><th>Signal</th><th>Status</th><th>Handling in Digital Twin</th></tr>
      </thead>
      <tbody>{"".join(gap_rows)}</tbody>
    </table>
  </div>

  <div class="footer">
    Boylenet Proposal F2 &mdash; Pure-Stdlib QBM1250 Thermal Digital Twin |
    {SIMULATION_LABEL} | Zero Network Assets | Immutable 85.0°C Hard Stop Ceiling |
    Host and inlet IDs are pseudonyms
  </div>
</div>
</body>
</html>
"""
