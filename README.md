# Proposal F2 — QBM1250 Lumped-Capacitance RC Thermal Digital Twin (`qbm-thermal-twin`)

> **NON-CLEARANCE NOTICE:** `SIMULATED_OFFLINE_NO_LIVE_CLEARANCE` — Strictly offline pure-stdlib simulation (`live_mutations = 0`, `live_clearance_granted = False`, `electrical_clearance = NOT_GRANTED`). Simulation results NEVER grant live electrical or thermal clearance. The `85.0 °C` hardware stop ceiling is immutable and can never be weakened.

Pure Python standard-library (zero `numpy`/`scipy`/external runtime dependencies) 1-node & 2-node (CPU die + chassis heat-soak) RC thermal digital twin calibrated against real read-only Boylenet QBM1250 telemetry (`2026-12-25T00:22Z–05:22Z`, including the `05:22:32Z` thermal trip).

## Pseudonymized Identifiers & Public Experiment Labels

Host and inlet-sensor names in this public release are pseudonyms: the 8 bare-metal QBM1250 hosts are `qbm-01`..`qbm-08` and the 4 rack inlet sensors are `inlet-01`..`inlet-04` (`inlet-01` is the faulty `-3.0 °C` probe; `hv-01`..`hv-04` in `cadence_hysteresis` are synthetic aliases for the same 4 inlet probes). Internal CI run/PR numbers, internal hostnames, rack-slot labels, and service names are removed or genericized. Legacy schema keys such as `esxi_inlets_052159z_c` are retained only for v1 JSON backward compatibility and map solely to the pseudonymized inlet probes. Measured values are unchanged.

Approved public experiment labels retained for reproducibility across code, snapshot, and reports: `F1_C1` (single-host soak), `Q69_c4` (`C=4`), `Q70_c8` (`C=8`), `Q71_c16` (`C=16`), `Q74_act_idle` (settled idle at `~1,680 RPM`), `Q74_trip_hb` (pre-trip heartbeat), `Q74_trip_breach` (trip measurements), and `Q74_BURST` (16-shard trip waveform). These are stable experiment identifiers, not live infrastructure names.

All 8 receipt entries under `source_provenance` in the bundled snapshot use public alias basenames and carry `"filename_redacted": true` with an explicit note stating that SHA-256 digests and byte counts refer to the original unpublished receipts (so third parties cannot re-verify them against this snapshot). Status code `UNMEASURED_LEFT_CENSORED_BELOW_85C` marks observations known only to satisfy `T < 85.0 °C` at the `~05:22:15Z` breach poll (statistically left-censored below the `85.0 °C` threshold; corrected from an earlier `RIGHT_CENSORED` label); temperatures at the later `05:22:32Z` receipt-write timestamp are unmeasured with no established threshold bound.

In-repo OPSEC tests enforce generic identifier shapes (including `internal_monorepo_ref` and `internal_user_ref` for tilde homes, account fields, and SSH git handles) plus AST split-literal reconstruction across tracked Python files without embedding any real private identifiers in the public repository; standalone arbitrary dictionary usernames are screened externally prior to publication alongside runtime-supplied `--host-alias-json`.

### Canonical Public Receipt Layout & Migration Note

The bundled snapshot (`src/qbm_thermal_twin/data/qbm1250_real_telemetry_snapshot.json`) runs hermetically with **no external receipts required**. Only optional local re-extraction (`qbm_thermal_twin extract` / `report --from-disk`) reads external files under `--receipts-dir`, which must use the canonical public relative layout defined in `telemetry.RECEIPT_LAYOUT` (earlier unpublished layouts must be mapped/copied to these paths; SHA-256 pins remain content-based):

- `thermal_trip/THERMAL_RECONTAINMENT_RECEIPT.json` (`q74_recontainment`)
- `thermal_trip/THERMAL_GUARD_HEARTBEAT.json` (`q74_heartbeat`)
- `thermal_trip/THERMAL_ACTIVATION_RECEIPT.json` (`q74_activation`)
- `fan_rollout/FAN_ROLLOUT_RECEIPT.json` (`q75_phase2_fans`)
- `c4_trace/C4_STAGE_TRACE.json` (`q69_c4_trace`)
- `c8_trace/C8_STAGE_TRACE.json` (`q70_c8_trace`)
- `c16_trace/C16_STAGE_TRACE.json` (`q71_c16_trace`)
- `f1_soak/F1_C1_SOAK_RECEIPT.json` (`f1_c1_receipt`)

## Governing Physics

$$C_{\text{die}}\,\frac{dT_{\text{die}}}{dt} = P_{\text{pkg}}(t) - \frac{T_{\text{die}} - T_{\text{ch}}}{R_{\text{dc}}} - \frac{T_{\text{die}} - T_{\text{amb}}}{R_{\text{da}}(\text{RPM})}$$

$$C_{\text{ch}}\,\frac{dT_{\text{ch}}}{dt} = \frac{T_{\text{die}} - T_{\text{ch}}}{R_{\text{dc}}} - \frac{T_{\text{ch}} - T_{\text{amb}}}{R_{\text{ca}}(\text{RPM})}$$

$$R_{\text{th}}(\text{RPM}) = R_{\infty} + R_0 \cdot \left(\frac{\text{RPM}_{\text{ref}}}{\max(\text{RPM}, \text{RPM}_{\min})}\right)^{\alpha}$$

## Thermal Model Scope, Trip Overshoot & Control Latency

This digital twin models **QBM1250 CPU die + chassis heat-soak dynamics** (`T_die`, latent `T_ch`) as a compact RC ODE for offline control design and what-if replay (`SIMULATED_OFFLINE_NO_LIVE_CLEARANCE`). It is not a direct substitute for physical device sensors.

### RC Simulation vs Hardware Telemetry

| Source | Meaning | Captures / Limitations | Use |
| --- | --- | --- | --- |
| **RC ODE simulation** | Predicted thermal state (`T_die`, latent `T_ch`) from the calibrated 2-node model | Smooth RK4 trajectory under modeled `P_pkg(t)`, `T_amb`, and `R_th(RPM)`; omits unmodeled hardware lag and sub-second bursts (`MT-01`, `MT-04`, `MT-05`) | Offline controller design, tuning, replay, sensitivity analysis |
| **Hardware telemetry** | Measured sensor readings (`thermal_zone*/temp`, RAPL power, rack-inlet probes) | Includes sensor sampling delay, firmware hysteresis, fan spin-up lag, sensor placement effects, and post-threshold thermal inertia overshoot | Validation, safety checks, live monitoring |

### Trip Threshold (`85.0 °C`) vs Observed Breach Sample (`90.0 °C`)

The hardware stop controller (`thermal-guard.service`) triggers emergency recontainment at the immutable **`85.0 °C`** ceiling. In the `2026-12-25T05:22:32Z` burst trip (`Q74_BURST`), recontainment halted `48 -> 0` runners (`kill_internal_s = 15.045 s`, `clean_f1_zero = True`), while the `~05:22:15Z` breach poll recorded three breaching hosts: **`qbm-05` = `90.0 °C`**, **`qbm-06` = `86.0 °C`**, and **`qbm-04` = `85.0 °C`** (the remaining 5 hosts are `UNMEASURED_LEFT_CENSORED_BELOW_85C` at `~05:22:15Z`, and temperatures at the `05:22:32Z` receipt write are unmeasured).

The `90.0 °C` value is an **observed instantaneous temperature sample** at the `~05:22:15Z` breach poll — not an established true peak (higher temperatures between polls or during teardown are unmeasured). Note also the sampling mismatch documented in `THERMAL_TWIN_MEMO.md` (`MT-05`): `intel-rapl` logs **12-second interval-averaged** package power while `thermal_zone*/temp` returns an **instantaneous point read**. Observing a sample above `85.0 °C` after crossing the threshold is consistent with **thermal inertia plus end-to-end control latency**: stored heat in the package and heatsink continues propagating while sensing, reporting, and teardown complete. The controller reacts to the threshold crossing rather than the eventual peak.

### End-to-End Control Latency Budget

$$L_{\text{total}} = L_{\text{sense}} + L_{\text{collect}} + L_{\text{compute}} + L_{\text{dispatch}} + L_{\text{actuate}}$$

- `L_sense` — sensor cadence / reporting delay (e.g., `12 s` RAPL interval averaging in `MT-05`)
- `L_collect` — telemetry collection and transport delay (e.g., `15 s` heartbeat overwrite interval in `MT-03`)
- `L_compute` — guard evaluation or controller compute time
- `L_dispatch` — command serialization / delivery delay
- `L_actuate` — hardware/workload response time (e.g., `kill_internal_s = 15.045 s` teardown, clock/power drop, or fan ramp)

First-order overshoot estimate:

$$\Delta T_{\text{overshoot}} \approx \frac{dT}{dt} \cdot L_{\text{total}}$$

### Negative Controls (Built-In Offline & Recommended Live No-Op)

The bundled offline suite (`cadence_hysteresis`) includes two fail-closed negative controls verifying that safety guards still trip: `3x 68 s` consecutive slow-poll timeouts confirm the immutable `240.0 s` freshness abort, and a severe thermal overload confirms the immutable `85.0 °C` thermal abort latches `C = 0`. For evaluating live mitigation effectiveness, pair intervention runs with a **no-op negative control** (same threshold-detection code path, zero fan/clock/power mitigation applied) so observed peak reduction can be attributed to the intervention rather than ambient drift or telemetry artifacts. *(This offline simulator exposes no live actuator or no-op override flag.)*

### General GPU Telemetry Note: P0 Boost-Clock Power Hysteresis

> *Scope note:* **Illustrative, uncommitted external observations** outside the QBM1250 CPU/chassis RC model above. The clock, wattage, and settling-time figures below are **not** backed by receipts committed in `thermal-digital-twin` and were **not** measured on QBM1250.

After a GPU compute job terminates and utilization drops immediately to `0%`, performance-state hysteresis, voltage/clock ramp-down, and power-telemetry smoothing can keep a GPU in `P0` briefly while core clocks decay (illustrative external example: **`1590 MHz -> 585 MHz` over `~1.5–2.0 s`**), producing transient **`>40 W`** readings at **`0%` utilization**. Immediate post-kill power checks can therefore false-fail stop verification. Check utilization, clock state, and power together, allow `~2 s` to settle, or lock clocks low during idle-power verification:

```bash
nvidia-smi -lgc 585,585
sleep 2
nvidia-smi --query-gpu=power.draw,utilization.gpu,clocks.current.graphics,pstate --format=csv
nvidia-smi -rgc
```

## Quickstart

```bash
# Verify SHA-256 artifact integrity on the released files first
sha256sum -c SHA256SUMS.txt

# Run full hermetic calibration, 8-fold LONO CV, scenario suite, and generate JSON/MD/HTML reports
# (writes a fresh generated_utc timestamp, so use a separate output directory to keep SHA256SUMS.txt valid)
PYTHONPATH=src python3 -m qbm_thermal_twin report --output-dir out/

# Optional local read-only re-extraction (all three source paths are required explicit arguments).
# Copy receipts into the telemetry.RECEIPT_LAYOUT paths under --receipts-dir (SHA-256 pins are
# content-based). --host-alias-json is a private JSON object {"<raw name>": "qbm-NN" | "inlet-NN"};
# keep it outside the repository.
PYTHONPATH=src python3 -m qbm_thermal_twin extract \
  --receipts-dir /path/to/receipts --power-dir /path/to/power_logs \
  --envelope-json /path/to/operating_envelope_v1.json --host-alias-json /path/to/aliases.json \
  --output snapshot.json

# Run the offline 60 s vs 120 s telemetry cadence & progressive concurrency (24 -> 28 -> 32)
# thermal hysteresis comparison suite (strict JSON output; zero live mutations)
PYTHONPATH=src python3 -m qbm_thermal_twin cadence-sim

# Run the offline predictive admission & progressive recovery demo (strict JSON output)
PYTHONPATH=src python3 -m qbm_thermal_twin admission-sim

# Verify hermetic unit tests, type checks, and linter without leaving cache artifacts
mypy --strict --no-incremental --cache-dir=/dev/null src/ tests/
ruff check --no-cache .
PYTHONDONTWRITEBYTECODE=1 pytest -p no:cacheprovider -q
```

## 60 s vs 120 s Telemetry Cadence & Progressive Concurrency (`24 -> 28 -> 32`) Simulator

`qbm_thermal_twin.cadence_hysteresis` couples the calibrated 2-node RC thermal model across an 8-host synthetic compute fleet (`qbm-01`..`qbm-08`) and 4 synthetic rack-inlet probes (`hv-01`..`hv-04`, an alias for `inlet-01`..`inlet-04`, with `hv-01` quarantined fail-closed) to a fixed-rate non-overlapping telemetry poller and progressive concurrency hysteresis controller (`24 -> 28 -> 32`, `SIMULATED_OFFLINE_NO_LIVE_CLEARANCE`):

- **Why `60 s` cadence eliminates false-positive stale-telemetry trips:** Under back-to-back `68 s` slow-poll timeout faults (`2x 68 s`, healthy poll `4 s`), `120 s` cadence reaches `240.0 s` staleness (unmitigated peak `364.0 s`) and false-trips `STALE_TELEMETRY_ABORT` while all hosts remain thermally healthy (`< 70 °C`), whereas `60 s` cadence recovers at `200.0 s` peak telemetry age (`40.0 s` headroom below the immutable `240.0 s` ceiling) and completes `24 -> 28 -> 32` safely.
- **Immutable Safety Invariants Preserved:** `FRESHNESS_ABORT_CEILING_S = 240.0 s` (`3x 68 s` consecutive timeouts or collector outage still aborts at exactly `240.0 s`) and `HARD_STOP_CEILING_C = 85.0 °C` (severe overload latches `THERMAL_85C_ABORT` to `C = 0`). Both ceilings reject weakening fail-closed and are `python3 -O` safe.

## Predictive Thermal Admission & Progressive Recovery (`admission_guard`)

`qbm_thermal_twin.admission_guard` turns calibrated per-host RC parameters and caller-supplied telemetry into advisory concurrency caps (`0..max_slots`). It is a pure function with no sensor or actuator I/O (`simulation_only = True`, `live_actuator_writes = 0`).

```python
from qbm_thermal_twin import HostTelemetry, HostThermalProfile, plan_progressive_recovery

profiles = [HostThermalProfile("host-a"), HostThermalProfile("host-b", max_slots=2)]
telemetry = [HostTelemetry("host-a", age_s=4.0, t_die_c=45.0, t_chassis_c=43.0,
                           t_amb_c=24.0, rpm=5600.0)]
plan = plan_progressive_recovery(profiles, telemetry, now_s=1000.0)
plan.concurrency_caps()  # {'host-a': 0, 'host-b': 0}: host-a must soak, host-b has no data
# Next cycle: pass states=tuple(plan.next_states().values()) with newer samples.
```

| Gate | Rule (defaults) | Result |
|---|---|---|
| Telemetry freshness | missing, non-finite, `rpm <= 0` or `rpm > 30,000`, age `< 0` or `> 90 s`, or a clock moving backwards | `ADMIT_ZERO` / `HOLD_STALE_TELEMETRY`, shed |
| Observed ceiling | die or chassis `>= 80 °C` (`85 °C` minus `5 °C` margin) | `DENY_OBSERVED_CEILING`, shed |
| Predicted ceiling | exact 2-node peak over `300 s` above `80 °C` | `DENY_PREDICTED_CEILING`; shed if current load, hold if only the `+1` step |
| Re-arm hysteresis | die `<= 70 °C` **and** chassis `<= 65 °C` for `120 s` of sample time | step up by exactly `+1` |

Recovery runs `RECONTAINED -> CANARY_1 -> STEP_2 -> STEADY` (3 or more slots); any shed goes to `COOLDOWN_SHED` (0 slots) and needs a full new soak from samples taken after it. `hard_ceiling_c` can be lowered but never raised above `85.0 °C`.

**Limits:** power is modelled as `idle + slots * per_slot`, the observed fan RPM and ambient are held constant, and a plan certifies only its horizon. The chassis node is latent in the calibration (`MT-04`), so a measured chassis temperature is not a validated input for it. Outputs are advisory and grant no live clearance.

## Leak-Free 8-Fold LONO Validation Summary

Missing pre-Phase2 RPM telemetry (`qbm-05`, `MT-06`) is stored as `null` in the bundled snapshot and imputed strictly inside each LONO training fold from measured training-fold hosts only (zero held-out host leakage):

- **2-Node RC (Die + Latent Slow Node):** 8-fold LONO RMSE = **`4.044 °C`** (MAE `3.277 °C`, empirical 95% PI `[-8.27, +7.47] °C`, symmetric 95% abs bound `±7.88 °C`, `n = 267`).
- **1-Node RC Baseline:** 8-fold LONO RMSE = **`7.512 °C`** (2-node reduces LONO RMSE by **`46.2%`**).
- **Scientific Scope:** The 2-node RC fit is quantitatively consistent with the heat-soak hypothesis under unmeasured live burst RPM (`MT-01`) and unmeasured physical chassis temperature (`MT-04`), and supports rather than directly proves that mechanism.

## Outputs

- `thermal_twin_report.json` — Strict JSON (`allow_nan=False`) containing measured telemetry provenance, missing-telemetry gaps, 1-node vs 2-node 8-fold LONO CV metrics, calibrated physical parameters, all 17 offline scenario trajectories, and the Time-to-85°C parametric sweep (every simulated item explicitly labeled `SIMULATED_OFFLINE_NO_LIVE_CLEARANCE`).
- `THERMAL_TWIN_MEMO.md` — Engineering memo covering the `05:22:32Z` forensic reconstruction, explicit missing/unmeasured telemetry inventory (`MT-01`..`MT-07`), LONO CV tables, and Group (a) vs Group (b) scenario comparisons.
- `thermal_twin_report.html` — Standalone zero-network pure-SVG HTML report (strict `default-src 'none'; base-uri 'none'; form-action 'none'` CSP) plotting thermal trajectories, Time-to-85°C curves, and 8-fold LONO parity.

## License

Apache License 2.0 — see [LICENSE](LICENSE). Copyright 2026 Boylenet Labs.
