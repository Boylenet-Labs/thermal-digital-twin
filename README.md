# Proposal F2 — QBM1250 Lumped-Capacitance RC Thermal Digital Twin (`qbm-thermal-twin`)

> **NON-CLEARANCE NOTICE:** `SIMULATED_OFFLINE_NO_LIVE_CLEARANCE` — Strictly offline pure-stdlib simulation (`live_mutations = 0`, `live_clearance_granted = False`, `electrical_clearance = NOT_GRANTED`). Simulation results NEVER grant live electrical or thermal clearance. The `85.0 °C` hardware stop ceiling is immutable and can never be weakened.

Pure Python standard-library (zero `numpy`/`scipy`/external runtime dependencies) 1-node & 2-node (CPU die + chassis heat-soak) RC thermal digital twin calibrated against real read-only Boylenet QBM1250 telemetry (`2026-12-25T00:22Z–05:22Z`, including the `05:22:32Z` Q74-48 thermal trip).

## Governing Physics

$$C_{\text{die}}\,\frac{dT_{\text{die}}}{dt} = P_{\text{pkg}}(t) - \frac{T_{\text{die}} - T_{\text{ch}}}{R_{\text{dc}}} - \frac{T_{\text{die}} - T_{\text{amb}}}{R_{\text{da}}(\text{RPM})}$$

$$C_{\text{ch}}\,\frac{dT_{\text{ch}}}{dt} = \frac{T_{\text{die}} - T_{\text{ch}}}{R_{\text{dc}}} - \frac{T_{\text{ch}} - T_{\text{amb}}}{R_{\text{ca}}(\text{RPM})}$$

$$R_{\text{th}}(\text{RPM}) = R_{\infty} + R_0 \cdot \left(\frac{\text{RPM}_{\text{ref}}}{\max(\text{RPM}, \text{RPM}_{\min})}\right)^{\alpha}$$

## Quickstart

```bash
# Verify SHA-256 artifact integrity on the released files first
sha256sum -c SHA256SUMS.txt

# Run full hermetic calibration, 8-fold LONO CV, scenario suite, and generate JSON/MD/HTML reports
# (writes a fresh generated_utc timestamp, so use a separate output directory to keep SHA256SUMS.txt valid)
PYTHONPATH=src python3 -m qbm_thermal_twin report --output-dir out/

# Optional local read-only re-extraction (all three source paths are required explicit arguments)
PYTHONPATH=src python3 -m qbm_thermal_twin extract \
  --wave6-dir /path/to/receipts --power-dir /path/to/power_logs \
  --envelope-json /path/to/operating_envelope_v1.json --output snapshot.json

# Verify hermetic unit tests, type checks, and linter without leaving cache artifacts
mypy --strict --no-incremental --cache-dir=/dev/null src/ tests/
ruff check --no-cache .
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src pytest -p no:cacheprovider -q
```

## Leak-Free 8-Fold LONO Validation Summary

Missing pre-Phase2 RPM telemetry (`bm-qbm01`, `MT-06`) is stored as `null` in the bundled snapshot and imputed strictly inside each LONO training fold from measured training-fold hosts only (zero held-out host leakage):

- **2-Node RC (Die + Latent Slow Node):** 8-fold LONO RMSE = **`4.044 °C`** (MAE `3.277 °C`, empirical 95% PI `[-8.27, +7.47] °C`, symmetric 95% abs bound `±7.88 °C`, `n = 267`).
- **1-Node RC Baseline:** 8-fold LONO RMSE = **`7.512 °C`** (2-node reduces LONO RMSE by **`46.2%`**).
- **Scientific Scope:** The 2-node RC fit is quantitatively consistent with the heat-soak hypothesis under unmeasured live burst RPM (`MT-01`) and unmeasured physical chassis temperature (`MT-04`), and supports rather than directly proves that mechanism.

## Outputs

- `thermal_twin_report.json` — Strict JSON (`allow_nan=False`) containing measured telemetry provenance, missing-telemetry gaps, 1-node vs 2-node 8-fold LONO CV metrics, calibrated physical parameters, all 17 offline scenario trajectories, and the Time-to-85°C parametric sweep (every simulated item explicitly labeled `SIMULATED_OFFLINE_NO_LIVE_CLEARANCE`).
- `THERMAL_TWIN_MEMO.md` — Engineering memo covering the `05:22:32Z` forensic reconstruction, explicit missing/unmeasured telemetry inventory (`MT-01`..`MT-07`), LONO CV tables, and Group (a) vs Group (b) scenario comparisons.
- `thermal_twin_report.html` — Standalone zero-network pure-SVG HTML report (strict `default-src 'none'; base-uri 'none'; form-action 'none'` CSP) plotting thermal trajectories, Time-to-85°C curves, and 8-fold LONO parity.

## License

Apache License 2.0 — see [LICENSE](LICENSE). Copyright 2026 Boylenet Labs.
