# Proposal F2 — QBM1250 Lumped-Capacitance RC Thermal Digital Twin (Engineering Memo)

> **NON-CLEARANCE CLASSIFICATION:** `SIMULATED_OFFLINE_NO_LIVE_CLEARANCE`  
> **Live Mutations:** `0` | **Electrical Clearance:** `NOT_GRANTED` | **Immutable Hardware Ceiling:** `85.0 °C` (NEVER weakened)  
> **Strictly Offline Simulation:** Every simulated temperature, trajectory, and time-to-85 °C projection below is offline-modeled and NEVER grants live thermal or electrical clearance.

---

## 1. Executive Summary

On `2026-12-25T05:22:32Z`, the Boylenet thermal guard (`thermal-guard.service`) executed an automatic emergency thermal recontainment across all 8 Dell QBM1250 bare-metal hosts (`48 -> 0` runners, `kill_internal_s = 15.045 s`, `clean_f1_zero = True`) after a 16-shard CI burst was dispatched (`C=16`, 2 slots/host) under `FanCtrlOvrd=Disabled` (`pwm1=128`, BIOS idle `~1,680 RPM`). Three hosts simultaneously breached the `85.0 °C` hard ceiling: **`qbm-05` (`90.0 °C`)**, **`qbm-06` (`86.0 °C`)**, and **`qbm-04` (`85.0 °C`)**.

This pure-Python-stdlib thermal digital twin calibrates a **2-node lumped-capacitance RC network (CPU die + chassis heat-soak)** against **`267` real measured QBM1250 temperature observations** paired with 12-second RAPL package power telemetry across all 8 physical hosts and both measured fan regimes (`~5,600 RPM` and `~1,680 RPM`), validated via strict **8-fold Leave-One-Node-Out (LONO) cross-validation** and an additional external holdout on the 17.6-minute `F1` (`C=1`) soak (`n = 63` observations on `qbm-01`, which also appears in calibration):

- **2-Node LONO Cross-Validation (`n = 267` unseen-host points):** RMSE = **`4.044 °C`**, MAE = **`3.277 °C`**, Max Abs Error = **`11.08 °C`**, 95% Empirical PI = **`[-8.27, +7.47] °C`** (symmetric 95% abs bound **`±7.88 °C`**).
- **2-Node vs 1-Node LONO Comparison:** Adding the chassis heat-soak node (`C_ch = 1002.5 J/K`) cuts 8-fold LONO RMSE by **`46.2%`** (`7.512 °C` 1-node -> `4.044 °C` 2-node), consistent with two distinct thermal time scales: a fast die transient (`tau_fast ≈ 2.2 s`) riding atop a slow chassis heat-soak (`tau_slow ≈ 3385 s`). On the single-host `F1` (`C=1`) holdout, 1-node RMSE is lower than 2-node (`6.393 °C` 2-node vs `5.648 °C` 1-node; note `qbm-01` is also in the calibration set, so this holdout is not host-unseen).
- **Heat-Soak Hypothesis Assessment (`05:22:32Z` Trip):** Measured settled idle temperatures at `03:31Z` (`~1,680 RPM`) were `58-62 °C` compared with `48-52 °C` pre-Phase2 across the 7 `pwm1=255` (`~5,600 RPM`) hosts. In the calibrated 2-node RC model, steady-state `11.5 W, 25 °C` idle rises by **`+13.6 °C`** (`46.2 °C` -> `59.8 °C`), which is quantitatively consistent with the hypothesis that elevated pre-burst heat-soak left reduced headroom before the `70-80 W` simultaneous 2-slot RAPL burst pushed `qbm-05`, `qbm-06`, and `qbm-04` over `85.0 °C` in `< 25 s`. Because live burst fan RPM (`MT-01`) and physical chassis temperature (`MT-04`) were unmeasured, this model fit supports — rather than directly proves — that mechanism.

---

## 2. Real Measured Telemetry & `05:22:32Z` Forensic Evidence (Read-Only)

### 2.1 Measured `05:21:49Z`-`05:22:32Z` Thermal Trip Evidence
*(All values below are **MEASURED** from on-disk receipts & `power_telemetry.jsonl`; unavailable points are marked `UNMEASURED`.)*
*Host (`qbm-NN`) and inlet-sensor (`inlet-NN`) identifiers are pseudonyms.*

| Host | Phase2 Post RPM (`pwm1=128`) | Burst RPM | Settled Idle `03:31Z` | Pre `05:21:49Z` Temp | Heartbeat `05:21:59Z` | Breach `~05:22:15Z` | `P_pkg` `21:49` -> `22:01` -> `22:13` -> `22:25Z` (W) |
|---|---:|---|---:|---|---:|---|---:|
| `qbm-01` | `1691` | `UNMEASURED` | `59.0 °C` | `UNMEASURED` | `65.0 °C` | `UNMEASURED (<85.0 °C)` | `11.3 -> 18.5 -> 63.4 -> 39.8` |
| `qbm-02` | `1686` | `UNMEASURED` | `62.0 °C` | `UNMEASURED` | `81.0 °C` | `UNMEASURED (<85.0 °C)` | `11.7 -> 40.0 -> 64.2 -> 52.7` |
| `qbm-03` | `1671` | `UNMEASURED` | `59.0 °C` | `UNMEASURED` | `69.0 °C` | `UNMEASURED (<85.0 °C)` | `11.9 -> 29.5 -> 46.5 -> 56.0` |
| `qbm-04` | `1684` | `UNMEASURED` | `59.0 °C` | `UNMEASURED` | `80.0 °C` | **85.0 °C (BREACH)** | `11.4 -> 45.1 -> 69.8 -> 56.8` |
| `qbm-05` | `1671` | `UNMEASURED` | `62.0 °C` | `UNMEASURED` | `84.0 °C` | **90.0 °C (BREACH)** | `12.3 -> 45.5 -> 79.7 -> 48.7` |
| `qbm-06` | `1673` | `UNMEASURED` | `58.0 °C` | `UNMEASURED` | `82.0 °C` | **86.0 °C (BREACH)** | `11.4 -> 41.5 -> 51.9 -> 37.7` |
| `qbm-07` | `1689` | `UNMEASURED` | `59.0 °C` | `UNMEASURED` | `74.0 °C` | `UNMEASURED (<85.0 °C)` | `10.8 -> 32.2 -> 72.0 -> 48.1` |
| `qbm-08` | `1673` | `UNMEASURED` | `58.0 °C` | `UNMEASURED` | `79.0 °C` | `UNMEASURED (<85.0 °C)` | `11.0 -> 42.6 -> 61.5 -> 52.8` |

- **Aggregate QBM8 RAPL Burst:** Package power jumped from `91.8 W` (`05:21:49Z`) -> `294.9 W` (`05:22:01Z`) -> **`508.8 W`** (`05:22:13Z` peak; PSYS `827.9 W`).
- **Ambient Proxy (`05:21:59Z`):** Valid rack-inlet probes (`inlet-02=23 °C`, `inlet-03=25 °C`, `inlet-04=26 °C`) mean = **`24.67 °C`** (`inlet-01=-3.0 °C` faulty probe quarantined).

### 2.2 Explicit Missing / Unmeasured Telemetry Inventory

| Gap ID | Signal | Status | Impact & Handling in Twin |
|---|---|---|---|
| `MT-01` | Live fan1_input RPM during 2026-12-25T05:21:59Z-05:22:32Z thermal trip burst | `UNMEASURED` | Unknown whether Dell BIOS EC began ramping fans above ~1,680 RPM during the ~25 s burst before the 85 C trip. Calibration models Q74_trip at post-Phase2 measured ~1,680 RPM; scenario simulator explicitly compares locked 1,680 RPM vs dynamic Auto-EC ramp. |
| `MT-02` | Exact ~05:22:15Z breach-poll and 05:22:32Z receipt-write temps for 5 non-breaching QBMs (qbm-01, qbm-02, qbm-03, qbm-07, qbm-08) | `UNMEASURED_LEFT_CENSORED_BELOW_85C` | THERMAL_RECONTAINMENT_RECEIPT.json logs only hosts >= 85.0 C at the ~05:22:15Z breach poll (qbm-04=85.0, qbm-05=90.0, qbm-06=86.0); values at ~05:22:15Z are left-censored (< 85.0 C). Temps at the later 05:22:32Z receipt-write timestamp (~16.5 s later, after kill_internal_s=15.045 s) are unmeasured with no established threshold bound. Marked null/UNMEASURED_LEFT_CENSORED_BELOW_85C for ~05:22:15Z only and excluded from point MSE at 05:22:15Z rather than imputed; 05:22:32Z is treated as unmeasured (no bound assumed). |
| `MT-03` | Pre-burst 05:21:49Z die temps and 05:24Z per-host cooldown receipt | `UNMEASURED_OVERWRITTEN_HEARTBEAT` | THERMAL_GUARD_HEARTBEAT.json overwrites in place every 15 s; 05:24Z 60-64 C recovery is summary-only in operator log. Pre-burst 05:21:49Z marked null; ODE initializes causally from measured 05:18-05:21:49Z RAPL idle power without peeking at 05:21:59Z temp. |
| `MT-04` | Direct per-QBM intake ambient probe and physical chassis temperature T_ch | `UNMEASURED_PROXIED_BY_INLET_SENSOR` | No direct thermal probe on QBM1250 shelf intake or chassis metal; inlet-01 reads faulty -3.0 C, and Q69/Q70/Q71 traces omit inlet fields. inlet-01=-3.0 C quarantined; T_amb uses mean of valid inlet-02/03/04 rack-inlet probes (24.0-26.7 C) where logged and a fixed 24.0 C proxy for Q69/Q70/Q71; T_ch treated as an unobserved latent RC state. |
| `MT-05` | Sub-second instantaneous CPU package power P_pkg(t) | `UNMEASURED_12S_INTERVAL_AVERAGED` | power_telemetry.jsonl polls intel-rapl every 12 s (interval average) while thermal_zone*/temp is an instantaneous point read, introducing an unquantified burst-aliasing component that cannot be separated from model error without sub-second power telemetry. Interval averages centered at midpoint (t_k - 6 s) with linear interpolation; total out-of-sample uncertainty quantified via 8-fold LONO 95% PI. |
| `MT-06` | Intermediate QBM1250 RPM points (~3,200 & ~4,500 RPM) and qbm-05 pre-Phase2 5,600 RPM tach reading | `UNMEASURED_INTERPOLATED_POWER_LAW` | Only pwm1=255 (~5,600 RPM) and pwm1=128 (~1,680 RPM) were measured on QBM1250; qbm-05 was already FanCtrlOvrd=Disabled before Phase2 started. qbm-05 5600-RPM baseline is stored as rpm=null (rpm_measured=False) and imputed strictly inside each calibration/LONO training fold from measured training-fold hosts (full 7-host measured mean 5,601.71 RPM); intermediate RPMs follow power-law R_th(RPM) interpolation. |
| `MT-07` | Direct QBM wall-plug AC power & rack circuit A / circuit B clamp-meter RMS amps | `UNMEASURED_ELECTRICAL_CLEARANCE_NOT_GRANTED` | RAPL package/PSYS omits external brick losses; circuit RMS amps remain UNKNOWN. Strictly offline thermal simulation only; EVERY simulated output carries SIMULATED_OFFLINE_NO_LIVE_CLEARANCE and live_clearance_granted=False. |

---

## 3. Lumped-Capacitance RC Thermal Model & Calibrated QBM1250 Parameters

### 3.1 Governing ODEs (RK4 Pure-Stdlib Integrator)
$$C_{\text{die}} \frac{dT_{\text{die}}}{dt} = P_{\text{pkg}}(t) - \frac{T_{\text{die}} - T_{\text{ch}}}{R_{\text{dc}}} - \frac{T_{\text{die}} - T_{\text{amb}}}{R_{\text{da}}(\text{RPM})}$$
$$C_{\text{ch}} \frac{dT_{\text{ch}}}{dt} = \frac{T_{\text{die}} - T_{\text{ch}}}{R_{\text{dc}}} - \frac{T_{\text{ch}} - T_{\text{amb}}}{R_{\text{ca}}(\text{RPM})}$$
$$R_{\text{th}}(\text{RPM}) = R_{\infty} + R_0 \cdot \left(\frac{\text{RPM}_{\text{ref}}}{\max(\text{RPM}, \text{RPM}_{\min})}\right)^{\alpha}, \quad \text{RPM}_{\text{ref}}=5600, \; \text{RPM}_{\min}=600$$

### 3.2 Full-Dataset Calibrated 2-Node Parameters (Nelder-Mead + Coordinate Descent)

| Parameter | Value | Physical Interpretation |
|---|---:|---|
| `C_die` | `4.0448 J/K` | CPU silicon die + IHS + TIM + coldplate mass |
| `C_ch` | `1002.52 J/K` | Unobserved latent slow-node capacitance (chassis/heatsink heat-soak; `MT-04`) |
| `R_dc` | `0.6216 K/W` | Die-to-heatsink/chassis conductive resistance |
| `R_da_inf` / `R_da_0` | `1.4384` / `0.7505 K/W` | Direct die-to-ambient bypass resistance asymptote & fan-sensitive term |
| `R_ca_inf` / `R_ca_0` | `9.9927` / `1.2115 K/W` | Chassis/heatsink-to-ambient convection asymptote & fan-sensitive term |
| `alpha` | `0.9615` | Forced-convection fan airflow exponent |

> **Parameter Identifiability Note:** With only two measured fan-speed regimes (`~1,680` and `~5,600 RPM`), individual split parameters are weakly identified: `R_ca_inf` (`9.993 K/W`) lies near its `10.0 K/W` optimization bound, and alternative optimizer starts trade off `alpha` against `R_da_0`/`R_ca_0` at nearly identical RMSE. Treat effective total resistance `R_ss(RPM)` and time constants below — rather than individual split terms — as the robust model outputs.

### 3.3 Effective Thermal Resistance & Time Constants vs Fan Speed (`SIMULATED_OFFLINE_NO_LIVE_CLEARANCE`)

| Fan RPM | Basis | `R_da` (K/W) | `R_ca` (K/W) | `R_ss` (K/W) | `R_fast` (K/W) | `tau_fast` (s) | `tau_slow` (s) | Idle `T_die` @ `11.5 W, 25 °C` (`SIMULATED`) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `1680` | `MEASURED_REGIME` | `3.827` | `13.848` | `3.026` | `0.535` | `2.16` | `3385` | `59.8 °C` |
| `3200` | `POWER_LAW_INTERPOLATED` | `2.724` | `12.068` | `2.242` | `0.506` | `2.04` | `2633` | `50.8 °C` |
| `4500` | `POWER_LAW_INTERPOLATED` | `2.364` | `11.488` | `1.978` | `0.492` | `1.99` | `2382` | `47.7 °C` |
| `5600` | `MEASURED_REGIME` | `2.189` | `11.204` | `1.847` | `0.484` | `1.95` | `2258` | `46.2 °C` |

---

## 4. Leave-One-Node-Out (LONO) Cross-Validation Results

### 4.1 1-Node vs 2-Node Overall Comparison (`n = 267` Real Observations, 8 Nodes)

| Model | Full-Fit RMSE | **LONO RMSE** | LONO MAE | LONO Max Abs | LONO Bias | LONO 95% Empirical PI | LONO ±95% Abs Bound | External `F1` Holdout (`n=63`) |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| **1-Node RC** | `7.422 °C` | `7.512 °C` | `6.394 °C` | `18.16 °C` | `-1.81 °C` | `[-13.01, +11.71] °C` | `±12.87 °C` | `5.648 °C` |
| **2-Node RC (Die + Chassis)** | **`3.858 °C`** | **`4.044 °C`** | **`3.277 °C`** | **`11.08 °C`** | `-0.03 °C` | **`[-8.27, +7.47] °C`** | **`±7.88 °C`** | `6.393 °C` |

> **Holdout Note:** The `F1` (`n=63`) soak uses `qbm-01`, which also appears in the calibration set, so it is not host-unseen. On that `C=1` soak, the 1-node model has lower RMSE than the 2-node model; the 2-node improvement is established on the 8-host, two-regime LONO CV (`n=267`).

### 4.2 Per-Held-Out-Node 2-Node LONO Breakdown (Fold-Local Imputation)

| Held-Out Host | Test `n` | Train-Fold `5600-RPM` Mean | LONO RMSE | LONO MAE | Max Abs Error | Bias | 95% Sym. Bound |
|---|---:|---:|---:|---:|---:|---:|---:|
| `qbm-01` | `43` | `5604.33` | `3.876 °C` | `3.209 °C` | `9.66 °C` | `-0.54 °C` | `±7.17 °C` |
| `qbm-02` | `43` | `5604.33` | `3.581 °C` | `2.837 °C` | `7.90 °C` | `+1.84 °C` | `±6.77 °C` |
| `qbm-03` | `43` | `5601.67` | `4.385 °C` | `3.625 °C` | `11.08 °C` | `+3.06 °C` | `±7.72 °C` |
| `qbm-04` | `44` | `5599.17` | `3.769 °C` | `2.997 °C` | `8.68 °C` | `+1.08 °C` | `±6.90 °C` |
| `qbm-05` | `24` | `5601.71` | `5.081 °C` | `4.202 °C` | `10.81 °C` | `-3.33 °C` | `±8.47 °C` |
| `qbm-06` | `24` | `5601.67` | `3.997 °C` | `3.347 °C` | `9.33 °C` | `-2.25 °C` | `±6.84 °C` |
| `qbm-07` | `23` | `5601.67` | `3.906 °C` | `3.113 °C` | `9.76 °C` | `-2.38 °C` | `±7.70 °C` |
| `qbm-08` | `23` | `5599.17` | `3.979 °C` | `3.237 °C` | `9.75 °C` | `-2.37 °C` | `±7.69 °C` |

> **Zero-Leakage Preprocessing Note:** `qbm-05`'s unmeasured pre-Phase2 `5,600 RPM` tach reading (`MT-06`) is stored as `null` in the dataset and imputed strictly inside each LONO training fold from measured training-fold hosts only (never using the held-out host's RPM).

### 4.3 Out-of-Sample 2-Node LONO Accuracy by Campaign Sub-Run

| Sub-Run | `n` | LONO RMSE | LONO MAE | Max Abs Error | Bias |
|---|---:|---:|---:|---:|---:|
| `Q69_c4` | `80` | `4.213 °C` | `3.473 °C` | `11.08 °C` | `+2.06 °C` |
| `Q70_c8` | `96` | `4.137 °C` | `3.431 °C` | `9.76 °C` | `-1.33 °C` |
| `Q71_c16` | `72` | `3.843 °C` | `2.975 °C` | `10.81 °C` | `-0.62 °C` |
| `Q74_act_idle` | `8` | `2.711 °C` | `2.371 °C` | `4.65 °C` | `+2.37 °C` |
| `Q74_trip_breach` | `3` | `5.525 °C` | `3.866 °C` | `9.33 °C` | `-2.36 °C` |
| `Q74_trip_hb` | `8` | `3.355 °C` | `2.870 °C` | `6.92 °C` | `-1.57 °C` |

> **Residual Error Sources & Measurement Aliasing Note:** `power_telemetry.jsonl` averages RAPL package energy over 12-second intervals while `/sys/class/thermal/thermal_zone*/temp` is an instantaneous point read. During bursty CI shards, this interval-vs-point sampling mismatch — together with unmodeled host-to-host TIM/airflow variance, proxied rack-inlet ambient (`MT-04`), unmeasured burst fan RPM (`MT-01`), and lumped 2-node structural approximation — likely contributes to the observed `4.044 °C` 8-fold LONO RMSE. Because sub-second RAPL power was not logged (`MT-05`), any aliasing floor cannot be independently validated or decomposed from model error using this dataset.

---

## 5. Offline Scenario Comparisons (`SIMULATED_OFFLINE_NO_LIVE_CLEARANCE`)

> **ALL VALUES IN THIS SECTION ARE `SIMULATED_OFFLINE_NO_LIVE_CLEARANCE` (`live_clearance_granted=False`).**  
> Immutable ceiling: `hard_stop_ceiling_c = 85.0 °C` across every scenario.

| Scenario | Concurrency | Fan Policy | Stagger | Pred. Gate | Init `T_die` | **Peak `T_die`** | Peak `T_ch` | Peak RPM | Breach `>=85°C`? | `t_85` (s) | Headroom to `85°C` | Provenance |
|---|---|---|---:|---|---:|---:|---:|---:|---|---:|---:|---|
| Locked 1680 RPM — Q74 C=16 Burst (qbm-05) | `C=16 (Q74 trip)` | `locked_1680` | `+0s` | `Off` | `59.8 °C` | **`94.1 °C`** | `59.8 °C` | `1680` | **YES (BREACH)** | `18.9 s` | `-9.1 °C` | `SIMULATED_OFFLINE_NO_LIVE_CLEARANCE` |
| Locked 1680 RPM — C=16 (Q71, 2 slots/host) | `C=16` | `locked_1680` | `+0s` | `Off` | `59.8 °C` | **`93.2 °C`** | `61.4 °C` | `1680` | **YES (BREACH)** | `15.8 s` | `-8.2 °C` | `SIMULATED_OFFLINE_NO_LIVE_CLEARANCE` |
| Locked 1680 RPM — C=8 (Q70, 1 slot/host) | `C=8` | `locked_1680` | `+0s` | `Off` | `59.8 °C` | **`79.9 °C`** | `60.5 °C` | `1680` | No (within ±7.9°C PI) | `NONE` | `+5.1 °C` | `SIMULATED_OFFLINE_NO_LIVE_CLEARANCE` |
| Locked 1680 RPM — C=4 (Q69, 1 slot/host) | `C=4` | `locked_1680` | `+0s` | `Off` | `59.8 °C` | **`79.7 °C`** | `62.1 °C` | `1680` | No (within ±7.9°C PI) | `NONE` | `+5.3 °C` | `SIMULATED_OFFLINE_NO_LIVE_CLEARANCE` |
| Locked 1680 RPM — C=1 (F1, 17.6 min long soak) | `C=1` | `locked_1680` | `+0s` | `Off` | `59.8 °C` | **`87.9 °C`** | `72.3 °C` | `1680` | **YES (BREACH)** | `885.1 s` | `-2.9 °C` | `SIMULATED_OFFLINE_NO_LIVE_CLEARANCE` |
| Ref Locked 5600 RPM — C=16 (Q71 baseline) | `C=16` | `locked_5600` | `+0s` | `Off` | `46.2 °C` | **`76.6 °C`** | `47.9 °C` | `5602` | No (simulated) | `NONE` | `+8.4 °C` | `SIMULATED_OFFLINE_NO_LIVE_CLEARANCE` |
| Ref Locked 5600 RPM — Q74 Burst counterfactual | `C=16 (Q74 trip)` | `locked_5600` | `+0s` | `Off` | `46.2 °C` | **`77.4 °C`** | `46.5 °C` | `5602` | No (within ±7.9°C PI) | `NONE` | `+7.6 °C` | `SIMULATED_OFFLINE_NO_LIVE_CLEARANCE` |
| Auto-EC (1680->3200->4500) — C=16 unstaggered | `C=16` | `auto_ec` | `+0s` | `Off` | `59.8 °C` | **`88.4 °C`** | `60.7 °C` | `4489` | **YES (BREACH)** | `17.5 s` | `-3.4 °C` | `SIMULATED_OFFLINE_NO_LIVE_CLEARANCE` |
| Auto-EC (1680->3200->4500) — C=8 | `C=8` | `auto_ec` | `+0s` | `Off` | `59.8 °C` | **`76.7 °C`** | `59.9 °C` | `4190` | No (simulated) | `NONE` | `+8.3 °C` | `SIMULATED_OFFLINE_NO_LIVE_CLEARANCE` |
| Auto-EC (1680->3200->4500) — C=4 | `C=4` | `auto_ec` | `+0s` | `Off` | `59.8 °C` | **`76.0 °C`** | `61.0 °C` | `4239` | No (simulated) | `NONE` | `+9.0 °C` | `SIMULATED_OFFLINE_NO_LIVE_CLEARANCE` |
| Auto-EC (1680->3200->4500) — C=1 (17.6 min soak) | `C=1` | `auto_ec` | `+0s` | `Off` | `59.8 °C` | **`79.6 °C`** | `67.3 °C` | `4497` | No (within ±7.9°C PI) | `NONE` | `+5.4 °C` | `SIMULATED_OFFLINE_NO_LIVE_CLEARANCE` |
| Auto-EC + Stagger +15s — C=16 | `C=16` | `auto_ec` | `+15s` | `Off` | `59.8 °C` | **`84.5 °C`** | `60.6 °C` | `4498` | No (within ±7.9°C PI) | `NONE` | `+0.5 °C` | `SIMULATED_OFFLINE_NO_LIVE_CLEARANCE` |
| Auto-EC + Stagger +30s — C=16 | `C=16` | `auto_ec` | `+30s` | `Off` | `59.8 °C` | **`81.7 °C`** | `60.6 °C` | `4494` | No (within ±7.9°C PI) | `NONE` | `+3.3 °C` | `SIMULATED_OFFLINE_NO_LIVE_CLEARANCE` |
| Auto-EC + Stagger +15s + Predictive Gate (75/82/85C) — C=16 | `C=16` | `auto_ec` | `+15s` | `75/82/85°C` | `59.8 °C` | **`74.7 °C`** | `60.0 °C` | `4144` | No (simulated) | `NONE` | `+10.3 °C` | `SIMULATED_OFFLINE_NO_LIVE_CLEARANCE` |
| Auto-EC + Stagger +30s + Predictive Gate (75/82/85C) — C=16 | `C=16` | `auto_ec` | `+30s` | `75/82/85°C` | `59.8 °C` | **`74.1 °C`** | `60.2 °C` | `3992` | No (simulated) | `NONE` | `+10.9 °C` | `SIMULATED_OFFLINE_NO_LIVE_CLEARANCE` |
| Auto-EC + Stagger +15s + Predictive Gate (75/82/85C) — Q74 Burst | `C=16 (Q74 trip)` | `auto_ec` | `+15s` | `75/82/85°C` | `59.8 °C` | **`73.3 °C`** | `59.2 °C` | `3992` | No (simulated) | `NONE` | `+11.7 °C` | `SIMULATED_OFFLINE_NO_LIVE_CLEARANCE` |
| Fail-safe: Locked 1680 RPM + Predictive Gate (75/82/85C) — C=16 | `C=16` | `locked_1680` | `+0s` | `75/82/85°C` | `59.8 °C` | **`73.5 °C`** | `60.2 °C` | `1680` | No (simulated) | `NONE` | `+11.5 °C` | `SIMULATED_OFFLINE_NO_LIVE_CLEARANCE` |

> **Predictive Gate Modeling Caveat:** Gated scenarios scale instantaneous dynamic power (`0.65x` admit cap / `0.35x` throttle) without extending total job duration; therefore they drop work relative to ungated runs and overstate fixed-work thermal headroom. Rows marked `within ±7.9°C PI` have simulated headroom smaller than the 2-node 95% empirical LONO error bound.

## 6. Simulated Time-to-85 °C Parametric Envelope (`SIMULATED_OFFLINE_NO_LIVE_CLEARANCE`)

Constant sustained RAPL package step from equilibrium idle (`11.5 W`, `T_amb = 25.0 °C`, `1,800 s` horizon). Each grid point records the first `>= 85.0 °C` crossing time (`first_85c_crossing_s`) and continues unmitigated RK4 integration through the full `1,800 s` horizon to report `unmitigated_horizon_peak_c` (`HARD_STOP_CEILING_C = 85.0 °C` remains immutable). Every entry is `SIMULATED_OFFLINE_NO_LIVE_CLEARANCE`.

| Sustained `P_pkg` (W) | `1,680 RPM` (`t_85` / `1800s peak`) | `3,200 RPM` (`t_85` / `1800s peak`) | `4,500 RPM` (`t_85` / `1800s peak`) | `5,600 RPM` (`t_85` / `1800s peak`) | Provenance |
|---:|---:|---:|---:|---:|---|
| `25 W` | `>1800 s (80.9°C; SS 100.7°C ≥85°C)` | `>1800 s (69.2°C; SS 81.1°C)` | `>1800 s (65.0°C; SS 74.5°C)` | `>1800 s (62.9°C; SS 71.2°C)` | `SIMULATED_OFFLINE_NO_LIVE_CLEARANCE` |
| `30 W` | **`1370.4 s`** (`88.7°C`) | `>1800 s (76.0°C; SS 92.3°C ≥85°C)` | `>1800 s (71.4°C; SS 84.3°C)` | `>1800 s (69.0°C; SS 80.4°C)` | `SIMULATED_OFFLINE_NO_LIVE_CLEARANCE` |
| `35 W` | **`826.9 s`** (`96.5°C`) | `>1800 s (82.9°C; SS 103.5°C ≥85°C)` | `>1800 s (77.8°C; SS 94.2°C ≥85°C)` | `>1800 s (75.2°C; SS 89.6°C ≥85°C)` | `SIMULATED_OFFLINE_NO_LIVE_CLEARANCE` |
| `40 W` | **`515.8 s`** (`104.3°C`) | **`1348.6 s`** (`89.7°C`) | `>1800 s (84.2°C; SS 104.1°C ≥85°C)` | `>1800 s (81.3°C; SS 98.9°C ≥85°C)` | `SIMULATED_OFFLINE_NO_LIVE_CLEARANCE` |
| `45 W` | **`313.4 s`** (`112.1°C`) | **`930.8 s`** (`96.5°C`) | **`1289.5 s`** (`90.6°C`) | **`1540.9 s`** (`87.5°C`) | `SIMULATED_OFFLINE_NO_LIVE_CLEARANCE` |
| `50 W` | **`171.0 s`** (`119.9°C`) | **`659.3 s`** (`103.3°C`) | **`922.2 s`** (`97.0°C`) | **`1096.0 s`** (`93.7°C`) | `SIMULATED_OFFLINE_NO_LIVE_CLEARANCE` |
| `55 W` | **`65.3 s`** (`127.7°C`) | **`467.8 s`** (`110.1°C`) | **`673.5 s`** (`103.4°C`) | **`804.7 s`** (`99.8°C`) | `SIMULATED_OFFLINE_NO_LIVE_CLEARANCE` |
| `60 W` | **`7.4 s`** (`135.5°C`) | **`325.1 s`** (`117.0°C`) | **`493.1 s`** (`109.8°C`) | **`597.5 s`** (`106.0°C`) | `SIMULATED_OFFLINE_NO_LIVE_CLEARANCE` |
| `65 W` | **`4.6 s`** (`143.3°C`) | **`214.5 s`** (`123.8°C`) | **`355.8 s`** (`116.2°C`) | **`442.0 s`** (`112.1°C`) | `SIMULATED_OFFLINE_NO_LIVE_CLEARANCE` |
| `70 W` | **`3.5 s`** (`151.1°C`) | **`126.2 s`** (`130.6°C`) | **`247.7 s`** (`122.6°C`) | **`320.8 s`** (`118.3°C`) | `SIMULATED_OFFLINE_NO_LIVE_CLEARANCE` |
| `75 W` | **`2.9 s`** (`158.9°C`) | **`54.1 s`** (`137.4°C`) | **`160.3 s`** (`129.0°C`) | **`223.4 s`** (`124.5°C`) | `SIMULATED_OFFLINE_NO_LIVE_CLEARANCE` |
| `80 W` | **`2.5 s`** (`166.7°C`) | **`8.2 s`** (`144.3°C`) | **`88.1 s`** (`135.4°C`) | **`143.5 s`** (`130.6°C`) | `SIMULATED_OFFLINE_NO_LIVE_CLEARANCE` |

---

## 7. Engineering Conclusions & Prerequisites Before Any Live Change

1. **Model-Based Consistency with Heat-Soak Hypothesis (Not Direct Causal Proof):** The calibrated 2-node RC fit is quantitatively consistent with the hypothesis that operating at `pwm1=128` (`~1,680 RPM`) raises the pre-burst thermal floor (`+13.6 °C` modeled at `11.5 W, 25 °C`, consuming `~35%` of the `38.8 °C` modeled headroom between `46.2 °C` and `85.0 °C`) so that under a constant-RPM assumption a simultaneous 2-slot `C=16` burst (`70-80 W`) crosses `85.0 °C` in `~15-25 s` (and long 17-minute `C=1` loads continue climbing as the latent slow node warms). However, because live burst fan RPM (`MT-01`), physical chassis temperature (`MT-04`), and sub-second power (`MT-05`) were unmeasured during the `05:22:32Z` incident, this model supports — rather than directly proves — that mechanism and cannot distinguish locked fan speed from delayed EC spin-up without direct canary tachometer logging.
2. **Mitigation Synergy (Offline Simulation Only):** Pairing an Auto-EC fan ramp (`1,680 -> 3,200 -> 4,500 RPM`) with `+15 s` / `+30 s` slot staggering AND a predictive hysteresis gate (`75 °C` admit cap / `82 °C` throttle / immutable `85.0 °C` hard stop) keeps simulated `C=16` peak die temperatures below `85.0 °C` while preserving quiet `1,680 RPM` idle (caveat: gated runs reduce instantaneous power without extending job duration, and margins must be weighed against the `±7.88 °C` 95% LONO error bound).
3. **Strict Non-Clearance Boundary:** Simulation alone **NEVER** grants live thermal or electrical clearance. Before re-enabling any compute runners, the Operator must still: (a) complete rack circuit A / circuit B clamp-meter RMS amp verification (`ELECTRICAL_CLEARANCE`), (b) verify whether Dell EC actually ramps `fan1_input` above `1,680 RPM` under single-host canary load (`MT-01`), and (c) preserve the immutable `85.0 °C` hard stop in `thermal-guard.service`.
