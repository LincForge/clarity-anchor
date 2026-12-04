# Clarity-Anchor v2 Physics Upgrade Summary (Wave 1)

Generated reproducibly by `uv run python -m clarity_anchor.run_v2` from:
- `results/v2_knudsen_delta.json` — Legacy mass-weighted vs Knudsen effusion ($\gamma = 0$ and $\gamma = 1$) across altitudes, solar activity, and F1–F7
- `results/v2_f107_sweep.json` — Solar activity sweep (`F10.7 = 70 / 150 / 220`, `ap = 15`) across `300–600 km`
- `results/v2_pumping_sensitivity.json` — Gauge ion-pumping depression $C_o/(C_o + S_{g,i})$ for `2 / 6 / 8 mm` orifices (static & drifting $S_g$)
- `results/v2_dynamic_orbit_benchmark.json` — Head-to-head legacy `J2` endpoint $\Delta E$ vs full-force batch WLS dynamic arc fit (`400 / 500 / 600 km`, quiet + 5× storm)

NASA OCC / SBIR benchmark thresholds: **accuracy ≤ 20%**, **precision ≤ 10%**, **resolution ≤ 30 s**.

## 1. Bug #1 Fix: Legacy Mass-Weighted vs Knudsen Effusion ($1/\sqrt{m_j}$)

Legacy `gauge.composition_factor()` weighted ionization sensitivities by mass fraction, omitting the free-molecular Knudsen effusion factor $1/\sqrt{m_j}$ (underestimating helium sensitivity by $\sqrt{m_{\text{N}_2}/m_{\text{He}}} = 2.646\times$). Below are both the **absolute raw sensitivity ratio** (uncalibrated ground-transfer error) and the **closed-loop orbit-anchored F1–F7 metrics**.

### 1a. Altitude × Solar Activity (Good POD, 1-Orbit Arcs, 14 Days, $\varepsilon_B = 0$)

| F10.7 | h (km) | Mean He / O / N₂ frac | Raw gain $\gamma=0$/legacy | Raw gain $\gamma=1$/legacy | Legacy acc / prec | Knudsen $\gamma=0$ acc / prec | Knudsen $\gamma=1$ acc / prec | Legacy $\bar{g}$ span | Knudsen $\gamma=0$ $\bar{g}$ span |
|---|---|---|---|---|---|---|---|---|---|
| 70 | 300 | 0.4% / 79.2% / 19.0% | **1.245×** | **1.129×** | 0.05% / 1.66% | 0.09% / 0.60% | 0.03% / 0.66% | 0.59% | 0.13% |
| 70 | 400 | 2.7% / 92.5% / 4.5% | **1.313×** | **1.170×** | 0.47% / 1.68% | 0.41% / 1.06% | 0.41% / 1.15% | 0.38% | 0.17% |
| 70 | 500 | 12.5% / 86.1% / 1.0% | **1.370×** | **1.224×** | 2.28% / 5.50% | 1.75% / 3.83% | 1.64% / 3.57% | 1.43% | 0.96% |
| 70 | 600 | 37.8% / 60.1% / 0.2% | **1.542×** | **1.410×** | 3.48% / 17.66% | 1.17% / 11.71% | 0.72% / 10.76% | 4.87% | 2.91% |
| 150 | 300 | 0.1% / 71.3% / 27.3% | **1.215×** | **1.113×** | 0.14% / 1.53% | 0.08% / 0.55% | 0.02% / 0.58% | 1.54% | 0.36% |
| 150 | 400 | 0.7% / 89.7% / 9.4% | **1.287×** | **1.152×** | 0.04% / 1.13% | 0.10% / 0.58% | 0.07% / 0.64% | 0.18% | 0.04% |
| 150 | 500 | 2.3% / 94.4% / 3.2% | **1.317×** | **1.171×** | 0.34% / 1.32% | 0.30% / 0.98% | 0.30% / 1.03% | 0.28% | 0.14% |
| 150 | 600 | 7.1% / 91.8% / 1.1% | **1.342×** | **1.193×** | 1.50% / 2.89% | 1.29% / 2.23% | 1.25% / 2.16% | 0.79% | 0.52% |
| 220 | 300 | 0.1% / 66.4% / 32.6% | **1.198×** | **1.103×** | 0.19% / 1.46% | 0.08% / 0.53% | 0.03% / 0.56% | 4.19% | 1.01% |
| 220 | 400 | 0.3% / 87.5% / 12.0% | **1.276×** | **1.145×** | 0.01% / 1.10% | 0.06% / 0.51% | 0.03% / 0.55% | 0.22% | 0.04% |
| 220 | 500 | 1.0% / 94.1% / 4.8% | **1.307×** | **1.163×** | 0.13% / 0.94% | 0.13% / 0.65% | 0.12% / 0.70% | 0.16% | 0.04% |
| 220 | 600 | 2.8% / 95.3% / 1.9% | **1.324×** | **1.175×** | 0.50% / 1.38% | 0.42% / 1.11% | 0.42% / 1.13% | 0.32% | 0.17% |

### 1b. F1–F7 Scenario Delta (`F10.7 = 150`, Nominal)

| Scenario Cell | Legacy acc / prec / conv | Knudsen $\gamma=0$ acc / prec / conv | Knudsen $\gamma=1$ acc / prec / conv | $\Delta$ prec ($\gamma=0$) | $\Delta$ prec ($\gamma=1$) |
|---|---|---|---|---|---|
| `F1|h=300|good|n=1` | 0.14% / 1.53% / 0.06 d | 0.08% / 0.55% / 0.06 d | 0.02% / 0.58% / 0.06 d | -0.99 pp | -0.96 pp |
| `F1|h=400|good|n=1` | 0.04% / 1.13% / 0.06 d | 0.10% / 0.58% / 0.06 d | 0.07% / 0.64% / 0.06 d | -0.55 pp | -0.49 pp |
| `F1|h=500|good|n=1` | 0.34% / 1.32% / 0.07 d | 0.30% / 0.98% / 0.07 d | 0.30% / 1.03% / 0.07 d | -0.34 pp | -0.29 pp |
| `F1|h=600|good|n=1` | 1.50% / 2.89% / 0.47 d | 1.29% / 2.23% / 0.47 d | 1.25% / 2.16% / 0.47 d | -0.66 pp | -0.73 pp |
| `F2|h=400|good|n=1|eps=0.10` | 9.13% / 1.03% / 0.06 d | 9.18% / 0.53% / 0.06 d | 9.16% / 0.58% / 0.06 d | -0.50 pp | -0.44 pp |
| `F3|h=400|good|n=1` | 0.04% / 1.13% / 0.06 d | 0.10% / 0.58% / 0.06 d | 0.07% / 0.64% / 0.06 d | -0.55 pp | -0.49 pp |
| `F3|h=400|good|n=1|eps=0.05` | 4.80% / 1.08% / 0.06 d | 4.86% / 0.55% / 0.06 d | 4.83% / 0.61% / 0.06 d | -0.53 pp | -0.47 pp |
| `F3|h=400|good|n=1|eps=0.10` | 9.13% / 1.03% / 0.06 d | 9.18% / 0.53% / 0.06 d | 9.16% / 0.58% / 0.06 d | -0.50 pp | -0.44 pp |
| `F3|h=400|good|n=1|eps=0.20` | 16.70% / 0.94% / 0.06 d | 16.75% / 0.48% / 0.06 d | 16.73% / 0.54% / 0.06 d | -0.46 pp | -0.41 pp |
| `F4|h=400|good|n=1` | 0.04% / 1.13% / 0.06 d | 0.10% / 0.58% / 0.06 d | 0.07% / 0.64% / 0.06 d | -0.55 pp | -0.49 pp |
| `F4|h=400|good|n=10` | 0.15% / 1.30% / 0.64 d | 0.21% / 0.86% / 0.64 d | 0.19% / 0.90% / 0.64 d | -0.44 pp | -0.40 pp |
| `F4|h=400|cots|n=1` | 0.23% / 1.27% / 0.06 d | 0.29% / 0.82% / 0.06 d | 0.27% / 0.86% / 0.06 d | -0.45 pp | -0.40 pp |
| `F4|h=400|cots|n=10` | 0.21% / 1.29% / 0.64 d | 0.27% / 0.85% / 0.64 d | 0.24% / 0.89% / 0.64 d | -0.45 pp | -0.40 pp |
| `F4|h=500|good|n=1` | 0.34% / 1.32% / 0.07 d | 0.30% / 0.98% / 0.07 d | 0.30% / 1.03% / 0.07 d | -0.34 pp | -0.29 pp |
| `F4|h=500|good|n=10` | 0.32% / 1.41% / 0.66 d | 0.29% / 1.09% / 0.66 d | 0.28% / 1.13% / 0.66 d | -0.32 pp | -0.28 pp |
| `F4|h=500|cots|n=1` | 0.91% / 1.68% / 0.20 d | 0.86% / 1.42% / 0.20 d | 0.86% / 1.45% / 0.20 d | -0.25 pp | -0.22 pp |
| `F4|h=500|cots|n=10` | 0.55% / 1.58% / 0.66 d | 0.51% / 1.31% / 0.66 d | 0.51% / 1.34% / 0.66 d | -0.27 pp | -0.24 pp |
| `F4|h=600|good|n=1` | 1.50% / 2.89% / 0.47 d | 1.29% / 2.23% / 0.47 d | 1.25% / 2.16% / 0.47 d | -0.66 pp | -0.73 pp |
| `F4|h=600|good|n=10` | 1.03% / 2.88% / 0.67 d | 0.84% / 2.21% / 0.67 d | 0.80% / 2.14% / 0.67 d | -0.67 pp | -0.74 pp |
| `F4|h=600|cots|n=1` | 1.64% / 3.17% / 1.95 d | 1.40% / 2.58% / 1.95 d | 1.36% / 2.52% / 1.95 d | -0.59 pp | -0.65 pp |
| `F4|h=600|cots|n=10` | 1.67% / 3.12% / 0.67 d | 1.46% / 2.53% / 0.67 d | 1.42% / 2.47% / 0.67 d | -0.59 pp | -0.66 pp |
| `F6|h=400|good|n=1|v=A` | 0.86% / 7.49% / not conv. | 0.83% / 6.83% / not conv. | 0.84% / 7.08% / not conv. | -0.67 pp | -0.41 pp |
| `F6|h=400|good|n=1|v=B` | 0.05% / 1.65% / 0.06 d | 0.11% / 1.25% / 0.06 d | 0.09% / 1.31% / 0.06 d | -0.40 pp | -0.34 pp |
| `F6|h=600|good|n=1|v=A` | 1.29% / 7.25% / not conv. | 1.45% / 7.06% / not conv. | 1.47% / 7.06% / not conv. | -0.19 pp | -0.20 pp |
| `F6|h=600|good|n=1|v=B` | 1.57% / 5.52% / 0.47 d | 1.37% / 5.14% / 0.47 d | 1.32% / 5.10% / 0.47 d | -0.38 pp | -0.42 pp |
| `F7|h=400|good|n=1|v=B|fit` | 0.07% / 1.15% / 0.06 d | 0.13% / 0.62% / 0.06 d | 0.10% / 0.68% / 0.06 d | -0.53 pp | -0.47 pp |
| `F7|h=400|good|n=1|v=B|hold` | 0.16% / 3.47% / 0.06 d | 0.22% / 3.20% / 0.06 d | 0.20% / 3.27% / 0.06 d | -0.27 pp | -0.20 pp |
| `F7|h=600|good|n=1|v=B|fit` | 1.52% / 2.92% / 0.47 d | 1.31% / 2.26% / 0.47 d | 1.27% / 2.18% / 0.47 d | -0.66 pp | -0.74 pp |
| `F7|h=600|good|n=1|v=B|hold` | 1.84% / 5.00% / 0.47 d | 1.63% / 4.54% / 0.47 d | 1.59% / 4.49% / 0.47 d | -0.46 pp | -0.51 pp |

### 1c. F5 Fleet Mean (5 Hosts, 12 Draws, 400 km)

| Mode | N=1 RMS | N=2 RMS | N=3 RMS | N=4 RMS | N=5 RMS |
|---|---|---|---|---|---|
| effusion_gamma0 | 9.67% | 6.18% | 4.62% | 3.84% | 2.99% |
| effusion_gamma1 | 9.68% | 6.20% | 4.63% | 3.85% | 2.99% |
| legacy | 9.70% | 6.22% | 4.65% | 3.87% | 3.00% |

## 2. Solar Activity Sweep (`F10.7 = 70 / 150 / 220`, Knudsen $\gamma = 1$)

### 2a. Ambient Density, Composition, and Legacy Endpoint Signal vs F10.7

| F10.7 | h (km) | Median $\rho$ (kg/m³) | He / O / N₂ mass frac | Drag work / orb (J/kg) | $\Delta a$ / orb (m) | Legacy endpoint SNR (good / COTS) |
|---|---|---|---|---|---|---|
| 70 | 300 | 8.47e-12 | 0.4% / 79.2% / 19.0% | 166.30 | 37.08 | 198.1 / 49.8 |
| 70 | 400 | 7.69e-13 | 2.7% / 92.5% / 4.5% | 16.38 | 3.76 | 20.0 / 5.0 |
| 70 | 500 | 1.11e-13 | 12.5% / 86.1% / 1.0% | 2.35 | 0.56 | 2.9 / 0.7 |
| 70 | 600 | 2.18e-14 | 37.8% / 60.1% / 0.2% | 0.48 | 0.12 | 0.6 / 0.2 |
| 150 | 300 | 3.35e-11 | 0.1% / 71.3% / 27.3% | 627.78 | 139.98 | 748.4 / 187.0 |
| 150 | 400 | 3.96e-12 | 0.7% / 89.7% / 9.4% | 87.64 | 20.13 | 106.7 / 26.8 |
| 150 | 500 | 7.90e-13 | 2.3% / 94.4% / 3.2% | 18.89 | 4.47 | 23.5 / 5.9 |
| 150 | 600 | 1.98e-13 | 7.1% / 91.8% / 1.1% | 4.74 | 1.15 | 6.0 / 1.5 |
| 220 | 300 | 7.88e-11 | 0.1% / 66.4% / 32.6% | 1468.26 | 327.38 | 1740.3 / 437.1 |
| 220 | 400 | 9.60e-12 | 0.3% / 87.5% / 12.0% | 205.84 | 47.29 | 250.4 / 63.0 |
| 220 | 500 | 2.14e-12 | 1.0% / 94.1% / 4.8% | 52.37 | 12.39 | 65.2 / 16.3 |
| 220 | 600 | 6.01e-13 | 2.8% / 95.3% / 1.9% | 15.44 | 3.76 | 19.5 / 4.9 |

### 2b. Closed-Loop Estimator Performance Across F10.7 (Knudsen $\gamma = 1$, $\varepsilon_B = 0$)

| F10.7 | h (km) | POD | $T_{\text{arc}}$ (orb) | Conv. | Accuracy | Precision | Acc ≤20% | Prec ≤10% |
|---|---|---|---|---|---|---|---|---|
| 70 | 300 | good | 1 | 0.06 d | 0.03% | 0.66% | PASS | PASS |
| 70 | 300 | good | 10 | 0.63 d | 0.16% | 0.95% | PASS | PASS |
| 70 | 300 | cots | 1 | 0.06 d | 0.12% | 0.80% | PASS | PASS |
| 70 | 300 | cots | 10 | 0.63 d | 0.16% | 0.98% | PASS | PASS |
| 70 | 400 | good | 1 | 0.06 d | 0.41% | 1.15% | PASS | PASS |
| 70 | 400 | good | 10 | 0.64 d | 0.29% | 1.19% | PASS | PASS |
| 70 | 400 | cots | 1 | 0.13 d | 1.00% | 1.57% | PASS | PASS |
| 70 | 400 | cots | 10 | 0.64 d | 0.63% | 1.28% | PASS | PASS |
| 70 | 500 | good | 1 | 0.85 d | 1.64% | 3.57% | PASS | PASS |
| 70 | 500 | good | 10 | 0.66 d | 1.37% | 3.39% | PASS | PASS |
| 70 | 500 | cots | 1 | 4.21 d | 0.53% | 3.47% | PASS | PASS |
| 70 | 500 | cots | 10 | 1.97 d | 1.69% | 3.66% | PASS | PASS |
| 70 | 600 | good | 1 | 4.63 d | 0.72% | 10.76% | PASS | FAIL |
| 70 | 600 | good | 10 | 2.01 d | 3.17% | 10.54% | PASS | FAIL |
| 70 | 600 | cots | 1 | not conv. | 10.73% | 12.42% | PASS | FAIL |
| 70 | 600 | cots | 10 | 9.40 d | 0.76% | 11.53% | PASS | FAIL |
| 150 | 300 | good | 1 | 0.06 d | 0.02% | 0.58% | PASS | PASS |
| 150 | 300 | good | 10 | 0.63 d | 0.13% | 0.94% | PASS | PASS |
| 150 | 300 | cots | 1 | 0.06 d | 0.02% | 0.63% | PASS | PASS |
| 150 | 300 | cots | 10 | 0.63 d | 0.13% | 0.94% | PASS | PASS |
| 150 | 400 | good | 1 | 0.06 d | 0.07% | 0.64% | PASS | PASS |
| 150 | 400 | good | 10 | 0.64 d | 0.19% | 0.90% | PASS | PASS |
| 150 | 400 | cots | 1 | 0.06 d | 0.27% | 0.86% | PASS | PASS |
| 150 | 400 | cots | 10 | 0.64 d | 0.24% | 0.89% | PASS | PASS |
| 150 | 500 | good | 1 | 0.07 d | 0.30% | 1.03% | PASS | PASS |
| 150 | 500 | good | 10 | 0.66 d | 0.28% | 1.13% | PASS | PASS |
| 150 | 500 | cots | 1 | 0.20 d | 0.86% | 1.45% | PASS | PASS |
| 150 | 500 | cots | 10 | 0.66 d | 0.51% | 1.34% | PASS | PASS |
| 150 | 600 | good | 1 | 0.47 d | 1.25% | 2.16% | PASS | PASS |
| 150 | 600 | good | 10 | 0.67 d | 0.80% | 2.14% | PASS | PASS |
| 150 | 600 | cots | 1 | 1.95 d | 1.36% | 2.52% | PASS | PASS |
| 150 | 600 | cots | 10 | 0.67 d | 1.42% | 2.47% | PASS | PASS |
| 220 | 300 | good | 1 | 0.06 d | 0.03% | 0.56% | PASS | PASS |
| 220 | 300 | good | 10 | 0.63 d | 0.09% | 0.93% | PASS | PASS |
| 220 | 300 | cots | 1 | 0.06 d | 0.02% | 0.59% | PASS | PASS |
| 220 | 300 | cots | 10 | 0.63 d | 0.09% | 0.93% | PASS | PASS |
| 220 | 400 | good | 1 | 0.06 d | 0.03% | 0.55% | PASS | PASS |
| 220 | 400 | good | 10 | 0.64 d | 0.18% | 0.88% | PASS | PASS |
| 220 | 400 | cots | 1 | 0.06 d | 0.12% | 0.69% | PASS | PASS |
| 220 | 400 | cots | 10 | 0.64 d | 0.20% | 0.85% | PASS | PASS |
| 220 | 500 | good | 1 | 0.07 d | 0.12% | 0.70% | PASS | PASS |
| 220 | 500 | good | 10 | 0.66 d | 0.23% | 0.93% | PASS | PASS |
| 220 | 500 | cots | 1 | 0.07 d | 0.34% | 1.03% | PASS | PASS |
| 220 | 500 | cots | 10 | 0.66 d | 0.29% | 1.07% | PASS | PASS |
| 220 | 600 | good | 1 | 0.07 d | 0.42% | 1.13% | PASS | PASS |
| 220 | 600 | good | 10 | 0.67 d | 0.37% | 1.18% | PASS | PASS |
| 220 | 600 | cots | 1 | 0.20 d | 1.12% | 1.55% | PASS | PASS |
| 220 | 600 | cots | 10 | 0.67 d | 0.61% | 1.41% | PASS | PASS |

## 3. Gauge Pumping Depression Sensitivity $D_j = C_{o,j}/(C_{o,j} + S_{g,j})$

### 3a. Static Orifice Conductance & Pumping Depression (`T_wall = 300 K`)

| Orifice $d$ (mm) | $C_{o,\text{N}_2}$ / $C_{o,\text{O}_2}$ / $C_{o,\text{He}}$ (L/s) | $S_g$ (L/s) | N₂ dep. | O₂ dep. | O dep. | He dep. (noble 0.15×) | He/N₂ selectivity |
|---|---|---|---|---|---|---|---|
| 2 | 0.374 / 0.350 / 0.989 | 0.00 | 0.0% | 0.0% | 0.0% | 0.0% | 1.000× |
| 2 | 0.374 / 0.350 / 0.989 | 0.05 | 11.8% | 12.5% | 9.2% | 0.8% | 1.125× |
| 2 | 0.374 / 0.350 / 0.989 | 0.15 | 28.6% | 30.0% | 23.3% | 2.2% | 1.370× |
| 2 | 0.374 / 0.350 / 0.989 | 0.25 | 40.1% | 41.7% | 33.6% | 3.7% | 1.608× |
| 6 | 3.366 / 3.149 / 8.904 | 0.00 | 0.0% | 0.0% | 0.0% | 0.0% | 1.000× |
| 6 | 3.366 / 3.149 / 8.904 | 0.05 | 1.5% | 1.6% | 1.1% | 0.1% | 1.014× |
| 6 | 3.366 / 3.149 / 8.904 | 0.15 | 4.3% | 4.5% | 3.3% | 0.3% | 1.042× |
| 6 | 3.366 / 3.149 / 8.904 | 0.25 | 6.9% | 7.4% | 5.3% | 0.4% | 1.070× |
| 8 | 5.984 / 5.599 / 15.830 | 0.00 | 0.0% | 0.0% | 0.0% | 0.0% | 1.000× |
| 8 | 5.984 / 5.599 / 15.830 | 0.05 | 0.8% | 0.9% | 0.6% | 0.0% | 1.008× |
| 8 | 5.984 / 5.599 / 15.830 | 0.15 | 2.4% | 2.6% | 1.9% | 0.1% | 1.024× |
| 8 | 5.984 / 5.599 / 15.830 | 0.25 | 4.0% | 4.3% | 3.1% | 0.2% | 1.039× |

### 3b. Closed-Loop Orbit-Anchored Calibration Under Constant & Drifting Pumping (Knudsen $\gamma = 1$, Good POD, 1-Orbit)

| h (km) | Orifice $d$ (mm) | Pumping Profile | Mean Chamber Depression | Raw Pumping Gain Shift | Uncal. Acc | Cal. Acc | Cal. Prec | Conv. |
|---|---|---|---|---|---|---|---|---|
| 400 | 2 | `const_S0.00` | 0.0% | +0.00% | 23.86% | 0.07% | 0.64% | 0.06 d |
| 400 | 2 | `const_S0.25` | 41.4% | +0.00% | 23.92% | 0.07% | 0.66% | 0.06 d |
| 400 | 2 | `ramp_0.05_to_0.10` | 17.4% | -11.03% | 16.82% | 0.27% | 0.67% | 0.06 d |
| 400 | 2 | `ramp_0.125_to_0.25` | 34.3% | -20.69% | 10.17% | 0.44% | 0.69% | 0.06 d |
| 400 | 2 | `step_d7_0.125_to_0.25` | 33.7% | -20.69% | 3.36% | 0.18% | 0.97% | 7.32 d |
| 400 | 6 | `const_S0.00` | 0.0% | +0.00% | 23.86% | 0.07% | 0.64% | 0.06 d |
| 400 | 6 | `const_S0.25` | 7.3% | +0.00% | 23.86% | 0.07% | 0.65% | 0.06 d |
| 400 | 6 | `ramp_0.05_to_0.10` | 2.3% | -1.53% | 22.91% | 0.10% | 0.65% | 0.06 d |
| 400 | 6 | `ramp_0.125_to_0.25` | 5.6% | -3.65% | 21.59% | 0.14% | 0.65% | 0.06 d |
| 400 | 6 | `step_d7_0.125_to_0.25` | 5.5% | -3.65% | 21.63% | 0.14% | 0.74% | 0.06 d |
| 400 | 8 | `const_S0.00` | 0.0% | +0.00% | 23.86% | 0.07% | 0.64% | 0.06 d |
| 400 | 8 | `const_S0.25` | 4.2% | +0.00% | 23.86% | 0.07% | 0.65% | 0.06 d |
| 400 | 8 | `ramp_0.05_to_0.10` | 1.3% | -0.87% | 23.32% | 0.09% | 0.64% | 0.06 d |
| 400 | 8 | `ramp_0.125_to_0.25` | 3.2% | -2.12% | 22.55% | 0.11% | 0.65% | 0.06 d |
| 400 | 8 | `step_d7_0.125_to_0.25` | 3.2% | -2.12% | 22.56% | 0.11% | 0.67% | 0.06 d |
| 600 | 2 | `const_S0.00` | 0.0% | +0.00% | 22.52% | 1.25% | 2.16% | 0.47 d |
| 600 | 2 | `const_S0.25` | 40.2% | +0.00% | 23.48% | 0.99% | 1.71% | 0.47 d |
| 600 | 2 | `ramp_0.05_to_0.10` | 16.9% | -10.63% | 10.34% | 3.80% | 1.71% | 7.99 d |
| 600 | 2 | `ramp_0.125_to_0.25` | 33.3% | -19.81% | 2.16% | 5.83% | 1.55% | not conv. |
| 600 | 2 | `step_d7_0.125_to_0.25` | 32.8% | -19.81% | 3.01% | 3.94% | 1.56% | 12.15 d |
| 600 | 6 | `const_S0.00` | 0.0% | +0.00% | 22.52% | 1.25% | 2.16% | 0.47 d |
| 600 | 6 | `const_S0.25` | 7.1% | +0.00% | 22.63% | 1.22% | 2.09% | 0.47 d |
| 600 | 6 | `ramp_0.05_to_0.10` | 2.2% | -1.48% | 21.61% | 1.50% | 2.17% | 0.47 d |
| 600 | 6 | `ramp_0.125_to_0.25` | 5.4% | -3.53% | 20.33% | 1.85% | 2.19% | 0.47 d |
| 600 | 6 | `step_d7_0.125_to_0.25` | 5.4% | -3.53% | 16.24% | 2.64% | 2.04% | 8.12 d |
| 600 | 8 | `const_S0.00` | 0.0% | +0.00% | 22.52% | 1.25% | 2.16% | 0.47 d |
| 600 | 8 | `const_S0.25` | 4.1% | +0.00% | 22.58% | 1.24% | 2.12% | 0.47 d |
| 600 | 8 | `ramp_0.05_to_0.10` | 1.3% | -0.84% | 22.00% | 1.40% | 2.16% | 0.47 d |
| 600 | 8 | `ramp_0.125_to_0.25` | 3.1% | -2.05% | 21.25% | 1.60% | 2.17% | 0.47 d |
| 600 | 8 | `step_d7_0.125_to_0.25` | 3.1% | -2.05% | 21.27% | 1.71% | 2.31% | 0.47 d |

## 4. Bug #2 Fix: Legacy `J2` Endpoint $\Delta E$ vs Full-Force Batch Dynamic Arc Fit

Truth orbits are propagated with full forces (`J2+J3+J4 + C22/S22` rotating Earth + Moon & Sun third-body + physical $C^1$ conical-penumbra SRP + NRLMSIS 2.0 drag, `F10.7 = 150`). Estimators include a **10% SRP $C_R$ model error**. Each row aggregates 6 contiguous arcs.

| h (km) | Regime | Mode | $T_{\text{arc}}$ (orb) | POD ($\sigma_r$, $\sigma_v$) | Legacy `J2` $\Delta E$ on Full-Force RMS | Legacy `J2` $\Delta E$ on `J2`-only RMS | **Batch Dynamic Fit Acc / Prec / RMS** | Batch Formal $\sigma$ | RMS Gain vs Full-Force |
|---|---|---|---|---|---|---|---|---|---|
| 400 | quiet | gauge-shape | 1 | cots (20 cm, 0.20 mm/s) | 79.7% | 3.73% | **0.047% / 0.313% / 0.290%** | 0.233% | **275×** |
| 400 | quiet | gauge-shape | 1 | good (5 cm, 0.05 mm/s) | 81.0% | 0.73% | **0.052% / 0.057% / 0.074%** | 0.058% | **1099×** |
| 400 | quiet | gauge-shape | 1 | kinematic_1mms (5 cm, 1.00 mm/s) | 81.5% | 10.06% | **0.012% / 0.066% / 0.061%** | 0.058% | **1338×** |
| 400 | quiet | gauge-shape | 3 | cots (20 cm, 0.20 mm/s) | 72.8% | 1.38% | **0.005% / 0.007% / 0.008%** | 0.007% | **9317×** |
| 400 | quiet | gauge-shape | 3 | good (5 cm, 0.05 mm/s) | 72.6% | 0.18% | **0.001% / 0.003% / 0.003%** | 0.002% | **23558×** |
| 400 | quiet | const-$\bar{\rho}$ | 1 | good (5 cm, 0.05 mm/s) | 80.4% | 0.99% | **17.023% / 0.065% / 17.023%** | 0.048% | **5×** |
| 400 | 5× storm | gauge-shape | 1 | cots (20 cm, 0.20 mm/s) | 67.3% | 5.40% | **0.016% / 0.130% / 0.120%** | 0.229% | **560×** |
| 400 | 5× storm | gauge-shape | 1 | good (5 cm, 0.05 mm/s) | 67.1% | 1.20% | **0.042% / 0.091% / 0.093%** | 0.057% | **720×** |
| 400 | 5× storm | gauge-shape | 1 | kinematic_1mms (5 cm, 1.00 mm/s) | 68.2% | 8.31% | **0.005% / 0.034% / 0.031%** | 0.057% | **2194×** |
| 400 | 5× storm | gauge-shape | 3 | cots (20 cm, 0.20 mm/s) | 52.2% | 0.84% | **0.002% / 0.009% / 0.009%** | 0.007% | **5854×** |
| 400 | 5× storm | gauge-shape | 3 | good (5 cm, 0.05 mm/s) | 52.6% | 0.27% | **0.000% / 0.002% / 0.002%** | 0.002% | **31059×** |
| 400 | 5× storm | const-$\bar{\rho}$ | 1 | good (5 cm, 0.05 mm/s) | 66.8% | 0.97% | **15.087% / 13.593% / 19.535%** | 0.045% | **3×** |
| 500 | quiet | gauge-shape | 1 | cots (20 cm, 0.20 mm/s) | 363.6% | 9.41% | **0.406% / 0.816% / 0.849%** | 1.114% | **428×** |
| 500 | quiet | gauge-shape | 1 | good (5 cm, 0.05 mm/s) | 362.0% | 2.81% | **0.001% / 0.161% / 0.147%** | 0.278% | **2459×** |
| 500 | quiet | gauge-shape | 1 | kinematic_1mms (5 cm, 1.00 mm/s) | 360.5% | 25.91% | **0.038% / 0.494% / 0.452%** | 0.278% | **797×** |
| 500 | quiet | gauge-shape | 3 | cots (20 cm, 0.20 mm/s) | 332.6% | 6.99% | **0.006% / 0.037% / 0.034%** | 0.032% | **9721×** |
| 500 | quiet | gauge-shape | 3 | good (5 cm, 0.05 mm/s) | 331.3% | 1.57% | **0.004% / 0.005% / 0.006%** | 0.008% | **51034×** |
| 500 | quiet | const-$\bar{\rho}$ | 1 | good (5 cm, 0.05 mm/s) | 361.7% | 3.69% | **25.281% / 0.302% / 25.283%** | 0.208% | **14×** |
| 500 | 5× storm | gauge-shape | 1 | cots (20 cm, 0.20 mm/s) | 307.1% | 12.15% | **0.047% / 0.950% / 0.868%** | 1.096% | **354×** |
| 500 | 5× storm | gauge-shape | 1 | good (5 cm, 0.05 mm/s) | 304.5% | 2.13% | **0.263% / 0.361% / 0.422%** | 0.274% | **722×** |
| 500 | 5× storm | gauge-shape | 1 | kinematic_1mms (5 cm, 1.00 mm/s) | 304.7% | 16.61% | **0.031% / 0.248% / 0.229%** | 0.274% | **1332×** |
| 500 | 5× storm | gauge-shape | 3 | cots (20 cm, 0.20 mm/s) | 258.2% | 7.30% | **0.019% / 0.031% / 0.034%** | 0.031% | **7696×** |
| 500 | 5× storm | gauge-shape | 3 | good (5 cm, 0.05 mm/s) | 252.7% | 2.45% | **0.001% / 0.008% / 0.007%** | 0.008% | **35405×** |
| 500 | 5× storm | const-$\bar{\rho}$ | 1 | good (5 cm, 0.05 mm/s) | 303.5% | 2.06% | **23.267% / 13.135% / 26.175%** | 0.194% | **12×** |
| 600 | quiet | gauge-shape | 1 | cots (20 cm, 0.20 mm/s) | 1414.1% | 59.16% | **1.135% / 4.307% / 4.092%** | 4.688% | **346×** |
| 600 | quiet | gauge-shape | 1 | good (5 cm, 0.05 mm/s) | 1424.7% | 7.93% | **0.093% / 0.792% / 0.729%** | 1.172% | **1954×** |
| 600 | quiet | gauge-shape | 1 | kinematic_1mms (5 cm, 1.00 mm/s) | 1312.3% | 180.33% | **0.595% / 1.351% / 1.370%** | 1.172% | **958×** |
| 600 | quiet | gauge-shape | 3 | cots (20 cm, 0.20 mm/s) | 1291.3% | 27.51% | **0.089% / 0.133% / 0.150%** | 0.119% | **8594×** |
| 600 | quiet | gauge-shape | 3 | good (5 cm, 0.05 mm/s) | 1299.9% | 3.53% | **0.001% / 0.030% / 0.027%** | 0.030% | **48140×** |
| 600 | quiet | const-$\bar{\rho}$ | 1 | good (5 cm, 0.05 mm/s) | 1418.3% | 15.31% | **32.013% / 1.512% / 32.042%** | 0.799% | **44×** |
| 600 | 5× storm | gauge-shape | 1 | cots (20 cm, 0.20 mm/s) | 1239.3% | 37.36% | **0.574% / 5.386% / 4.950%** | 4.610% | **250×** |
| 600 | 5× storm | gauge-shape | 1 | good (5 cm, 0.05 mm/s) | 1224.9% | 14.13% | **0.039% / 1.069% / 0.977%** | 1.153% | **1254×** |
| 600 | 5× storm | gauge-shape | 1 | kinematic_1mms (5 cm, 1.00 mm/s) | 1213.5% | 99.34% | **0.120% / 1.044% / 0.961%** | 1.153% | **1263×** |
| 600 | 5× storm | gauge-shape | 3 | cots (20 cm, 0.20 mm/s) | 1068.5% | 22.15% | **0.040% / 0.070% / 0.075%** | 0.117% | **14162×** |
| 600 | 5× storm | gauge-shape | 3 | good (5 cm, 0.05 mm/s) | 1050.3% | 3.02% | **0.008% / 0.032% / 0.031%** | 0.029% | **34411×** |
| 600 | 5× storm | const-$\bar{\rho}$ | 1 | good (5 cm, 0.05 mm/s) | 1224.3% | 14.32% | **29.308% / 12.424% / 31.426%** | 0.743% | **39×** |

## 5. Wave 2: 64-Core MLX GPU 3D TPMC Rarefied-Gas Ray-Tracer

Executed on **`Device(gpu, 0)` (`backend=mlx`)** — **`271,000,000` total rays** in **27.82 s** (**9.74 Mrays/s** aggregate; **`27.69 Mrays/s`** on the `10^8`-ray Clausing hero run), **`swap_delta = 0.00 MB`** (`2.38 → 2.38 MB`).

### 5a. Knife-Edge Orifice / Short Tube Clausing Transmission vs Berman (1965) Analytical Oracle

| $L/D$ | Rays | TPMC $W_{\text{MC}}$ | Berman $W_{\text{ana}}$ | $|\Delta W|$ | MC $1\sigma$ | Rate (Mrays/s) |
|---|---|---|---|---|---|---|
| 0.00 | 10,000,000 | 1.000000 | 1.000000 | 0.00e+00 | 0.00e+00 | analytic |
| 0.25 | 10,000,000 | 0.801002 | 0.801271 | 2.69e-04 | 1.26e-04 | 66.6 |
| 0.50 | 10,000,000 | 0.671794 | 0.671984 | 1.90e-04 | 1.48e-04 | 45.3 |
| 1.00 | 100,000,000 | 0.514196 | 0.514232 | 3.59e-05 | 5.00e-05 | 27.7 |
| 2.00 | 10,000,000 | 0.356380 | 0.356575 | 1.95e-04 | 1.51e-04 | 13.5 |
| 3.00 | 10,000,000 | 0.275402 | 0.275457 | 5.54e-05 | 1.41e-04 | 8.2 |

### 5b. 90° Orthogonal 2-Bounce Light-Trap Baffle (EUV Blocking + Molecular Conductance)

| Orifice $d$ (mm) | Housing Width (mm) | Overlap (mm) | Rays | Direct EUV Hits | 1-Bounce EUV Hits | Diffuse $W$ | $C_{\text{baffle,N}_2}$ (L/s) | $C_{\text{baffle}}/C_o$ |
|---|---|---|---|---|---|---|---|---|
| 6 | 22 | 3.0 | 20,000,000 | **0.000%** | **0.000%** | 0.0888 | 5.11 | 1.52× |
| 6 | 32 | 3.5 | 20,000,000 | **0.000%** | **0.000%** | 0.0747 | 9.11 | 2.71× |
| 8 | 32 | 3.5 | 20,000,000 | **0.000%** | **0.000%** | 0.0747 | 9.11 | 1.52× |

### 5c. Protruding-Snout Rotary Shutter Radial Clearance Sweep (`d = 6 mm`, `L_skirt = 4 mm`)

| State | Radial Gap $g$ (mm) | $L_{\text{skirt}}/g$ | Rays | Gap $W_{\text{slit}}$ | Net Ram Leak Fraction | Oracle `< 0.1%` |
|---|---|---|---|---|---|---|
| OPEN | 0.10 | — | 1,000,000 | 0.0000 | **0.0000%** | PASS |
| CLOSED | 0.05 | 80 | 10,000,000 | 0.0355 | **0.0137%** | PASS |
| CLOSED | 0.10 | 40 | 10,000,000 | 0.0834 | **0.0646%** | PASS |
| CLOSED | 0.20 | 20 | 10,000,000 | 0.1519 | **0.2353%** | FAIL |
| CLOSED | 0.35 | 11 | 10,000,000 | 0.2216 | **0.6005%** | FAIL |
| CLOSED | 0.50 | 8 | 10,000,000 | 0.2748 | **1.0640%** | FAIL |

### 5d. Knudsen Sphere Wall Bounces, Ag/Pt Catalytic O→O₂ Recombination & Thermal Accommodation (`V = 65 cm³`)

| Orifice $d$ (mm) | Wall Liner | $\gamma_{\text{wall}}$ | $\alpha_E$ | Mean Bounces (MC / Ana) | O→O₂ Recomb. $f_{\text{rec}}$ (MC / Ana) | Thermalization |
|---|---|---|---|---|---|---|
| 6 | `ALD_Al2O3` | 1e-04 | 0.30 | 274.0 / 275.5 | **2.67%** / 2.68% | 98.81% |
| 6 | `316L_SS` | 1e-03 | 0.40 | 274.0 / 275.5 | **21.56%** / 21.60% | 99.11% |
| 6 | `AgPt_catalytic_low` | 5e-02 | 0.50 | 274.0 / 275.5 | **93.21%** / 93.23% | 99.29% |
| 6 | `AgPt_catalytic_nom` | 1e-01 | 0.50 | 274.0 / 275.5 | **96.48%** / 96.50% | 99.29% |
| 6 | `AgPt_catalytic_hi` | 2e-01 | 0.50 | 274.0 / 275.5 | **98.22%** / 98.22% | 99.29% |
| 8 | `ALD_Al2O3` | 1e-04 | 0.30 | 153.3 / 154.5 | **1.51%** / 1.52% | 97.89% |
| 8 | `316L_SS` | 1e-03 | 0.40 | 153.3 / 154.5 | **13.33%** / 13.38% | 98.41% |
| 8 | `AgPt_catalytic_low` | 5e-02 | 0.50 | 153.3 / 154.5 | **88.46%** / 88.54% | 98.73% |
| 8 | `AgPt_catalytic_nom` | 1e-01 | 0.50 | 153.3 / 154.5 | **93.87%** / 93.92% | 98.73% |
| 8 | `AgPt_catalytic_hi` | 2e-01 | 0.50 | 153.3 / 154.5 | **96.85%** / 96.87% | 98.73% |

## 6. Wave 2: Real Mission Storm Validation — ESA Swarm-A May 10–12, 2024 Gannon G5 Superstorm

Validated on **genuine public ESA Swarm-A flight data** (`MODA_SC_1B` SP3c orbits + `DNSAPOD_2_` published TU Delft/ESA 30 s thermospheric density + GFZ ICGEM `EGM96s 24x24`, SHA-256 verified outside git).
- **Event:** May 10-12, 2024 Gannon G5 Geomagnetic Superstorm (`20240510, 20240511, 20240512`), mean altitude **482.6 km**
- **Real storm dynamic range:** `4.68e-13` → **`7.51e-12 kg/m³`** (**16.0×** surge!)
- **Real-orbit dynamic fit:** `15` contiguous `3`-orbit arcs, mean 3D position residual **`2.74 m`**, fitted Swarm-A $B_{\text{eff}} = 0.00970\text{ m}^2/\text{kg}$

| Window | Condition | Accuracy (|mean|) | Precision (std) | **RMS vs Published ESA `DNSAPOD`** | `<= 15%` Oracle | NASA 20/10 |
|---|---|---|---|---|---|---|
| Full storm (post-arc 1, 65.8 h) | Uncalibrated gauge (`K(0) = 1.274`) | 23.55% | 2.87% | **23.73%** | FAIL | FAIL |
| Full storm (post-arc 1, 65.8 h) | **Orbit-anchored (`dynamic_orbit.fit_arc` + `1/K` KF)** | **0.65%** | **4.54%** | **4.59%** | **PASS** | **PASS** |
| G5 peak day (May 11, 2024) | **Orbit-anchored (`dynamic_orbit.fit_arc` + `1/K` KF)** | **2.84%** | **2.80%** | **3.99%** | **PASS** | **PASS** |

## 7. Wave 2: Closed-Loop Dynamic Arc Fit, Sentman Variable $C_D$ & Real $Ap(t)$ Composition Storms

### 7a. 600 km Solar Min (`F10.7 = 70`, Knudsen $\gamma = 1$, 14 Days) — Legacy Endpoint FAIL vs Dynamic Arc Fit

| Configuration | Conv. | Accuracy | Precision | Per-arc `R_std` | Acc ≤20% | Prec ≤10% | Overall |
|---|---|---|---|---|---|---|---|
| `legacy_endpoint|good|1orb|floor1e-14` | 4.63 d | 0.72% | 10.76% | 135.12% | PASS | FAIL | FAIL |
| `legacy_endpoint|cots|1orb|floor1e-14` | not conv. | 10.73% | 12.42% | 540.32% | PASS | FAIL | FAIL |
| `dynamic_arc|good|3orb|fixed_cr|floor1e-14` | 0.20 d | 0.87% | 10.40% | 1.52% | PASS | FAIL | FAIL |
| `dynamic_arc|good|3orb|fit_cr|floor1e-14` | 0.20 d | 1.47% | 10.33% | 1.52% | PASS | FAIL | FAIL |
| `dynamic_arc|cots|3orb|fit_cr|floor1e-14` | 0.20 d | 1.23% | 10.36% | 1.81% | PASS | FAIL | FAIL |
| `dynamic_arc|good|3orb|fit_cr|sentman|floor1e-14` | 0.20 d | 9.25% | 9.51% | 1.52% | PASS | PASS | **PASS** |
| `dynamic_arc|good|3orb|fit_cr|uhv_7fcs_floor2e-15` | 0.20 d | 1.47% | 6.50% | 1.52% | PASS | PASS | **PASS** |
| `dynamic_arc|cots|3orb|fit_cr|uhv_7fcs_floor2e-15` | 0.20 d | 1.22% | 6.52% | 1.80% | PASS | PASS | **PASS** |

### 7b. Sentman (1961) Variable $C_D$ + Real Time-Varying $Ap(t)$ G4/G5 Composition Storm (`Ap: 15 → 265`, Good POD, 3-Orbit Dynamic Arcs, 7 Days)

| Cell | $C_D$ mean (min–max) | $\bar{g}$ span | Conv. | Accuracy | Precision | Acc ≤20% | Prec ≤10% |
|---|---|---|---|---|---|---|---|
| `h=400|fixed_cd|scalar_storm` | 2.333 (2.333–2.333) | 0.07% | 0.19 d | 0.32% | 0.93% | PASS | PASS |
| `h=400|sentman_cd|real_ap_storm` | 2.353 (2.348–2.360) | 1.31% | 0.19 d | 0.57% | 1.11% | PASS | PASS |
| `h=500|fixed_cd|scalar_storm` | 2.467 (2.467–2.467) | 0.11% | 0.20 d | 0.41% | 1.04% | PASS | PASS |
| `h=500|sentman_cd|real_ap_storm` | 2.358 (2.354–2.366) | 1.49% | 0.20 d | 4.77% | 1.17% | PASS | PASS |
| `h=600|fixed_cd|scalar_storm` | 2.600 (2.600–2.600) | 0.30% | 0.20 d | 0.70% | 1.88% | PASS | PASS |
| `h=600|sentman_cd|real_ap_storm` | 2.366 (2.363–2.372) | 2.72% | 0.20 d | 9.63% | 1.89% | PASS | PASS |
