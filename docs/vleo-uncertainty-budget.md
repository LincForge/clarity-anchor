# VLEO error channels and the fractional density uncertainty budget

Module: [`clarity_anchor/vleo_budget.py`](../clarity_anchor/vleo_budget.py). Tests: [`tests/test_vleo_budget.py`](../tests/test_vleo_budget.py).

This is an analytic, first-order budget. It does not change the gauge -> anchor -> filter pipeline, and it does not
replace a Monte Carlo run through it. It sizes the three channels that dominated an adversarial Monte Carlo of this
repo at 400 km (14 days, NRLMSIS 2.0 truth, 2026-12-03):

| Channel | Monte Carlo result (uncompensated) | Compensator here |
|---|---|---|
| Cold-cathode power law I = k p^gamma, gamma = 1.15 read as linear | 5.5 % quiet-time precision; 10.2 % on a 5x storm day | `gauge_invert` with a bench-fitted gamma; `power_law_sigma` = \|ln(p/p_ref)\| sigma_gamma / gamma (+ reference drift, + current noise / gamma) |
| Post-eclipse outgassing burst dp = A0 exp(-t/tau) | peak 1.0 x ambient: 11.4 % precision, 27 % in the 10 min after eclipse exit | `mask_duration` = tau ln(A0 / (eps p_amb)); opt-in `fit_outgassing_transient` + `subtract_outgassing` |
| Host drag area A(theta) = cos\|theta\| + r_s \|sin theta\| | 5 deg jitter at r_s = 3: +13 % to +39 % accuracy bias | `area_moments` (uncorrected bias), `area_knowledge_residual` (corrected with known attitude), `ram_angle_residual` |

`UncertaintyBudget` combines named, independent terms. Each term has a random 1-sigma part and a systematic bias
magnitude. The budget reports:
- `rss_sigma` (compared with the 10 % precision target);
- `rss_bias` and the linear sum of biases (compared with the 20 % accuracy target);
- `rss_total`;
- `worst_case` = sum(bias + k sigma), where k = 3 by default.

## Assumptions to replace with measurements

- gamma = 1.15 +- 0.02 is a stress value. arXiv 2006.03263 gives m = 1-1.4 for inverted magnetrons, and ±0.02 is
  the bench-fit target, not a measured fit.
- The burst time constant tau = 30 s is ASSUMED: a 90 s burst is about 3 tau. The peak A0 = 1.0 x ambient is the
  worst stressed case, not a measurement. The Phase 2 eclipse-exit thermal-step bench test is what sets both.
- The side/front area ratio r_s = 3, 5 deg jitter and 0.5 deg knowledge come from the Monte Carlo's stress grid.
  The ±10 deg pointing and 1-2 deg knowledge figures in the Phase 1 draft are still unsourced.
- Host area enters only the arc-averaged POD drag work, so its random part shrinks as 1/sqrt(n). Here n is the
  number of independent attitude samples per arc (`attitude_samples_per_arc`). n = 1 (no averaging) is the
  conservative default. A 5400 s arc with a 60 s jitter correlation gives n ~ 45.
- The ram-angle term acts on every gauge sample and is not averaged. Pass accommodation-driven C_D uncertainty as
  `sigma_accommodation_rel` and the rest of the C_D model error as `sigma_cd_rel`, so that neither is counted twice.
- The gauge term is evaluated at the top of the dynamic range (p/p_ref = 5, the 5x storm). It is a peak, not an
  orbit average.

## Budgets (regenerate with `build_budget(VleoBudgetInputs(...)).to_markdown()`)

### A. Mitigated (defaults): bench-fitted gamma, 117 s post-eclipse mask, B(theta) corrected with 0.5 deg knowledge, no arc averaging

| Channel | 1-sigma | Bias | RSS | Worst case | Note |
|---|---|---|---|---|---|
| gauge non-linearity | 2.97 % | 0.00 % | 2.97 % | 8.92 % | gamma 1.15 +- 0.02, p/p_ref 5 |
| outgassing residual | 0.00 % | 2.00 % | 2.00 % | 2.00 % | mask 117 s after sunlit entry |
| host drag area B(theta) | 2.11 % | 0.10 % | 2.11 % | 6.42 % | r_s 3, jitter 5.0 deg, corrected, n/arc 1 |
| ram angle / accommodation | 0.08 % | 0.00 % | 0.08 % | 0.23 % | knowledge 0.5 deg |
| **Total** | **3.64 %** | **2.00 %** | **4.16 %** | **17.57 %** | worst case = sum(bias + 3 sigma) |

OCC targets (accuracy 20 %, precision 10 %): {'accuracy_rss': True, 'accuracy_worst_case': True, 'precision': True}

### B. As A, attitude error averaged over ~45 independent samples per 1-orbit arc

| Channel | 1-sigma | Bias | RSS | Worst case | Note |
|---|---|---|---|---|---|
| gauge non-linearity | 2.97 % | 0.00 % | 2.97 % | 8.92 % | gamma 1.15 +- 0.02, p/p_ref 5 |
| outgassing residual | 0.00 % | 2.00 % | 2.00 % | 2.00 % | mask 117 s after sunlit entry |
| host drag area B(theta) | 0.31 % | 0.10 % | 0.33 % | 1.04 % | r_s 3, jitter 5.0 deg, corrected, n/arc 45 |
| ram angle / accommodation | 0.08 % | 0.00 % | 0.08 % | 0.23 % | knowledge 0.5 deg |
| **Total** | **2.99 %** | **2.00 %** | **3.60 %** | **12.19 %** | worst case = sum(bias + 3 sigma) |

OCC targets (accuracy 20 %, precision 10 %): {'accuracy_rss': True, 'accuracy_worst_case': True, 'precision': True}

### C. Unmitigated: gauge read as linear (gamma 1.0), B(theta) uncorrected

| Channel | 1-sigma | Bias | RSS | Worst case | Note |
|---|---|---|---|---|---|
| gauge non-linearity | 2.97 % | 27.31 % | 27.47 % | 36.22 % | gamma 1.15 +- 0.02, p/p_ref 5 |
| outgassing residual | 0.00 % | 2.00 % | 2.00 % | 2.00 % | mask 117 s after sunlit entry |
| host drag area B(theta) | 15.19 % | 20.46 % | 25.48 % | 66.01 % | r_s 3, jitter 5.0 deg, uncorrected, n/arc 1 |
| ram angle / accommodation | 0.08 % | 0.00 % | 0.08 % | 0.23 % | knowledge 0.5 deg |
| **Total** | **15.47 %** | **34.18 %** | **37.52 %** | **104.47 %** | worst case = sum(bias + 3 sigma) |

OCC targets (accuracy 20 %, precision 10 %): {'accuracy_rss': False, 'accuracy_worst_case': False, 'precision': False}

