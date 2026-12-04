# Round 4: adversarial stress scenarios and the innovation gate

Rounds 1-3 test the estimator against the error sources it was designed for. Round 4 injects four it was not
designed for, adds the pieces needed to detect or correct them, and records what was measured. Code:
`clarity_anchor/stress.py`. Table: `results/R4.json` (400 km, good POD, 1-orbit arcs, 14 days, gauge seed 10),
regenerated with `uv run python -m clarity_anchor.stress --out results/R4.json`.

## What was added

| Piece | Where | Default |
|---|---|---|
| Innovation gate: an update with \|nis\| = \|z - x\| / sqrt(P + R) above the gate is flagged; action `flag`, `inflate` or `hold` | `filter.run(nis_gate=, gate_action=)`, `KFResult.nis`, `.degraded`, `.degraded_at()` | off (`nis_gate=None`), the round-2 filter bit for bit |
| Gate wiring into the scenario cell | `scenarios.run_cell(nis_gate=, gate_action=)` | off, no new output keys |
| Attitude-dependent ballistic coefficient B(θ) = B · (cos\|θ\| + r_s \|sin θ\|) | `orbit.drag_area_factor`, `orbit.b_of_attitude` | not used by rounds 1-3 |
| Area factor in the anchor integral, ∫ ρ_meas f w dt | `anchor.compute(area_factor1=)` | `None`, the fixed-area anchor bit for bit |
| Knudsen effusion chamber response, n_j ∝ ρ_j / sqrt(m_j), O → O2 with fraction γ | `gauge.effusion_gain`, `gauge.effusion_composition_factor` | not used by rounds 1-3 |
| Gauge non-linearity, reading = ρ_ref (x / ρ_ref)^n | `gauge.nonlinear_response` | n = 1 is the identity |
| Orifice transmission T(θ) = cos θ · max(0, 1 - (L/D) \|tan θ\|) | `gauge.orifice_transmission` | not used by rounds 1-3 |

`filter.run` also no longer divides 0 by 0 when both the prior variance and R are zero: the state is kept. No
round 1-3 run reaches that case.

## Method and its limit

The truth orbit is not re-propagated. Extra drag from an injected density, area or C_D change is applied to the POD
drag work arc by arc, `I_pod *= ∫ f ρ w dt / ∫ ρ w dt` with the truth kernel. This is first order: during a 5x storm
the real orbit would decay a little faster and sample a slightly different density, for the gauge and the drag alike.

Errors are for the 30 s product against the density the atmosphere actually has. "acc" is \|mean error\|, "prec" its
standard deviation. Benchmarks: 20 % accuracy, 10 % precision.

## Results (14 days, 400 km)

### (a) Geomagnetic storm + gauge non-linearity

Extra density step at mid-arc on day 7 (1 h rise, 12 h decay), on top of the truth's own 1.5x storm.

| Case | Quiet prec | Storm day acc / prec / worst bin | Recovery (+1..3 d) acc / prec | Arcs over \|nis\| 3: storm day, quiet |
|---|---|---|---|---|
| No extra storm | 1.08 % | 0.17 / 1.15 / 3.5 % | 0.01 / 1.13 % | 1/17, 0/92 |
| x5, linear gauge | 1.08 % | 0.18 / 1.15 / 3.4 % | 0.00 / 1.13 % | 1/17, 0/92 |
| x3, n = 1.15 | 4.60 % | 0.16 / 7.81 / 25.2 % | 2.11 / 4.38 % | 9/17, 12/92 |
| x5, n = 1.15 | 4.60 % | 1.32 / **10.15** / 35.0 % | 2.67 / 4.39 % | 11/17, 12/92 |
| x5, n = 1.15, gate `inflate` | 4.73 % | **12.20** / 11.46 / 36.4 % | 2.35 / 4.36 % | 13/17, 15/92 |
| x5, n = 1.15, gate `hold` | 5.00 % | **15.56** / 9.29 / 36.6 % | 1.80 / 4.50 % | 15/17, 16/92 |

- A pure density step is invisible: z_inv = I_pod / I_gauge is a ratio.
- A gauge reading ∝ signal^1.15 fails the precision benchmark on the storm day and costs 4.6 % in quiet time.
- The gate detects it: 11 of 17 storm-day arcs are over the gate, and with `flag` 71 % of the storm-day bins are
  tagged degraded. With this gauge it also fires on 13 % of quiet arcs.
- **`inflate` and `hold` make the storm day worse, not better.** The anchor's storm-time measurement is a correct
  reading of the gauge's changed effective gain; de-weighting it leaves the product biased by the over-read
  (accuracy 1.3 % → 12-16 %). They buy a small gain in the recovery days (2.7 % → 1.8-2.4 %). For this error
  source the gate is a detector, which is why `flag` is the default action. `inflate` and `hold` remain right for
  a single bad arc (`tests/test_innovation_gate.py`).

### (b) Eclipse-exit outgassing burst

Round-3 background β = (0.3, 0.3), 10 closed seconds every 300 s, plus a burst after every eclipse exit
(rise 20 s, decay 90 s, peak in units of ρ_ref).

| Zero-read mode | Burst peak | Leak | acc | prec | prec, 10 min after exit | mean error, 10 min after exit |
|---|---|---|---|---|---|---|
| fit | 0 | 0 | 0.08 % | 1.14 % | 0.89 % | +0.4 % |
| fit | 0.5 | 0 | 0.01 % | 5.84 % | 13.5 % | +9.6 % |
| fit | 1.0 | 0 | 0.09 % | **11.36 %** | 27.0 % | +18.9 % |
| hold | 1.0 | 0 | 0.04 % | **13.03 %** | 38.3 % | +6.2 % |
| none (no shutter) | 1.0 | - | 1.30 % | **11.83 %** | 19.2 % | +19.3 % |
| fit | 0 | 22 % | 1.68 % | 7.02 % | 4.2 % | -5.8 % |

A 90 s burst cannot be resolved by 10 s reads every 300 s. At a peak of 1.0 ρ_ref the product fails the precision
benchmark with or without the shutter. The burst amplitude is unknown; it needs a bench measurement of the thermal
step at eclipse exit.

### (c) Atomic-oxygen recombination drift

Effusion response with per-particle sensitivities; γ is the fraction of O that leaves the wall as O2.

| Case | Gain change | acc | prec | Arcs over \|nis\| 3 |
|---|---|---|---|---|
| γ constant 0.0 / 0.2 / 0.5 / 0.9 | 0 | 0.12-0.14 % | 0.56-0.62 % | 1/186 |
| Ramp 0.2 → 0.9 over 14 days | -7.6 % | 0.26 % | 0.59 % | 1/186 |
| Step 0.2 → 0.9 on day 7 | -7.6 % | 0.28 % | 0.99 % | 5/186 |

The per-orbit anchor absorbs a slow drift. A step gives an 8.5 % worst bin in the following day, is flagged
(\|nis\| up to 8.0, 4 of 11 arcs), and is gone a day later (0.02 % accuracy). These numbers depend on the assumed
per-particle sensitivity of atomic oxygen (0.80), which has not been measured.

### (d) Host attitude jitter

AR(1) pitch/yaw jitter, 60 s correlation time, thin orifice. "Corrected" divides the reading by T(θ) and weights the
anchor integral by the area factor, both at the attitude known to 0.5°.

| Jitter σ | Side/front area | Mean area factor | Uncorrected acc / prec | Corrected acc / prec |
|---|---|---|---|---|
| 2° | 1 | 1.027 | 2.63 / 1.17 % | 0.16 / 1.14 % |
| 2° | 3 | 1.082 | 8.17 / 1.25 % | 0.31 / 1.14 % |
| 5° | 1 | 1.065 | 6.46 / 1.32 % | 0.11 / 1.14 % |
| 5° | 3 | 1.203 | **20.28** / 1.59 % | 0.16 / 1.14 % |

Attitude couples through the host's drag area, not the orifice. Uncorrected, the product is biased by the mean area
increase, and 5° of jitter on a host with 3x side area crosses the 20 % accuracy benchmark. With the attitude known
to 0.5° every case is back at the no-jitter level.

## Not covered

- Storm-time composition change, C_D change and thermospheric winds (the other storm channels).
- Re-propagating the orbit through the injected density.
- An effusion-model rerun of F1-F7: `run_cell` still uses the mass-weighted `composition_factor`.
- An innovation gate for the 2-state filter of variant C.
