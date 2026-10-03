# Pre-registration: prospective test of the age-versus-practice result in the PT2026 and young cohorts

*Frozen 2026-10-03, before either cohort has a second re-exposure. Internal; not for distribution.*

## What is being tested

Retrospective analysis of 95 re-exposed mice (`build_section3_deconfound.py`, S3_13) found that age and task
exposure have opposite effects on 2-ABT behaviour: holding exposure fixed, older mice are less accurate, weight
the last reward less, repeat rewarded choices less and sit more often in the classifier's side-bias states;
each re-exposure does the reverse. The estimates come mainly from the KM cohort, whose members started the task
at 10–82 weeks. The PT2026 cohort (40 males, started at 7–23 weeks) and the young cohort (29 mice, started at
6–16 weeks, two re-exposures so far) will be re-exposed on a known schedule and will fill the
young-at-high-exposure cells the KM cohort lacks. This document fixes the predictions and the analysis before
those data exist.

## Reference estimates (SD of the measure per 10 weeks of age, exposure held fixed; and per re-exposure)

| measure | age effect, KM cohort only | age effect, all cohorts | exposure effect, all | age × exposure |
|---|---|---|---|---|
| accuracy | -0.23 | -0.19 | +0.33 | -0.013 (n.s.) |
| LR reward weight lag 1 | -0.21 | -0.18 | +0.37 | -0.026 (p < 0.05) |
| win-stay | -0.11 | -0.12 | +0.36 | -0.031 (p < 0.05) |
| Exploitation occupancy | -0.19 | -0.15 | +0.34 | -0.020 (p < 0.05) |
| Bias occupancy (L+R) | +0.20 | +0.17 | -0.28 | +0.009 (n.s.) |
| sticky-Q κ | +0.16 | +0.07 | -0.04 | -0.006 (n.s.) |
| median ITI (s) | -0.23 | -0.12 | -0.10 | +0.004 (n.s.) |

Source: `section3_lifespan/cache/deconfound_robustness.csv`, `plasticity_interaction_models.csv`.

## Predictions

P1 (primary). In the pooled model refit with the new blocks added, `y ~ age/10 wk + exposure + sex` with a mouse
random intercept, the age coefficient for **accuracy** will be negative and within the 95 % CI of the KM-only
estimate above; the exposure coefficient will be positive. Falsified if the age coefficient is ≥ 0 or its 95 % CI
excludes the KM-only value.

P2. The same holds for the **lag-1 reward weight** and **win-stay** (negative age, positive exposure), and for
**Bias occupancy** (positive age, negative exposure). Holm across the three.

P3 (cohort test). Adding cohort as a factor leaves the age coefficients within 0.05 SD of their values without it.
This is the direct test that the retrospective age effect was not a KM batch effect.

P4 (plasticity). The age × exposure interaction for win-stay and the lag-1 reward weight stays negative
(practice helps older mice less); falsified if it is ≥ 0 with a 95 % CI excluding the retrospective value.

P5 (classifier control). With block accuracy as a covariate, the age effects on Exploitation, Bias and
Random-exploration occupancy fall to |β| < 0.05 SD, as in S3_15. If a state measure retains an age effect beyond
accuracy, that is a new finding and is reported as such.

P6 (steady state, not reversal). Age raises P(high) on trials 1–2 after a reversal and lowers it from trial 6 on
(S3_19). Falsified if the trial 6–20 age coefficient is ≥ 0.

## Analysis plan (one command per step, no new choices)

1. Append the new export(s) to the `--data` list of `build_section3_states.py`; it recomputes the classified cache.
2. `build_section3_individual.py` (block scores), `build_section3_deconfound.py` (P1–P3), `build_section3_plasticity.py` (P4),
   `build_section3_artifact_control.py` (P5), `build_section3_block_position.py` (P6).
3. Blocks need ≥ 5 sessions; the first two sessions after a switch are not excluded (same as the retrospective run).
4. Inference exactly as above; report every coefficient with its CI next to the retrospective value. Deviations are
   logged here before interpretation.

## Power note

With PT and young added at two or more re-exposures the pooled model has ≈ 160 mice and ≈ 650 blocks. The
retrospective age coefficients (|β| 0.12–0.23 SD with CIs of ± 0.07) were estimated from 418 blocks; the new blocks
roughly halve the CI width, so a true age effect of 0.10 SD / 10 wk is detectable.
