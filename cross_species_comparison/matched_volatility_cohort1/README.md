# Matched-volatility mouse cohort (third arm)

Third arm of the marmoset-vs-mouse state-occupancy comparison started in
`analyses/RA6_9010_vs_8020/` (marmoset vs. Beron mice). This cohort is
the user's own WCL DREADD mice, run on a 2-ABT task with block lengths
volatility-matched to the marmoset task (median 27 trials here vs. 20
for marmoset vs. 33, with a long tail to 447, for the Beron mice).
Question: does the earlier marmoset-vs-Beron-mouse divergence reflect
SPECIES or ENVIRONMENT (block-length volatility)?

**Verdict** (see `manifest.json`'s `response_manifest.R_verdict` for the
full text): this cohort's 90-10 -> 80-20 reallocation looks like the
**Beron mouse pattern** (Bias up, exploration flat), not the marmoset
pattern (Bias down, exploration up) — despite having marmoset-matched
block lengths. That argues for species over environment, though two
caveats apply (below).

## Data source

`dreadd_1_cohort1.csv`, read directly from
`/Volumes/Neurobio/MICROSCOPE/Kevin/3-Experiments/2-Behavior/3-nosepoke_WL/2-Output/`
(not copied into this repo — network-volume path only). 7 mice
(WCL1-WCL7), 112,752 trials.

## Field mapping

See `loader.py`'s docstring for the full, verified-against-the-raw-file
mapping table (`Mouse ID`->`Mouse`, `Session ID`->`Session`, `Decision`->
`Choice_Binary`, `Reward`->`Outcome_Binary`, `Switch`->`PhysicalSwitch`,
`Target`->`High_Prob_Is_Right`, `Block ID`->`block_id`,
`Current Block Length`->`blockLength`). `loader.py` does NOT import or
modify `run_pipeline.py` — it maps this cohort's schema onto the column
names `run_pipeline.py`'s `add_rolling_features`/
`make_classify_state_updated_noAdapting`/`fit_sticky_model` already
expect, so those functions run completely unmodified on this data (same
convention `run_pipeline_marmoset.py` uses for the marmoset side).

## Data-quality findings (Step 0, reported and confirmed with the user before running anything)

- **Session order is two rounds, not one pass.** Every mouse runs
  90-10 -> 80-20 -> 90-10 -> 80-20 across Oct 2022-Feb 2023. Caught only
  after re-parsing `Session ID`'s embedded `MMDDYY` date — a naive
  string sort puts January sessions before October/November/December
  ones.
- **`treatment` is not constant DCZ.** 44 of 261 sessions are `saline`,
  and every one of them falls in the *second* round of 90-10 (never in
  80-20, never in 100-0).
- **No virus/group column in the raw file.** Inferred from a sibling
  `cohort1&2_ctrl_treatment.csv` in the same source directory, which
  lists control-virus mice by ID across cohorts 1+2: WCL2/WCL4/WCL5/WCL6
  appear there. By elimination within this cohort's 7 mice, WCL1/WCL3/
  WCL7 are inferred to be the active-DREADD group. **This is an
  inference, not a confirmed label** — carried through as
  `virus_group_inferred` in every output, reported but not interpreted
  in the primary analysis, per the user's own instruction.
- One 100-0 block (WCL6, first session) has `Current Block Length=409`
  while `Target` actually flips near its end — a real anomaly, confined
  to that one early/pre-training session, not the 90-10/80-20 data the
  main comparison uses.

## Pooling decision (user, 2026-09-22)

DCZ and saline sessions, and both rounds, are **pooled together** for
this pass — not split or filtered. `treatment` and
`virus_group_inferred` are still carried through as labels on every
output.

## Two disclosures

- All sessions were under DCZ or saline and half the cohort carries an
  active DREADD, so the pooled result here is a first look, not the
  reference third arm.
- **Corrected by the user, 2026-09-22** (an earlier draft of this
  disclosure claimed the opposite): this cohort is IDENTICAL to the
  Beron mice in training history, apparatus, and restriction protocol,
  and neither cohort has implants. The one genuine procedural
  difference from the Beron mice is that the WCL cohort had DCZ
  exposure and viral injection prior to training. With training/
  apparatus/restriction/implants ruled out, "still looks like Beron
  mice despite matched block-length volatility" sits on firmer ground
  for pointing at species — though DCZ/viral-injection exposure itself
  remains an untested difference, not yet ruled out as a contributor.

## Files

- `loader.py` — schema-mapping loader (see above).
- `plotting_wcl.py` — the Step-4 three-arm comparison figure.
- `matched_volatility_analysis.ipynb` — executed notebook, 0 errors, all steps.
- `manifest.json` — every number, exact session/field mapping, seeds, verdict.
- `figures/three_arm_comparison.svg`.
- Intermediate CSVs: `session_trial_counts_wcl.csv`, `occupancy_wcl.csv`,
  `paired_wcl_9010_8020_deltas.csv` (+ `_test.csv`), `loo_wcl_9010_8020.csv`,
  `bootstrap_group_wcl.csv` (+ `_per_id_wcl.csv`), `rl_fits_wcl_9010_8020.csv`,
  `rl_deltas_wcl.csv` (+ `_test.csv`), `performance_wcl.csv` (+ deltas/test),
  `block_lengths_wcl.csv`.

Nothing in `Final_Paper_Pipeline/` or `analyses/RA6_9010_vs_8020/` was
modified — marmoset and Beron-mouse values for the Step-4 figure are
read from that directory's existing CSVs, not recomputed.
