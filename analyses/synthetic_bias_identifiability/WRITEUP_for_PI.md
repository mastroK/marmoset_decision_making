# Does the "marmosets explore, mice go biased" result survive a fixed-strategy control?

*Synthetic-data identifiability study — internal write-up, 2026-09-25. Not for distribution.*

## Summary

You suggested we build synthetic animals whose strategy does not change and run them through our pipeline before trusting the cross-species result. We did, for both species. The answer is clear and it changes the story:

1. **The state classifier's occupancy shifts are produced by animals that change nothing.** A marmoset agent with a frozen choice policy, replayed through the real 90-10 and 80-20 sessions, reproduces the *entire* marmoset "reallocate into exploration" signature to within simulation noise (Bias −0.079 vs. real −0.079; Directed Exploration +0.121 vs. +0.116; Random Exploration +0.051 vs. +0.051). A frozen mouse agent produces a *larger* "Bias" increase than real mice show (+0.053 vs. +0.031). Neither species' classifier signature is evidence of a strategy change.
2. **The mechanism is identifiable.** For marmosets, the pipeline's "rolling accuracy" is a rolling *reward rate*. Dropping reward probability from 90% to 80% lowers it mechanically, even for identical choices, and the classifier relabels those trials as "exploration." For mice, the classifier's "Bias" state means "persistently on the low-probability side," which any reward-following animal does more often when rewards are noisier.
3. **There is a real species difference — a different one.** Fitting the choice history directly (Beron-style logistic regression) and testing *that* against the same frozen-strategy null: mice genuinely change policy when uncertainty rises — all six couple harder to the most recent trial (reward weight 2.06 → 2.46, choice-repeat weight 0.56 → 0.88, 6/6 up) — while marmosets show no consistent change (2 animals up, 3 down; all weights p > 0.27). Neither species changes its side preference (intercept: mouse p = 0.40, marmoset p = 0.59).
4. **For the new 80-20-trained cohort**, the logistic-regression parameters are a valid instrument (false-positive rate 2–6%, detects an introduced side bias of ≥ ~0.09 logit units with 6 mice) and the classifier occupancy is not (false-positive rate 100%).

## What we tested

For each real animal we fit a simple model of its choices at the baseline condition: how strongly it follows the side rewarded 1–5 trials ago, how strongly it repeats its own recent choices, and whether it favors a side. We then **froze** that model — no learning, no adaptation — and let it play through the animal's own real sessions in both conditions, block by block, with the same reward schedule the animal actually experienced. The only thing that differs between the frozen agent's two conditions is the reward odds. We ran the frozen agent through the exact same feature pipeline and classifier used for the real data, 200 times with different random seeds, and asked: what does the pipeline report?

Two readouts, for every run: (a) the classifier's state-occupancy change between conditions — the measure behind the original finding; (b) the refitted choice-model parameters — does the fitted policy appear to change?

A second set of agents were identical but had a side bias of size δ added at the condition switch (δ swept from 0.05 to 1.5 logit units), to measure how small a genuine bias change each readout can detect.

Calibration: the frozen agents reproduce the real animals' baseline behavior closely (state occupancies, accuracy, switch rate all within ~0.02 for mice, ~0.05 for marmosets, per animal). This is a faithful stand-in, not a caricature.

## Results

**Classifier occupancy (the original measure).** Strategy fixed, only reward odds changed:

| | Real animals | Frozen-strategy agent (mean ± SD over 200 runs) |
|---|---|---|
| Marmoset, 90-10 → 80-20, Bias_Total | −0.079 | −0.079 ± 0.005 |
| Marmoset, Directed Exploration | +0.116 | +0.121 ± 0.004 |
| Marmoset, Random Exploration | +0.051 | +0.051 ± 0.002 |
| Marmoset, Exploitation | −0.088 | −0.093 ± 0.006 |
| Mouse, 90-10 → 80-20, Bias_Total | +0.031 | +0.053 ± 0.004 |
| Mouse, Directed Exploration | −0.007 | +0.022 ± 0.002 |

The frozen agent's shift was "statistically significant" (paired t-test across animals, p < 0.05) in 100% of runs, both species, under all three threshold sets we have (marmoset-derived, mouse-calibrated, mouse-calibrated GMM). The apparent species divergence — marmosets into exploration, mice into bias — is what two frozen agents with different baseline habits and slightly different feature pipelines look like after the same reward-probability change.

**Choice-model parameters (the alternative measure).** Frozen agents produce no change (intercept false-positive rate 2% in mice, 6% in marmosets; every other weight at or near 5%). An introduced side bias is recovered accurately along the identity line and is detectable with ≥ 80% power from ~0.09 logit units (mouse and marmoset alike; ~0.11 with 15 sessions per condition instead of 25).

**What the real animals actually do.** Refitting the model on the real data:

- *Mice, 90-10 → 80-20:* reward-history weights rise at every lag in all six mice (1 trial back 2.06 → 2.46; 2 back 0.76 → 1.14; p ≤ 0.03); repeat-last-choice rises in all six (0.56 → 0.88); side preference unchanged. Mice become more driven by the most recent trial.
- *Marmosets, 90-10 → 80-20:* no parameter changes consistently (1-back reward weight 1.82 → 1.57, two animals up, three down; all p > 0.27); side preference unchanged. Marmosets carry the same policy into the harder condition.
- *Baseline difference:* mice are uniformly and tightly reward-locked (1-back weight 1.97–2.18 across six mice); marmosets are looser and far more individual (1.17–3.05 across five animals; one animal repeats choices strongly, another not at all).

See `figures/reward_kernels_by_species.svg` — the mouse lines shift up together at 80-20; the marmoset lines scatter.

## What this means

The classifier-based statement "when uncertainty rises, marmosets explore and mice become biased" should not be made: both halves are reproduced by agents that change nothing. The defensible cross-species statement, from the model that actually fits the choices, is roughly the reverse in spirit: **mice adapt their policy to a noisier world by leaning harder on the last trial; marmosets do not detectably change their policy.** Marmosets' apparent "exploration" is their already-stochastic baseline behavior scoring worse on a reward-rate-based accuracy measure.

On the specific question of whether mice "increase their bias": the classifier's Bias state operationally means "stuck on the wrong side," and a fixed reward-following policy does that more often when rewards are noisier — the frozen agent shows *more* of it than real mice do. The mice's true side preference (the intercept) does not change.

## Caveats

- One generative model. The frozen agent is a 5-lag history logistic regression; conclusions are about what *this pipeline* reports under *that* model of a fixed policy. The calibration supports it as a good stand-in, but it is not the animal.
- Marmoset power. Five animals, three with only 15 sessions at 90-10, and large individual differences. "No detectable change" is not proof of no change — but the marmoset point estimates go in both directions, which is weaker evidence for a hidden shared change than a consistent-but-underpowered trend would be. With n = 5 the Wilcoxon test cannot reach p < 0.05 at all; only the paired t-test is informative.
- Replayed schedules. The frozen agents replay the real block schedules, which in the live task may have depended on performance. Same limitation as RA7's null; disclosed, not corrected.
- The classifier's Bias readout is non-monotonic in δ: an introduced bias of ~0.75 logit units *cancels* the environment artifact and becomes undetectable. That readout cannot be rescued by a larger effect.

## Recommendations for the new cohort (80-20 → 90-10)

1. Pre-register the fitted choice-model parameters — intercept (side bias) and reward/choice-history weights — as the primary readouts. Power is adequate at 6 mice × ~25 sessions per condition (minimum detectable bias ≈ 0.09 logit units).
2. Report classifier occupancy only alongside its fixed-strategy null (the machinery exists: one command).
3. If the 80-20 → 90-10 switch is the manipulation, the mouse prediction from the current data is a *reduction* in last-trial coupling at 90-10 and no change in side bias.
4. Before any cross-species strategy claim, compare species at the level of fitted policy parameters (or residuals from each species' own null), not raw classifier occupancy.

## Addendum: the recommendations, implemented

**1–2. Pre-registration and the one command.** `PREREGISTRATION.md` freezes the plan for the new 80-20 → 90-10 cohort: primary readouts (LR intercept and history weights), directional predictions with reference magnitudes, verdict rules, power, exclusion rules, and the exact command. `analyze_cohort.py` is that command. Given a data file in the lab's own nosepoke export format (or Beron's), it produces the QC, the primary parameter table with prediction verdicts, and the classifier occupancy shift *automatically paired with its fixed-strategy null* — in about two minutes.

**3. Predictions, and a dress rehearsal on our own mice.** Run on the WCL DREADD cohort (7 mice, 80-20 → 90-10, DCZ/saline pooled, laser sessions excluded — the same data the matched-volatility analysis used): every predicted weight moved in the predicted direction (all reward-history and last-choice weights decreased at 90-10), but only b₂ reached significance (−0.19, 7/7 mice, p = 0.005); b₁ (−0.24, 5/7, p = 0.11), b₃ (−0.11, 6/7, p = 0.08) and c₁ (−0.11, 5/7, p = 0.26) were inconclusive, and the intercept did not change (p = 0.39), as predicted. So the *pattern* replicates in our own mice at roughly half the Beron magnitude; with 11–14 sessions per mouse at 80-20 this cohort is under-powered for the individual weights, which is exactly what the pre-registration's power section anticipates. The classifier's Bias_Total shift in these mice (−0.048) is close to its fixed-strategy null (−0.035; residual −0.012) — again, mostly the environment. On the Beron file the command reproduces the numbers in this document exactly.

**4. Species compared at the level of policy, not occupancy.** Per-animal parameter change at 90-10 → 80-20, marmoset vs. mouse, exact permutation test over all 462 relabelings of the 11 animals. The species differ on exactly the parameters the kernel figure suggested: 1-back reward weight (marmoset −0.26 vs. mouse +0.41, p = 0.022), 2-back reward weight (+0.13 vs. +0.38, p = 0.037), 1-back choice repeat (−0.09 vs. +0.32, p = 0.026), and two smaller terms (p = 0.03–0.05). They do **not** differ on side bias (−0.09 vs. +0.09, p = 0.34). Residuals from each species' own null tell the same story: marmoset residuals are zero for every state (z between −1 and +1); mice end up *more* exploitative and *less* biased at 80-20 than a frozen policy would (Exploitation +0.05, Bias_Total −0.02 relative to null). With five and six animals these are small-n tests and should be reported with the permutation p-values, but they are the honest form of the cross-species claim.

**5. Exploration proper.** The classifier's "exploration" was reward rate in disguise, so we asked whether anything real can be said about exploration once it is defined against the animal's own policy and values rather than against how often it was paid. Three measures, each computed identically on real data and on the frozen-policy agents (200 realizations), so each change has its own null: (i) *unpredictability* — the entropy of the animal's fitted choice policy given its recent history; (ii) *value-relative exploration* — how often the animal chooses the option its own (fixed) value model ranks lower, and whether those choices concentrate where the two values are close (directed) or not; (iii) *win-shift* — leaving an option that just paid off. At baseline the species differ as a trait: marmosets are the more stochastic, less value-locked animal (entropy 0.50 vs. 0.30 bits; P(lower-valued choice) 0.26 vs. 0.11; win-shift 0.07 vs. 0.03; β 1.2 vs. 2.1). When uncertainty rises, and after removing what a fixed policy predicts, the species move in *opposite* directions: **mice tighten hard** — far more predictable than a fixed policy (−0.14 bits below the null, z ≈ −26), fewer value violations than the null (z ≈ −15), fewer win-shifts, more lose-stay (+0.08), β up +0.7, all six mice — while **marmosets loosen slightly** — a little more unpredictable than a fixed policy (+0.026 bits above the null, z ≈ +3.5, 4/5 animals) and more win-shifts (+0.013 above the null, z ≈ +5.7, 5/5), with value-violation rate and β at the null. The species difference on the residuals is significant by exact permutation for unpredictability (p = 0.002), win-shift (p = 0.002), β (p = 0.009) and value violations (p = 0.019), and absent for directedness (p = 0.97). So there *is* a real species difference in exploration under uncertainty, and its direction matches the original intuition — marmosets edge toward exploring, mice toward exploiting — but the marmoset side is small (a ~5% rise in policy entropy, not the 12-percentage-point "exploration" the classifier reported) and the dominant effect is the mouse tightening. Caveats: five marmosets with substantial individuality; the β refit is a Q-learning model fit to (real and LR-generated) behavior and is reported as secondary; one marmoset (Sunflower) has a learning rate at the boundary under every estimator and is flagged.

## Where everything is

`analyses/synthetic_bias_identifiability/` in the `marmoset_decision_making` repository (local; not pushed).

- `synthetic_bias_identifiability.ipynb` — full analysis, 24 cells, every figure and number.
- `figures/two_species_null_vs_real_9010_8020.svg` — the headline figure (frozen agent vs. real, both species).
- `figures/reward_kernels_by_species.svg` — fitted policies per animal and their change.
- `figures/power_curve_bias_readouts.svg`, `figures/power_curve_marmoset_9010_8020.svg` — detectability of an introduced bias.
- `figures/calibration_real_vs_null_8020.svg`, `figures/calibration_real_vs_null_marmoset_9010.svg` — frozen agent vs. real baseline behavior.
- `figures/cross_species_param_deltas_9010_8020.svg`, `figures/cross_species_residuals_from_own_null.svg` — the species comparison done properly (policy parameters; residuals from each species' own null).
- `figures/exploration_real_vs_null_by_species.svg`, `figures/exploration_levels_by_species.svg` — exploration proper: the three policy/value-relative measures against their nulls, and their baseline levels (`run_exploration_measures.py`; notebook Section 6d).
- `manifest.json` — all numbers, plus plain-language verdicts (`response_manifest`).
- `PREREGISTRATION.md` — the frozen analysis plan for the new cohort.
- `analyze_cohort.py` — the one command for a new data file; `cohort_runs/beron_check/` and `cohort_runs/wcl_8020_9010/` are the two dress rehearsals (each has its own `report.md`).
- `run_calibration.py`, `run_sweep.py` — reproduce any run: `--species {mouse,marmoset} --from-cond --to-cond --n-mice --n-sessions-80 --n-sessions-90`.
