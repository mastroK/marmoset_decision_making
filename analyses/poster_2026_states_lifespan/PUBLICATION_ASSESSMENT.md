# Publication assessment: mouse decision-making across the lifespan (two-armed bandit)

*Independent review for Kevin Mastro, 3 October 2026. Reviewer did none of the work. Scope: `analyses/poster_2026_states_lifespan/` (Section 3 and its dependencies), the restricted frozen-policy / identifiability study in `analyses/synthetic_bias_identifiability/`, and enough of `Final_Paper_Pipeline/`, `cross_species_comparison/` and `REVIEWER_AUDIT.md` to judge the cross-species option. Nothing in the repository was modified except this file. A handful of numbers were re-derived from `section3_lifespan/cache/individual_block_scores.csv` and the other cache tables; those checks are listed in the Appendix so they can be reproduced.*

---

## 0. Two things before the science

**Housekeeping risk (please act on this before anything else).** `git status` shows the local `main` is **20 commits ahead of `origin/main`** (`mastroK/marmoset_decision_making`, a public remote). Those unpushed commits include the synthetic identifiability study (`25a9808`, `38bf814`, `777cc92`, `95a3296`) and all of the poster Section 3 work, and the working tree carries uncommitted modifications to `Final_Paper_Pipeline/.../RA6*` files and `analyses/RA6_9010_vs_8020/`. Both the identifiability study and the RA6 aging material are marked not-for-publication. A single `git push` publishes them. Move the restricted directories to a private repository (or a private branch that is never pushed) before anyone pushes the poster work.

**The main conclusion of this review, in one paragraph.** The dataset is excellent and rare (155 mice, 7,476 sessions, 3.1 M trials, ages 6–135 weeks, up to seven re-exposures per mouse). The analysis is careful, well-documented and unusually honest about caveats. But the headline claim, "age and practice pull in opposite directions and cancel", is **not identified by the data as a within-animal aging effect**. Within a mouse, age and re-exposure count are r = 0.97 collinear, so the mixed model's "age at fixed practice" coefficient is estimated from two sources only: (i) five groups of KM males that started the task at different ages (10, 21, 33, 60, 81 weeks), i.e. a between-shipment comparison, and (ii) irregular gaps between re-exposures (8.7–39 weeks), i.e. retention interval. In raw units, trained mice **do not decline**: young-started mice in the two long cohorts go from accuracy 0.608 at 35 weeks to 0.644 at 99 weeks (76 % improve), and old-started KM mice are flat from 79 to 114 weeks (0.608 → 0.607). Every "decline" number in the write-up (21 of 62 mice declining, 91 % of mice losing rewards, a year costing 11 rewards) is a counterfactual produced by subtracting the model's practice estimate; in raw terms 2 of 62 mice decline on accuracy and 7 improve. There is a publishable paper here, but it is a different paper from the one `AGING_TAKEAWAYS.pdf` describes, and today it sits at the field-journal tier (Neurobiology of Aging, eNeuro, GeroScience), not at eLife/Nature Aging, and nowhere near Neuron/Nature Neuroscience.

---

## A. Claims: solid, over-stated, drop

Numbering follows `AGING_TAKEAWAYS.pdf` (sections 2.1–2.8, 3, 4).

### A1. Solid (publishable as stated, with minor rewording)

| Claim | Evidence | Comment |
|---|---|---|
| The dataset itself: 155 mice, 418 re-exposure blocks from 95 mice, lifespan coverage 6–135 wk (S3_01) | `manifest_states.json`, `individual_block_scores.csv` | This is the asset. No comparable longitudinal 2-ABT dataset exists in the literature I could find. |
| Population-average state occupancy and raw performance are flat or rising across age (S3_03, 2.1 first sentence) | `block_summary_marmoset.csv`; my check: young-start KM+FA, retrain 1→6, accuracy 0.608→0.644, win-stay 0.937→0.958, lag-1 reward weight 1.39→1.66, all p < 0.001 (n = 45) | True and important. It should be the **lead result**, stated in raw units, not a foil. |
| Mice that **start** the task old perform worse at every re-exposure than mice that start young, within one cohort tested on one calendar (KM) | My check: KM start groups 10/21/33 wk at accuracy 0.62–0.63 vs 60/81 wk at 0.595–0.596 (exposure-adjusted per-mouse means); lag-1 reward weight Spearman over 37 mice −0.34, p = 0.04; cross-sectional Spearman(age, accuracy) at each re-exposure level within KM −0.38 to −0.53 (p ≤ 0.02 at four of five levels) | Solid as a *start-age / acquisition-age* effect. Not solid as an *ongoing aging* effect (see A2). Needs inference at the group level (5 groups, 7–8 mice each). |
| Response timing speeds up with age in every start group and within every mouse (3, "moderately confident" in the write-up) | S3_05, S3_13 (ITI −0.12 SD/10 wk pooled, −0.23 within KM); my check: KM start-group means fall monotonically 1.75→1.50 s (Spearman over groups −1.0, over mice −0.53, p = 0.001); 96 % of young-start mice are faster at retrain 6 than at retrain 1 | This is actually the **cleanest** aging signal in the dataset and the write-up under-sells it. Direction (older = faster) is unusual and needs a sensorimotor/impulsivity interpretation, not a "slowing" one. |
| Individual age slopes are reproducible across odd/even blocks (S3_10, 2.6 bullet 1) | `individual_measure_screen.csv`; my check: split-half rho holds **within cohort** for accuracy (KM 0.61, FA 0.55), win-stay (0.68, 0.49) and Bias occupancy (0.51, 0.49); fails within FA for Exploitation, ITI and reward weight | Solid for accuracy, win-stay, bias. Say "within cohort" explicitly; drop the measures that only replicate pooled. Note these are *raw* slopes (age + practice); a reproducible individual slope is an individual *trajectory*, not an individual *aging rate*. |
| Random-slopes LRT: between-mouse variance in slope is significant for all eight headline measures (2.6 bullet 2) | `individual_deep_A_random_slopes.csv` | Solid, same caveat: slope = age + practice. |
| First-block behaviour carries out-of-sample information about the later win-stay trajectory (S3_24) | held-out R² 0.29, Spearman 0.60, perm p < 0.005; confounds alone 0.18; AUC 0.72 vs 0.64 | Solid as an association. Over-stated as "predicts who will decline" (A2). |
| Accuracy as a covariate removes the age effect on every state-occupancy measure (S3_15 part A) | `artifact_control_A_accuracy_adjusted.csv`: Exploitation −0.15→−0.02, Bias +0.17→−0.01, Random-explore +0.14→−0.00 | Solid and, in light of the identifiability study, the only honest use of the classifier in this paper: *it adds nothing beyond accuracy*. |
| Frozen young policy replayed on later schedules shows no age trend in Exploitation/Bias (S3_15 part B) | `artifact_control_B_frozen_models.csv` | Solid for Exploitation and Bias. Not "no age trend at all": Random-explore occupancy of the frozen agent has age −0.09, p = 0.015 — the schedules alone produce a trend in one state. |
| The fitted 5-lag policy reproduces the real accuracy effects when replayed on common schedules (S3_20F, S3_25) | `policy_deep_E_policy_implied_accuracy.csv`: −0.96 vs −0.93 pp/10 wk; +1.68 vs +1.67 pp per re-exposure | Solid as a validation that the LR captures what differs between blocks. |

### A2. Over-stated (true in a narrow technical sense, misleading as written)

**2.1/2.2 "Age and practice pull in opposite directions and roughly cancel; per 10 weeks of age accuracy −0.19 SD, over a year close to one SD."**
What is actually estimated: a mixed model with age and exposure as fixed effects on 418 blocks where, within a mouse, the two predictors share 94 % of their variance (r = 0.97). The age coefficient is therefore identified by (i) between-mouse differences in age at a given exposure (dominated by the five KM start groups; FA started at 11–30 wk, the young cohort at 6–16 wk) and (ii) within-mouse deviations of age from the exposure-predicted age, which are exactly the gaps between re-exposures. My checks:

- *Mundlak decomposition* (age split into within-mouse and between-mouse parts): accuracy age-within −0.28 SD/10 wk, age-between −0.10 (p = 0.04); when exposure is also split, age-between falls to −0.07 (p = 0.15). The cleanly cross-sectional part of the age effect is a third of the headline and marginal.
- *Retention interval*: adding "weeks since previous block" as a covariate shrinks the age effect by ~30 % (accuracy −0.186 → −0.135; lag-1 reward weight −0.184 → −0.125; win-stay −0.122 → −0.096, p = 0.018) and the gap itself is significant for accuracy (−0.125 SD per 10 wk of gap, p = 0.03) and the reward weight (−0.19, p = 0.001). With gap *and* cohort in the model, win-stay's age effect is −0.054, p = 0.22. The within-mouse evidence for "aging" is largely "a longer break before this block".
- *Raw trajectories*: see §0. Young starters improve; old starters are flat. Under the write-up's model the flatness of the 14 old-start KM mice from 79 to 114 weeks requires practice (+1.7 pp × ~2 re-exposures) to offset aging (−0.9 pp × 3.5) almost exactly. The simpler reading is that trained mice are stable and mice trained late reach a lower level.

So the defensible statement is: "At matched re-exposure count, mice that started the task at 60–80 weeks performed worse than mice that started at 10–33 weeks (within one cohort and calendar), and blocks that followed a longer gap were worse; the mixed model attributes this to an age effect of −0.13 to −0.19 SD per 10 weeks that is offset by practice. Within trained mice, raw performance did not decline through ~100–115 weeks." The sentence "any aging claim that ignores exposure count has the wrong sign" should go; the honest version is "any aging claim from this design depends on how the collinearity between age and re-exposure is resolved."

**2.3 "The aging effect is a change in policy, not state occupancy."** The first half is fine (A1). The phrase "the result should be presented at the policy level" is right, but the policy-level age effects inherit every identification problem above. Also, "what survives accuracy adjustment is behavioural: win-stay, lag-1 reward and choice weights, ITI" — note that after accuracy adjustment the lag-1 *choice* weight age effect gets *larger* (−0.10 → −0.14) and κ flips sign (+0.07 → −0.05, p = 0.04); the write-up's selective reading of this table will be noticed.

**2.4 Policy anatomy (S3_20).** The kernel result (only lag 1 loses weight; lags 2–4 choice weights rise) is interesting and the figure is good. But: (i) every panel is "practice effect removed", so all differences are model counterfactuals (A2 above); (ii) win-stay sits at 0.95 with SD 0.022, so −0.12 SD = −0.0026 per 10 weeks = −0.014 per year, from 0.950 to 0.936 — the text should give this number; (iii) "commitment ... less driven by outcomes" and "switch less after repeated losses" are both consistent with a single lapse/noise increase, which the planned trial-level lapse model (write-up §6) has not yet tested; (iv) "aging looks like a partial undoing of practice in the kernel" is exactly what one expects if the "age" term is mostly a forgetting term.

**2.5 "Older mice are not slower to detect reversals."** The +0.15 SD age effect on P(high) at trials 1–2 after a reversal (`block_position_models.csv`) is the mirror image of lower steady-state accuracy: a mouse that is less often on the high side before the reversal is more often on the (new) high side immediately after it. It is not evidence about detection. Keep "trials-to-criterion lengthens because the asymptote is lower", drop "more likely to take the newly better side".

**2.6 "Many mice decline on their own; 21 of 62 significant declines against ~3 by chance."** The per-mouse exact permutation (`individual_deep_B_per_mouse_slopes.csv`) is run on *exposure-adjusted* scores: y − β_exp × (exposure − 1). Within a mouse, exposure and age move together, so this subtracts a ramp whose slope is the population practice estimate. The test then asks whether the mouse's raw trajectory is significantly *flatter than the population practice ramp*. Run on raw scores (same exact test, same 62 mice; my check) the counts are: accuracy 2 declines, 7 increases; win-stay 2 declines, 13 increases. The sentence "roughly a third of individually tested mice show a significant decline on their own" cannot stand. The honest statement: "21 of 62 mice improved significantly less across re-exposures than the population practice estimate predicts." Whether that is interesting depends on whether the reader accepts the practice estimate, which inherits its uncertainty (CI ± 0.10 SD) unpropagated.

**2.7 Reward cost (S3_25): "a year of age costs 11 rewards per session; the median mouse loses 14 rewards (6 %); 91 % of mice lose."** Same mechanism. Raw same-mice replay: earliest 223.9 → latest 229.4 rewards per session, median change +4.5, 30 % lose. Realized rewards per session: 192 → 268 (sessions get longer with practice: +49 trials per re-exposure vs −18 per 10 weeks). The reward-cost framing is a nice translation of a coefficient into units, but it must be labelled "counterfactual cost relative to a mouse that practised without aging", and the raw numbers must appear next to it.

**2.8 First-block prediction (S3_24).** The target is the practice-adjusted win-stay slope (A2 above). The strongest predictor is first-block ITI, and the "convergence" result (high starters decline more; `individual_deep_C_level_vs_slope.csv`, rho −0.53) sits on a measure with mean 0.95 and ceiling 1.0; the write-up admits ceiling is "not yet excluded". It also does not replicate within KM (partial rho −0.24, p = 0.20; `individual_deep_D2_level_to_slope_adjusted.csv`). Rephrase to "first-block timing and reward-following carry information about later win-stay trajectory (held-out R² 0.29); cohort-held-out replication pending; ceiling not excluded." Do not call it a predictor of decline.

**3. Age × exposure interaction ("practice helps older mice less").** p = 0.0002 for win-stay and 0.001 for the reward weight, but p = 0.09 for accuracy and absent for lose-switch, bias, κ, ITI. With a model whose main effects are this fragile, a 1-of-2 interaction is exploratory. Also: the KM table shows the 60-wk start group gaining as much across re-exposures as the young groups.

**3. Satiety (S3_23).** Coefficients of −0.0023 per 40 rewards per 10 weeks on a 0.95 base. The design cannot separate rewards collected from time on task because older mice collect fewer rewards per trial, which the write-up uses as the argument; a reviewer will say the interaction is a floor artifact of binning. Supplementary at most, with body weight or water intake if available.

### A3. Drop or move to supplement

- **All state-occupancy results as results** (S3_03, S3_03b, S3_04, S3_06, S3_13's state rows, S3_15's framing as a "control"). Given `artifact_control_A` and the identifiability study (§A4), the classifier's only role in the lifespan paper is the one sentence "occupancy changes were fully accounted for by accuracy". The poster plan (`POSTER_PLAN.md`, column 3) still leads with S3_03 and S3_13 state rows; that will not survive review if the identifiability study is known.
- **Serum biology (S3_17).** The write-up already says not to claim anything; agree. n = 36, end-of-life, batch-confounded. The one "surviving" pair (Hr vs right-bias slope) is a 1-in-84 grid hit on a classifier measure.
- **Fingerprint clusters (S3_11, S3_18).** Cohort, as the write-up says. Remove from the main text.
- **Left-vs-right bias asymmetry.** Box artifact; drop.
- **Sticky-Q κ.** 134 of 576 fits at a bound (`sticky_fits_log.json`); κ is a re-description of lose-switch (rho −0.98, S3_07 caveat). Drop or supplementary.
- **"Trajectory shape is close to linear"** (quadratic for win-stay p = 0.02 only): not a finding.

### A4. Does the frozen-policy / identifiability study change any lifespan wording?

It changes three things.

1. **The classifier is not a strategy readout.** `synthetic_bias_identifiability/WRITEUP_for_PI.md`: a marmoset agent with a frozen policy reproduces the entire marmoset 90-10 → 80-20 occupancy signature (Bias −0.079 vs −0.079 real; Directed Exploration +0.121 vs +0.116; Random Exploration +0.051 vs +0.051), and a frozen mouse agent produces a *larger* Bias increase (+0.053) than real mice (+0.031); the occupancy readout's false-positive rate under a fixed strategy is 100 %. Because the lifespan Section 3 already reaches the same conclusion by a different route (accuracy covariate; frozen replay), the two studies agree. The lifespan paper should state plainly that rolling-window state labels are a function of accuracy and reward statistics and carry no information about strategy beyond those inputs. Whether the identifiability study itself is cited is the lab head's decision; its *conclusion* must be reflected in how states are described, or a reviewer who notices that rolling accuracy is a deterministic function of choices and rewards will reach it independently.
2. **The LR history kernel is the right instrument, and its limitations apply here.** The identifiability study shows the 5-lag LR intercept and weights have nominal false-positive rates under a frozen policy but that reward-history weights have a small finite-sample sensitivity to reward statistics (lag-5 FP rate 9 %). In the lifespan data the reward schedule is fixed (80-20), so this is not a problem; but *session length* and *block length* vary with age and practice, and the kernel is fit per block with C = 100 regularisation on 2,000–5,000 trials — fine. State this.
3. **Section 2 and the cross-species option are undermined.** S2_04–S2_06 and the species-divergence headline ("marmosets explore, mice go biased") are reproduced by frozen agents. `FIGURE_SPEC.md` already keeps S2_06 off the poster; S2_04/S2_05 should also not be presented as strategy changes. This matters for option D2 below.

---

## B. The hostile review

Written as the reviewer who wants to reject.

**B1. Identification (fatal to the headline as written).** "The authors claim that age and practice cancel. Within an animal these are collinear (r = 0.97, Appendix). The age coefficient is identified by between-cohort start-age differences and by gaps between re-exposures. The former is a comparison between mice shipped or housed at different ages (the 60- and 81-week KM starters presumably came as aged animals); the latter is a retention-interval effect. Neither is aging in a trained animal. The raw data show improvement from 35 to 99 weeks. Please show the raw trajectories by start group and justify the decomposition."

**B2. Cohort = batch = sex = era.** KM is all male (38); Female_aging is 24 F / 12 M; the young cohort is mixed; PT2026 and WCL contribute first exposures only. Sex is in the model but is almost perfectly confounded with cohort; the "cohort-adjusted" robustness run (`deconfound_robustness.csv`) works only because KM has internal start-age spread. Era: all KM mice ran on the same calendar (2023-09 → 2026-02), so within KM, age differs between start groups by birth date, not by testing date — good for era, bad for batch.

**B3. Retention interval / forgetting.** Blocks after longer gaps are worse (gap −0.125 SD per 10 weeks for accuracy, −0.19 for the reward weight). The young cohort's only within-mouse step (23 → 62 weeks, gap 39 weeks) shows accuracy 0.618 → 0.587 and reward weight 1.32 → 1.17 (both p ≤ 0.005, n = 22) — the clearest within-mouse "decline" in the dataset, and it cannot be told from forgetting. No analysis manipulates or models retention interval.

**B4. Motivation and satiety.** Water-restricted mice; sessions shorten with age (−18 trials per 10 weeks at fixed practice) and lengthen with practice (+49 per re-exposure). Body weight, water intake and restriction schedule are not in the analysis. An older mouse that works fewer trials and follows the last reward less could simply value water less. The within-session analysis (S3_23) is not a motivation control; a progressive-ratio or free-reward probe is.

**B5. Sensorimotor.** ITI gets *shorter* with age; trial duration gets longer with age at fixed practice (+0.07 SD, n.s.) and shorter with practice. No nosepoke latency distributions, no reaction-time task, no video. "Older mice are faster" is as consistent with reduced deliberation or impulsivity as with anything cognitive.

**B6. Health, frailty, attrition, survivorship.** First-step attrition is by design (WCL and PT2026 were never re-exposed; 95 of the 103 eligible mice returned). But 22 of 71 KM+FA mice did not reach retrain 6, and they were older at retrain 1 (58 vs 37 weeks, p = 0.001): the oldest blocks are from young starters who survived, and the per-retrain cross-sectional age correlations vanish at retrain 6 (accuracy r = −0.05, n = 49). No health, weight or death-cause data. A table of attrition by cohort with reasons is required.

**B7. Ceiling and scale.** Win-stay 0.95 ± 0.022, lose-switch 0.20. The "convergence" and "high starters decline" results on win-stay are ceiling-prone; a logit transform or a per-trial logistic model is needed. Accuracy at 0.62 is low for an 80-20 task (Beron mice: 0.83); the authors should state block lengths and explain the low asymptote.

**B8. Multiplicity.** 35 candidate measures screened (S3_09), 8 headline measures × many models, 48 predictor-by-slope pairs (19 "surviving" FDR), a 12 × 7 serum grid. Pre-specification exists only for the forward test (`PREREGISTRATION_lifespan.md`), and that pre-registration's P1 does not distinguish "aging + practice" from "start-age level + stability" (both predict a negative age coefficient in the pooled refit).

**B9. One task, one readout.** All conclusions come from one nosepoke 2-ABT at 80-20. No reversal-free control, no deterministic schedule for comparison, no second task. "Decision-making across the lifespan" is a large title for one schedule of one task.

**B10. The classifier.** "The authors build three poster columns on a five-state classifier and then show, in their own control, that its age effects are entirely explained by accuracy. Why is it in the paper?" (And if the identifiability study is known: "The authors' own simulation shows the classifier reports strategy changes in agents with frozen strategies. The cross-species section should be withdrawn.")

**B11. Statistics.** Blocks are the unit with a mouse random intercept, but the critical contrast in KM is between five start groups — inference should be clustered at that level (my check: with start-group as the random effect the point estimates hold, but five clusters is a thin basis). The permutation null for individual slopes shuffles ages within mouse while holding exposure-adjusted values fixed, so it does not propagate the practice estimate's uncertainty. Exposure is entered linearly although FA's trajectory is U-shaped (0.639 at retrain 0, 0.580 at 1, 0.629 at 6).

**B12. Observational, no mechanism, no intervention, null biology.** As it stands the paper describes; it does not explain.

---

## C. Novelty against the literature

Searches run: aging and RL/reversal learning in rodents; individual differences in rodent cognitive aging; win-stay/lose-shift and aging; Beron et al. 2022; longitudinal behavioural aging cohorts and retest effects; state/strategy descriptions of bandit behaviour; human aging and RL; journal scopes. Sources are listed at the end.

**What is new.**
1. **Scale and design.** A 155-mouse, 3.1 M-trial, up-to-seven-re-exposure longitudinal 2-ABT spanning 6–135 weeks with trial-level data has no published counterpart that I could find. The closest longitudinal rodent cohorts (radial-maze exploration in female C57BL/6J, 4–18 months, PMC12740096; home-cage touchscreen battery at 4/12/22 months, Front. Behav. Neurosci. 2024) are smaller and test fewer times.
2. **The age-vs-practice cancellation in a rodent value-based task.** The idea itself is old and well established in humans (Salthouse 2010, *Neuropsychology*: retest effects positively bias longitudinal trends; Salthouse & Tucker-Drob 2008). In mice, the 2024 Frontiers paper reports that trained mice maintain performance at 12 months while naive mice decline, and the 2025 radial-maze paper states that learning effects from repeated exposure contribute to the stability of traits across the lifespan. So "practice masks aging" is a known phenomenon; what would be new is a *quantitative* decomposition in a value-based choice task with a trial-level policy readout — *if* the decomposition were identified (A2). As it stands the novelty claim should be "a large longitudinal dataset in which repeated testing produces no raw decline through two years, and the problem of separating age from practice is laid out explicitly".
3. **Policy-level characterisation (lag-1 reward weight, commitment, lose-switch).** Partially new. The human literature is explicit that older adults update less from recent outcomes and represent uncertainty worse (Nassar et al. 2016, *Nat. Commun.*; "How age affects reinforcement learning", PMC6326664; Eppinger reviews). In mice, the 5-armed bandit study (Neurobiology of Aging 142:8–16, 2024) finds a reduced *negative* learning rate at 18 months and a non-monotonic inverse temperature; the 2023 bioRxiv from Hwang et al. (Rosalind Franklin) reports reduced exploration and learning in older mice, reversed by posterior parietal stimulation; aged rats show altered lose-shift sensitivity and reduced reward sensitivity in VTA neurons. The lifespan result "only the most recent trial loses weight; older mice switch less after repeated losses" is a finer-grained version of the same theme. It is not a new direction; it is a new resolution, and only as good as the identification.
4. **Individual-trajectory reliability.** Individual differences in rodent cognitive aging are canonical (Gallagher, Burwell & Burchinal 1993, *Behav. Neurosci.* 107:618, aged-impaired vs aged-unimpaired rats; B6-BXD panel, heritability 0.5–0.7). Showing *reproducible individual trajectories* (odd/even blocks) in a value-based task is a modest methodological novelty; the field has mostly used two time points.
5. **First-block predictor.** The radial-maze longitudinal paper already shows that performance at 4 months is a "remarkably reliable indicator" at 18 months. The lifespan result adds that first-block *timing* (ITI) relates to later win-stay trajectory. Modestly new; fragile (ceiling, cohort).
6. **Reward-cost framing.** Presentational, not scientific. Useful for an abstract, no novelty.
7. **State-based description.** Not new (GLM-HMM, Ashwood et al. 2022 *Nat. Neurosci.*; many since) and, per the lab's own identifiability study, not valid as a strategy readout in this form. The rule-based rolling-window classifier is a step backwards from GLM-HMM, and the marmoset preprint's reviewers (bioRxiv 2 July 2026, no evaluations yet per Sciety) may say so.

**What is not new.** Older rodents and humans weight recent outcomes less; practice masks decline; individuals age differently; early performance predicts later performance.

---

## D. Is there a paper?

**Option 1 — Standalone mouse lifespan paper (as currently framed).**
Central claim: age and practice cancel; policy-level aging; individual decliners; first-block prediction.
In hand: everything in S3_13–S3_25.
Required: it would be rejected on B1–B3 at any journal with a quantitative reviewer. To rescue the framing as written you would need the prospective PT2026/young-cohort data *with a retention-interval manipulation* (see H9). Risk: high. Not recommended in this form.

**Option 1b — Standalone mouse lifespan paper, reframed (recommended).**
Central claim: In a 155-mouse longitudinal 2-ABT, trained mice show no raw decline in value-based choice through ~100–115 weeks; performance at re-exposure is set by age at first training and by retention interval; response timing speeds monotonically with age; individual trajectories are reproducible and partially predictable from the first block; rolling-window behavioural states add nothing beyond accuracy. The age-vs-practice mixed model is presented as *one* decomposition with its identification stated, alongside the acquisition-age reading, with the pre-registered forward test as the arbiter.
In hand: nearly all of it; needs the raw-trajectory figures, Mundlak/gap models, attrition table, logit-scale win-stay, cluster-robust KM inference (1–2 weeks of analysis).
Risk: moderate. This is a Neurobiology of Aging / eNeuro / GeroScience paper now; with the forward test it becomes an eLife / PLOS Biology candidate.

**Option 2 — Lifespan as a section of the cross-species states paper.**
Central claim: one classifier, three species/contexts.
In hand: Sections 1–3 of the poster.
Required: nothing can fix the fact that the classifier's cross-condition and cross-species signatures are reproduced by frozen agents (A4). Folding the lifespan work into that paper ties the strongest asset (the mouse cohort) to the weakest claim. If the marmoset preprint proceeds to review, keep the mouse lifespan out of it.
Risk: very high. Not recommended.

**Option 3 — Resource / methods paper.**
Central claim: a longitudinal lifespan 2-ABT dataset (155 mice, 3.1 M trials, trial-level, with ages, sex, cohort, re-exposure structure) plus a validated per-block policy-fitting and individual-trajectory toolkit (split-half, exact permutation, cohort-held-out prediction), and the retest-confound analysis as a worked example.
In hand: data, code (`build_section3_*.py`), caches. Required: data curation to a public format, documentation, the WCL/PT2026 first exposures, a Data Descriptor–style methods section; ideally paired with the 1b paper.
Risk: low. Venues: *Scientific Data* (descriptor only, no conclusions), *eNeuro* Methods/New Tools, *GigaScience*. This is the option most likely to be *used* by others and is a sensible companion to 1b, not a substitute.

**Option 4 — "Retest effects in rodent cognitive aging" methods/perspective paper.**
Central claim: in repeated-testing lifespan designs, practice and age are collinear within animal; show with this dataset how the sign of the "age effect" depends on the decomposition; give the design rules (staggered start ages in one birth cohort, randomised retention intervals, late-start arms). Short, pointed, citable.
In hand: all of it after the Appendix analyses. Risk: low. Venues: *Neurobiology of Aging* (brief communication), *eNeuro*, *GeroScience*, *Behavioral Neuroscience*. Could be merged into 1b as its Discussion.

**Option 5 — The upgraded aging paper (what Section H builds toward).**
Central claim: aging reduces outcome-driven updating in value-based choice in mice, shown prospectively with retention interval controlled, with individual aging rates that are reproducible and linked to a physiological or neural marker measured in the same animals.
In hand: the retrospective cohort and the first-block association. Required: H9–H12 (and ideally H11). Risk: moderate-high, 1.5–2.5 years. Venues: eLife, PLOS Biology, Nature Aging, Nature Communications.

---

## E. Target journals, ranked by realistic fit for what is in hand (Option 1b)

The list below is not restricted to the brief's examples. General-interest journals are included so the reasoning is explicit. "Now" = Option 1b as reframed; "with H" = after the Section H work.

| Rank | Journal | Fit now | Why |
|---|---|---|---|
| 1 | **Neurobiology of Aging** | High | Scope is exactly "behavior ... in which the primary emphasis involves mechanisms of nervous system changes with age"; publishes large-cohort rodent behavioural aging including the closest prior (5-armed bandit, 2024). Reviewers will be aging-behaviour specialists who know the retest problem. Realistic home for 1b and for Option 4. |
| 2 | **eNeuro** | High | SfN journal that explicitly welcomes negative results, methods and confirmation; tolerant of "the headline does not hold up, here is why" papers; rigorous statistics expected. Good for 1b + the retest message; also for Option 3 (Methods/New Tools). |
| 3 | **GeroScience** | Good | Broad geroscience scope including observational studies; large lifespan cohorts valued; behaviour is a minority topic so the mouse-bandit angle will read as fresh. Reviewers may be less expert in RL, which cuts both ways. |
| 4 | **Journal of Neuroscience** | Moderate | Behavioral/Systems section would consider it, but J Neurosci wants a mechanistic or conceptual advance; "policy-level aging effect that may be forgetting" will not clear the bar. With H9 (prospective, interval-controlled) and the kernel result it could. |
| 5 | **Learning & Memory** / **Behavioral Neuroscience** | Good (lower visibility) | Natural fits for retention-interval, practice and acquisition-age content; L&M has a history with aging and reversal (e.g., the 2008 aging/reward-learning paper). Safe, lower impact. |
| 6 | **Communications Biology** | Moderate | Nature Portfolio OA with "less stringent criteria for impact and significance than Nature Communications"; accepts secondary data analysis and computational methods; the dataset size helps. Would want the forward test or a cleaner identification. |
| 7 | **Aging Cell** | Low–moderate | Scope asks for a "major new contribution to the understanding of aging" and is mechanism-oriented; behaviour-only, observational, no biology link will be desk-rejected. Only with H11. |
| 8 | **eLife** (Reviewed Preprint) | Moderate now, good with H9 | Publication is guaranteed once reviewed, but the public eLife Assessment would currently read roughly "useful / incomplete" on the aging-vs-practice claim given B1–B3. Note eLife was dropped from the 2025 JCR; weigh that for the first author's career. After H9 and the reframing, "important / convincing" is plausible. |
| 9 | **Cell Reports** | Low–moderate | Would require the prospective replication plus some mechanism or biology; current form lacks both. |
| 10 | **PLOS Biology** | Low now, moderate with H9–H11 | Likes large, careful, pre-registered datasets with a conceptual message; the retest-confound story could carry it if the prospective arm confirms. |
| 11 | **Nature Communications** | Low now, moderate with H9 + H11 | Needs a clear advance beyond the field journal tier: prospective, interval-controlled aging effect plus an individual-difference marker. |
| 12 | **Nature Aging** | Low now, possible with H9 + H11 (+ H12) | "Highly selective"; welcomes animal models but expects translational or mechanistic payoff. A behaviour-only observational cohort will not be sent out. |
| 13 | **Current Biology** | Low | Short-format, wants one crisp new finding; the crisp finding ("practice masks aging") is known in humans and the identification is contested. |
| 14 | **Neuron / Nature Neuroscience** | Not justified | No circuit, no manipulation, no mechanism; behaviour-only lifespan descriptions do not appear in these journals without a neural component. |
| 15 | **Nature / Science / Cell** | Not justified | Nothing in hand or in Section H gets there; say so plainly so no time is spent on it. |

Where the work sits today: a strong field-journal paper (ranks 1–3). The ceiling without new experiments is roughly rank 6–8. The ceiling with Section H done well is ranks 8–12.

---

## F. Draft abstract (≈200 words, strongest option = 1b, solid claims only)

> Cognitive aging is usually inferred from cross-sectional comparisons or from longitudinal designs in which repeated testing confers practice. We followed 155 mice (6–135 weeks of age; 7,476 sessions; 3.1 million trials) in a probabilistic two-armed bandit, with 95 mice re-exposed to the task up to six times across their lives. Within trained mice, choice accuracy, reward-following and win-stay did not decline through 100–115 weeks; they improved or held steady with each re-exposure, while inter-trial intervals shortened monotonically with age in every group. Mice that first learned the task at 60–80 weeks performed worse at every subsequent re-exposure than mice trained at 10–33 weeks, and blocks that followed longer intervals since the last exposure were worse. A mixed model attributing these patterns to opposing age and practice effects implies an age-related loss of outcome-driven updating concentrated on the most recent trial, but within-animal age and practice are nearly collinear, so this decomposition rests on between-group and retention-interval contrasts. Individual trajectories were reproducible across independent halves of each mouse's data within cohort, and first-exposure behaviour carried out-of-sample information about later win-stay trajectory. Rolling-window behavioural-state labels added nothing beyond accuracy. The dataset and a pre-registered prospective test are provided to separate aging from practice directly.

(About 215 words; trim the last two sentences to reach 200 if needed.)

---

## G. Prioritised to-do (five items that most raise acceptance odds)

1. **Reframe the identification and show the raw data.** Lead with raw within-mouse trajectories by cohort and start group (young starters improve 35 → 99 wk; old starters flat 79 → 114 wk; young cohort drops 23 → 62 wk after a 39-week gap). Report the Mundlak within/between decomposition and the retention-interval covariate in the main text. State explicitly that "age at fixed practice" is identified by five KM start groups and by gaps. Downgrade win-stay. (1–2 weeks.)
2. **Remove counterfactual counts from the headline.** Replace "21 of 62 mice decline" and "91 % lose rewards" with raw counts alongside practice-adjusted ones, labelled as such; or drop S3_21C and S3_25C. Re-run the first-block prediction with a cohort-held-out split (train KM, test FA) and a logit-scale win-stay. (1 week.)
3. **Take the classifier out of the results.** Keep one supplementary figure showing occupancy effects vanish with accuracy as covariate. Decide, as lab head, whether the identifiability study is cited; either way, do not present occupancy as strategy in Sections 2 or 3. (Days, plus a decision.)
4. **Add the missing controls that exist in the data.** Attrition/survivorship table by cohort with reasons; equal-length session truncation (first N trials) to check the age effects; trials-per-session as an engagement covariate; cluster-robust inference at the KM start-group level; non-linear exposure term for FA. (1–2 weeks.)
5. **Lock the prospective test so it can arbitrate.** Amend `PREREGISTRATION_lifespan.md` so that P1 distinguishes "aging + practice" from "start-age level + stability" (predict the *within-mouse* change in PT2026 and the young cohort at matched exposure), and randomise the retention interval between re-exposures within PT2026 (see H9). This is the single change that turns a field-journal paper into an eLife/PLOS Biology candidate.

---

## H. What would raise the impact

Separated into analyses on existing data (cheap; mostly needed for *credibility*, not venue) and experiments needing new animals or measurements (what actually moves the venue). For each: question, why the higher tier demands it, data/cohort, effort, which claim it upgrades, and whether it plausibly changes the venue.

### H-A. Analyses on existing data

**H1. Identification analyses (Mundlak decomposition; retention-interval covariate; start-group-level inference).**
Question: how much of the "age" effect is between-mouse start age, how much is within-mouse gap? Why demanded: any statistical reviewer at any tier. Data: `individual_block_scores.csv`. Effort: days (done once in the Appendix). Upgrades: 2.1/2.2 from "over-stated" to "stated correctly". Venue: does not raise it; prevents rejection.

**H2. Raw-trajectory figures and the acquisition-age reading.**
Question: do trained mice decline at all; is the start-age level effect the whole story? Why demanded: the raw data contradict the headline. Data: existing. Effort: days. Upgrades: the lead result. Venue: makes 1b viable at ranks 1–3.

**H3. Trial-level mixed logistic choice model with lapse/noise, fit per block, and logit-scale win-stay.**
Question: is the age (or gap) effect a reduced outcome weight, a higher lapse rate, or both? Why demanded: J Neurosci/eLife-level reviewers will ask whether "less driven by outcomes" is decision noise. Data: `trials_classified_marmoset_thresholds.parquet`. Effort: 1–2 weeks. Upgrades: 2.4 (policy anatomy) and removes the ceiling objection to 2.8. Venue: modest; helps ranks 4–8.

**H4. Session-length equalisation and engagement covariates.**
Question: do the age effects survive restricting every session to its first N trials, and controlling trials-per-session? Why demanded: motivation is the first alternative any aging reviewer raises. Data: existing. Effort: days. Upgrades: B4. Venue: prevents rejection; does not raise.

**H5. Attrition and survivorship table; health notes if the colony records exist.**
Why demanded: standard for lifespan cohorts (GeroScience, Nature Aging require it). Effort: days. Venue: prevents rejection.

**H6. Cohort-held-out prediction (train KM, test FA, and vice versa) for S3_24.**
Question: is the first-block association portable? Why demanded: leave-one-mouse-out within a pooled set is not external validation. Effort: days. Upgrades: 2.8. Venue: if it replicates across cohorts, this becomes the paper's most quotable individual-differences result; still field-tier alone.

**H7. Acquisition at retrain 0 vs start age (S3_08 extended).**
Question: do old starters acquire the task normally (S3_08 says P(high) at first exposure does not depend on age) yet perform worse at re-exposure — i.e., is the deficit in *retention/reconsolidation* rather than learning? Data: existing, 147 first-exposure mice. Effort: 1 week. Upgrades: converts the start-age effect into a specific hypothesis (impaired retention across months) that H9/H10 can test. Venue: conceptual sharpening; helps ranks 6–10.

**H8. Things that will not change the venue (do them only for completeness or drop them).** Mouse-calibrated thresholds (S3_03b); satiety binning refinements (S3_23); sex analyses with 12 FA males (S3_18); the serum grid (S3_17; n = 36, end-of-life, already null); sticky-Q κ; left/right bias asymmetry; fingerprint clustering. None of these will move a reviewer at any tier.

### H-B. Experiments needing new animals, new schedules, or new measurements

**H9. Prospective, interval-randomised re-exposure in PT2026 (40 males) and the young cohort (29 mice).**
Question: does a trained mouse's policy change with age when retention interval is controlled? Design: randomise half of PT2026 to re-exposure every ~12 weeks and half to every ~24–30 weeks (or a crossover: short-long-short vs long-short-long), block lengths fixed, 10–14 sessions per block; pre-register the within-mouse change at matched exposure and the gap effect. Why demanded: it is the only way to separate aging from forgetting and from start-age; every tier above rank 5 will ask for it. Effort: the cohorts are already running; the cost is committing to the schedule now and ~18–24 months of calendar. Upgrades: 2.1–2.4 from "model-dependent" to "prospectively tested". Venue: the single largest lever; moves the paper to eLife/PLOS Biology range (ranks 8–10) if it confirms, and to a clean negative-result paper if it does not.

**H10. In-house late-start arm.**
Question: is the start-age deficit aging or shipment/batch? Design: hold back ~16 mice from the same birth cohort as the young cohort, house identically, train naive at 60–80 weeks, compare their retrain-0 and retrain-1 blocks with their littermates'. Why demanded: the KM 60/81-week starters are the backbone of the cross-sectional age effect and a reviewer will ask where they came from. Effort: animals aged in-house for a year; modest running time. Upgrades: A1 "start-age effect" from batch-confounded to clean. Venue: needed for ranks 8+; also strengthens ranks 1–3.

**H11. A biological marker measured in the same mice, at more than one time.**
Question: do individual trajectory slopes (or the first-block predictor) relate to a physiological or neural variable? Options the lab already has: slice electrophysiology (the aging slice E-stim project) on a subset at end of life, stratified by behavioural trajectory class; MoSeq home-cage video at each re-exposure (frailty, locomotor, grooming syllables) as a time-varying covariate; serum markers at each re-exposure rather than end-of-life only. Why demanded: Aging Cell, Nature Aging and Nature Communications will not take behaviour-only; eLife/PLOS Biology will take it but assess it as descriptive. Effort: large (6–18 months, cross-project coordination); MoSeq is the cheapest because it is non-terminal and can ride on existing re-exposures. Upgrades: the individual-differences claim from "reproducible" to "biologically anchored". Venue: necessary (not sufficient) for ranks 7, 11, 12. Caveat: the current serum test is null at n = 36; do not promise this will work.

**H12. Motivation and sensorimotor probes added to each re-exposure.**
Question: is reduced reward-following reduced reward value or reduced deliberation? Design: body weight and water intake logged; one progressive-ratio or free-reward session per re-exposure block; nosepoke latency distributions from the existing logs; a simple detection/reaction-time task if the rig allows. Why demanded: B4/B5 at every tier above rank 3. Effort: small per block if started now in PT2026. Upgrades: 2.4 and the ITI result (A1) from ambiguous to interpretable. Venue: prevents rejection at ranks 4–10; does not by itself raise.

**H13. A second schedule or task in a subset.**
Question: does the start-age / aging effect generalise beyond 80-20? Design: a 90-10 or deterministic block within the PT2026 re-exposures (the lab's `analyze_cohort.py` from the identifiability study already handles 80-20 → 90-10 with its own frozen-policy null). Why demanded: "one task" (B9) at ranks 6+. Effort: moderate; adds sessions. Upgrades: generality. Venue: helps ranks 6–10.

**H14. Causal or circuit manipulation.**
Question: mechanism. Why demanded: Neuron / Nature Neuroscience require it. Effort: a different project (e.g., the Hwang et al. parietal-stimulation route, or dopamine-system manipulation in aged mice). Venue: this is the only path to ranks 14, and it is not realistic within this project's scope; recommended only if the lab wants a multi-year programme.

**H15. Cross-species aging (marmosets).**
Not a path: five animals, restricted RA6 data, and the classifier issue. Do not spend effort here for this paper.

**Summary of H.** H1–H6 are required for credibility and cost two to four weeks; they make Option 1b publishable at ranks 1–3 but do not raise the venue. H9 is the one lever that changes tier and it is largely a scheduling decision for cohorts that already exist. H10 and H12 remove the two alternative explanations a higher-tier reviewer will insist on. H11 is what Nature Aging / Aging Cell would need and is the riskiest. H8 and H15 should be dropped.

---

## Appendix: checks run for this review (reproducible from the cache)

All on `section3_lifespan/cache/individual_block_scores.csv` (565 blocks, 147 mice; 418 blocks with retrain ≥ 1 from 95 mice), cohort from `sticky_fits_by_block.csv`, `python3 = /Users/kevinmastro/miniforge3/envs/bandit_env/bin/python3`, statsmodels `mixedlm` with REML, z-scored outcomes, random intercept per mouse unless stated. No file in the repository was changed.

1. **Collinearity.** r(age, exposure) across blocks 0.78 (`manifest_deconfound.json`); within mouse 0.97; between mouse (mouse means) 0.37.
2. **Mundlak decomposition** (`y ~ age_within + age_between + exposure + sex`): accuracy age_within −0.28 (p < 0.001), age_between −0.10 (p = 0.04); win-stay −0.12 / −0.12 (p = 0.005); reward weight −0.30 / −0.10 (p = 0.02). With exposure also split: age_between accuracy −0.07 (p = 0.15), reward weight −0.08 (p = 0.055), win-stay −0.10 (p = 0.03), Exploitation −0.08 (p = 0.06).
3. **Retention interval** (gap since previous block, mean 14.5 wk, range 8.2–39.5; `y ~ age + exposure + gap + sex`): accuracy age −0.186 → −0.135 (p = 0.002), gap −0.125 (p = 0.03); reward weight −0.184 → −0.125, gap −0.188 (p = 0.001); win-stay −0.122 → −0.096 (p = 0.018), with cohort added −0.054 (p = 0.22); Exploitation −0.150 → −0.120; Bias +0.165 → +0.126; lose-switch −0.085 → −0.066 (p = 0.17); ITI −0.116 → −0.090 (p = 0.052).
4. **Cross-sectional Spearman(age, measure) at each re-exposure level**, all cohorts: accuracy r1 −0.24 (p = 0.02, n = 95), r2 −0.15, r3 −0.14, r4 −0.23, r5 −0.28 (p = 0.03), r6 −0.05 (n = 49); reward weight −0.25, −0.21, −0.39, −0.36, −0.35, −0.14; win-stay −0.15, −0.17, −0.42, −0.40, −0.41, −0.27. Within KM: accuracy −0.38, −0.43, −0.25, −0.44, −0.53, −0.00. Spearman(start age, retrain-1 accuracy) pooled: −0.08, p = 0.44.
5. **KM start groups** (first-exposure ages 10/21/33/60/81 wk; 8/8/7/8/7 mice). Exposure-adjusted per-mouse accuracy means 0.625/0.628/0.622/0.595/0.596 (Spearman over mice −0.28, p = 0.10); reward weight 1.57/1.45/1.35/1.29/1.33 (−0.34, p = 0.04); ITI 1.75/1.64/1.53/1.51/1.50 s (−0.53, p = 0.001). Mixed model with start group as the random effect (5 clusters): accuracy age −0.21, reward weight −0.19.
6. **Raw within-mouse change.** Young-start (≤ 35 wk) KM+FA mice, retrain 1 (mean age 35 wk) → retrain 6 (99 wk), n = 45: accuracy 0.608 → 0.644 (Wilcoxon p < 0.001; 24 % decrease), reward weight 1.39 → 1.66 (23 % decrease), win-stay 0.937 → 0.958 (29 % decrease), ITI 1.71 → 1.48 s (96 % decrease). Old-start KM (≥ 55 wk, n = 14): accuracy 0.608 at 79 wk → 0.607 at 114 wk (median 3 blocks). Young cohort retrain 1 (23 wk) → 2 (62 wk; gap 39 wk), n = 22: accuracy 0.618 → 0.587 (p < 0.001), reward weight 1.32 → 1.17 (p = 0.005). FA cohort means by retrain 0–6: accuracy 0.639, 0.580, 0.589, 0.617, 0.635, 0.617, 0.629 (U-shaped).
7. **Per-mouse exact permutation on raw vs adjusted scores** (62 mice with ≥ 4 blocks; 5 with 4 blocks, 9 with 5, 48 with 6): adjusted (as in `individual_deep_B_counts.csv`) accuracy 21 decline / 1 increase, win-stay 21 / 0; raw accuracy 2 decline / 7 increase, win-stay 2 / 13. Adjusted slopes negative in 53/62 (accuracy) and 49/62 (win-stay) mice; raw slopes negative in 22/62 and 11/62.
8. **Reward cost, raw vs adjusted** (`reward_cost_blocks.csv`, same 64 mice earliest vs latest): replay rewards/session raw 223.9 → 229.4 (median +4.5; 30 % lose) vs adjusted 223.9 → 211.5 (−13.6; 91 % lose); real rewards/session raw 192.5 → 268.2 (14 % lose); real rewards/100 trials raw 56.0 → 57.9. Trials per session: age −18.0 per 10 wk (p < 0.001), exposure +48.7 per re-exposure.
9. **Attrition.** 147 retrain-0 mice; 95 returned. Non-return: WCL 10/10 and PT2026 34/34 by design; KM 1/38, FA 2/36, young 5/29. Returned vs not: no difference in first-block accuracy (0.645 vs 0.642), win-stay, reward weight, ITI. KM+FA mice reaching retrain 6: 49/71; droppers were older at retrain 1 (58 vs 37 wk, p = 0.001) with the same accuracy (0.605 vs 0.610). Mice with ≥ 4 vs < 4 blocks differ in first-re-exposure ITI (1.70 vs 1.56 s, p < 0.001; cohort) but not accuracy or win-stay.
10. **Raw units of headline effects** (SD across blocks): accuracy 0.050 → −0.19 SD = −0.93 pp per 10 wk; win-stay 0.022 → −0.0026 per 10 wk (0.950 → 0.936 per year); lag-1 reward weight 0.354 → −0.065 logits per 10 wk on a mean of 1.50; lose-switch 0.068; ITI 0.20 s.
11. **Marmoset preprint status** (Sciety, 3 Oct 2026): "Reward predictability shapes decision making states and exploitative control in marmosets", Mastro, Stanwicks, Schoenbeck, Melain, Johnson, Sabatini, Stevens; bioRxiv 10.64898/2026.06.30.734629, posted 2 July 2026; no evaluations listed.

### Sources consulted (web)

- Beron, Neufeld, Linderman, Sabatini (2022) PNAS 119(15):e2113961119 — https://pmc.ncbi.nlm.nih.gov/articles/PMC9169659
- Nonlinear age-related differences in probabilistic learning in mice: a 5-armed bandit task study, Neurobiology of Aging 142:8–16 (2024) — https://pure.fujita-hu.ac.jp/en/publications/nonlinear-age-related-differences-in-probabilistic-learning-in-mi/
- Hwang et al., Parietal stimulation reverses age-related decline in exploration, learning, and decision-making, bioRxiv 2023.10.21.563408 — https://www.biorxiv.org/content/10.1101/2023.10.21.563408v1
- Longitudinal Testing of Exploratory Behaviour in Mice Reveals Stable Cognitive Traits Across the Adult Lifespan — https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12740096/
- Cognitive training of mice attenuates age-related decline in associative learning and behavioral flexibility, Front. Behav. Neurosci. 2024 — https://www.frontiersin.org/journals/behavioral-neuroscience/articles/10.3389/fnbeh.2024.1326501/pdf
- Salthouse (2010) Neuropsychology, practice effects and longitudinal change — https://pmc.ncbi.nlm.nih.gov/articles/PMC2933088 ; Salthouse & Tucker-Drob (2008) — https://labs.la.utexas.edu/tucker-drob/files/2015/02/Salthouse-Tucker-Drob-2008-NP-Implications-of-short-term-retest-effects-for-longitudinal-change.pdf
- Gallagher, Burwell, Burchinal (1993) Behav. Neurosci. 107:618 — https://en.wikipedia.org/wiki/Michela_Gallagher ; https://fpg.unc.edu/publications/severity-spatial-learning-impairment-aging-development-learning-index-performance
- Identifying Mechanisms of Normal Cognitive Aging Using a Novel Mouse Genetic Reference Panel, Front. Cell Dev. Biol. 2020 — https://www.frontiersin.org/articles/10.3389/fcell.2020.562662/full
- Ashwood et al. (2022) Nat. Neurosci., GLM-HMM — https://pmc.ncbi.nlm.nih.gov/articles/PMC8890994
- How age affects reinforcement learning — https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6326664/ ; Nassar et al. uncertainty and aging — https://pmc.ncbi.nlm.nih.gov/articles/PMC4906358
- Aged rats: lose-shift sensitivity and risk — https://experts.arizona.edu/en/publications/age-differences-in-strategy-selection-and-risk-preference-during-/ ; dopamine reward sensitivity — https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7067703/
- Marmoset preprint record — https://sciety.org/articles/activity/10.64898/2026.06.30.734629
- Journal scopes: Nature Aging — https://www.natureasia.com/ja-jp/nataging/about ; Aging Cell — https://www.peeref.com/journals/320 ; GeroScience — https://www.springer.com/journal/11357/submission-guidelines ; Neurobiology of Aging — https://shop.elsevier.com/journals/neurobiology-of-aging/0197-4580 ; eNeuro negative results — https://www.eneuro.org/content/by/section/Negative%20Results ; Communications Biology — https://www.nature.com/commsbio/aims ; eLife model — https://elifesciences.org/inside-elife/14e77604/elife-s-new-model-what-is-a-reviewed-preprint
