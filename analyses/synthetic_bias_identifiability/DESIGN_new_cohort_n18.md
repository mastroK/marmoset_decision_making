# What to do with the 18 mice trained on 80-20: a design to test the paper's hypothesis

*Internal design recommendation, 2026-09-25. Built from the evidence in this directory plus three new analyses run today. Not for distribution.*

## 0. The hypothesis this cohort should test (revised, two components)

The classifier-based claim ("marmosets explore, mice go biased") is dead — a frozen-policy agent reproduces it. What survives, from the fitted choice policies, and what the new mice can test *prospectively*:

- **Mice re-tune their policy when reward uncertainty changes; marmosets don't detectably.** In the Beron mice, 90-10 → 80-20 raised reward-history weights (b₁ +0.41, b₂ +0.38) and choice repetition (c₁ +0.32) in 6/6 mice; policy entropy fell 0.14 bits *below* what a fixed policy predicts; side bias (intercept) did not move. Marmosets: no consistent parameter change; if anything slightly more random.
- **The mouse response is not a monotone "tightening" — it has two components (new today).** Pushing uncertainty further, 80-20 → 70-30, does *not* raise reward-following any more (b₁ −0.23, 3/3 split, n.s.); what rises is perseveration (c₁ +0.38, 5/6, p = 0.04). Steady states across 90-10 / 80-20 / 70-30: b₁ 2.31 / 2.83 / 2.55 (peaks at intermediate uncertainty); c₁ 0.59 / 1.01 / 1.38 (rises monotonically). So the refined hypothesis is: **weight on recent rewards tracks how informative a reward is (inverted-U), while reliance on one's own last choice rises monotonically as rewards get noisier.** Side bias is unchanged throughout.
- **Re-tuning is fast for reward weights and slow for perseveration (new today).** Per-session fits aligned to switches: b₁ reaches its new level within 1–2 sessions (with an overshoot in sessions 2–3); c₁ builds over ~6–8 sessions. Fast re-tuning is itself evidence against slow practice drift, and it sets the session budget: ≥ 8–10 sessions per condition, first 2 treated as transition. (`figures/adaptation_dynamics_after_switch.svg`)

The cohort can only test the mouse half. What it adds over existing data: prospective, order-counterbalanced, reversible, null-referenced evidence at 3× the sample — and the 70-30 arm decides between the two mechanistic readings.

## 1. Recommended design

Within-mouse crossover, all 18 mice; condition **order** is the only between-group factor; every switched condition is flanked by 80-20.

| Arm | n | Sequence (sessions per phase) | Total |
|---|---|---|---|
| A: 90-10 first | 9 | 80-20 baseline (10) → **90-10** (14) → 80-20 return (10) → **70-30** (14) → 80-20 return (8) | 56 |
| B: 70-30 first | 9 | 80-20 baseline (10) → **70-30** (14) → 80-20 return (10) → **90-10** (14) → 80-20 return (8) | 56 |

- One session per mouse per day, 5 days/week, 3 squads of 6 with both arms in every squad and box → ~12 weeks of running + 1 week of rig/block-list checks ≈ **90 calendar days**. Both arms switch on the same calendar days.
- Assign arms *after* the baseline phase by stratified randomization on baseline b₁+b₂ (pair adjacent mice, flip a coin within pairs), balanced on sex, box and squad.
- The first 2 sessions after every switch are pre-registered **transition sessions**: fit and plotted separately, excluded from steady-state estimates.
- **Block-length distribution identical in every phase and arm** (the lab's marmoset-matched list, median ~27 trials), drawn from one pre-generated, seeded, logged list per session — so reward probability is the *only* manipulated axis, and the frozen-policy null can replay the exact schedule. (In the WCL cohort block length drifted 26 → 30 between rounds; verify weekly from `Current Block Length`.)
- **No 100-0** (deterministic reward makes the history model's regressors collinear and changes the task class). **No DCZ/saline alternation, no laser** during these phases; keep logging the columns so the analysis command's exclusion logic runs unchanged.
- Motivation: fixed session rule (~25 min / ~450 trials), daily weights, trials/session logged and pre-registered as a covariate (70-30 pays ~0.6 vs ~0.75 at 90-10; a >25% drop in trials or |r(Δtrials, Δb₁)| ≥ 0.5 across mice triggers the pre-registered motivation branch).
- **Lean fallback** if time is short: stop after the first return phase (34 sessions, ~7–8 weeks): arm A gives an ABA at 90-10, arm B an ABA at 70-30, each n = 9.
- **Optional Phase 6** (PI decision): 12 sessions of 80-20 with long blocks (median ~55) as a volatility-only control — the only way to know whether "uncertainty" here means reward probability specifically rather than reversal rate.

## 2. Power — what n = 18 buys

From the 100-seed sweeps at n = 18, plus the between-mouse spread of the real effect (Beron per-mouse Δ SDs: b₁ 0.32, b₂ 0.12, c₁ 0.27, intercept 0.24). MDE = smallest true change detectable with 80% power, two-sided α = 0.05, paired across mice, including both simulation noise and between-mouse heterogeneity:

| Parameter | MDE, 6 × 25 sess | **MDE, 18 × 10 sess** | MDE, 18 × 20 sess | MDE, 18 × 10, 80-20 → 70-30 | Predicted change 80-20 → 90-10 (Beron / WCL) |
|---|---|---|---|---|---|
| side bias (intercept) | 0.28 | **0.17** | 0.16 | 0.16 | ≈ 0 (−0.09 / −0.06) — equivalence target |
| b₁ | 0.40 | **0.27** | 0.23 | 0.25 | −0.41 / −0.24 |
| b₂ | 0.20 | **0.17** | 0.14 | 0.13 | −0.38 / −0.19 |
| c₁ | 0.33 | **0.21** | 0.19 | 0.20 | −0.32 / −0.11 |
| Δ(b₁+b₂) composite | — | **≈ 0.35** | ≈ 0.31 | — | −0.79 / −0.43 (between-mouse SD 0.40) |

- Doubling sessions to 20/condition barely helps (b₁ MDE 0.27 → 0.23): between-mouse heterogeneity, not fit noise, limits power (per-mouse b₁ SE is 0.11 at 12 sessions vs 0.08 at 25). Spend the calendar on counterbalancing and the 70-30 arm, not on longer phases.
- False-positive rate of the parameter readout under a frozen policy, from the same sweeps: 2–6% at 80-20 → 90-10 and 2–9% at 80-20 → 70-30, with the null's mean Δb₁ within ±0.01 of zero — the readout is null-clean in both directions. The classifier's Bias_Total false-positive rate is 100% in every design; it stays report-only.
- Sweep provenance: 100 seeds each; synthetic mice inherit the six Beron donors' fitted policies and replay their real schedules; an earlier version of the 20-session and 70-30 rows was contaminated by a session-subsampling bug (duplicated session ids interleaved two realizations and collapsed b₁) — fixed in `lib._pick_sessions` and re-run before these numbers were written.
- With WCL-sized effects (about half of Beron's), b₁ alone is borderline (0.24 vs. MDE 0.27) — hence the composite primary endpoint below.

## 3. Pre-registered predictions (freeze before the first switch)

| # | Measure (all "real minus frozen-policy null") | Contrast | Prediction | Expected size | Falsified if |
|---|---|---|---|---|---|
| P1 **primary** | Δ(b₁+b₂) | 90-10 − mean(flanking 80-20), n = 18 paired | decrease | −0.4 to −0.8 (MDE ≈ 0.35); ≥ 15/18 mice negative | mean ≥ 0, or 90% CI entirely above −0.20 |
| P2 | intercept (side bias) | 90-10 and 70-30 vs flanking | **no change** (TOST ±0.15) | |Δ| < 0.15 | TOST fails *and* p < 0.05 with consistent sign |
| P3 | b₁, c₁, b₃ (Holm-corrected family) | 90-10 vs flanking | decrease | b₁ −0.2 to −0.4; c₁ −0.1 to −0.3 | Holm p < 0.05 with the *opposite* sign |
| P4 | policy-entropy residual vs own null | 80-20 → 90-10 | positive (looser when the world is predictable) | +0.05 to +0.14 bits | residual ≤ 0 with z < −2 |
| P5 | β (refit), lose-stay, win-shift vs null | 80-20 → 90-10 | β down, lose-stay down, win-shift up | β −0.4 to −0.7 | all three opposite |
| P6 | reversibility | 80-20 return vs baseline | return (TOST ±0.20 on b₁, c₁; ±0.10 on b₂); V-shape in ≥ 13/18 | | return ≈ switched value → time, not condition |
| P7 | order | Δ at 90-10, arm A vs arm B | no difference (check, not gate; 9 v 9 has power ~0.5) | |diff| < 0.30 | p < 0.05 and > 0.30 → arm A's early 90-10 is the reference |
| P8 | **70-30, two rivals** | 70-30 vs flanking | *graded*: b₁ up further; *perseverative* (favored by Beron): b₁ ≤ 0, c₁ up | c₁ +0.2 to +0.4 | graded dead if b₁ CI excludes +0.20; perseverative dead if c₁ CI excludes +0.15 |
| P9 | classifier Bias_Total | real vs null | same sign as null, |real − null| < 0.02 | | never load-bearing |
| P10 | cross-species | per-animal Δ, 18 mice vs 5 marmosets, exact permutation | mice change, marmosets don't | b₁ difference ~0.5–0.7 | p > 0.05 on b₁, c₁, entropy and β residuals |

## 4. Analysis plan (maps onto existing tools)

0. Write `PREREGISTRATION_v2.md` from this document once the PI decides §1's open items; log the supersession of v1.
1. Small extension to `analyze_cohort.py`: `phase`/`arm` columns and `--drop-first-k 2`; regression-test against `cohort_runs/beron_check` (must reproduce exactly).
2. During collection: QC only (trials/session, weights, block lengths). Stability gate at the end of baseline: sessions 1–5 vs 6–10, |Δ(b₁+b₂)| < 0.15.
3. After the last phase, one command per contrast: `analyze_cohort.py --schema wcl --from-cond 80-20 --to-cond 90-10 --tag n18_9010` and `--to-cond 70-30 --tag n18_7030` (200 nulls each); then `run_exploration_measures.py` for both steps.
4. Inference exactly as in §3: paired t + Wilcoxon for P1; Holm for P3; TOST for P2/P6; binomial V-shape; exact permutation for P7 and P10; a mixed logistic model (mouse random effects, condition × lag, session index) as robustness.
5. Cross-species (P10): the marmoset side stays n = 5 — its minimum detectable b₁ change is ~0.8. A significant mouse effect with a non-significant species contrast means "mice adapt; marmosets show no detectable adaptation (bound stated)", not "species differ". The true fix for the marmoset side is a mirror ABA (90-10 → 80-20 → 90-10) in the marmosets, not more mice.

## 5. What the outcomes mean for the paper

- **Positive** (P1, P4 confirmed; P2 and P6 equivalent; no order interaction): mice adapt to reward uncertainty by re-weighting recent evidence — prospectively, reversibly, order-independently, beyond what a frozen policy produces. Combined with the flat marmoset parameters, the paper states the species difference at the level of policy and retires "marmosets explore, mice go biased." P8 supplies the mechanistic sentence (graded gain vs. perseverative reweighting).
- **Negative** (P1 null at MDE ≈ 0.3): the prior cohort effects were order or cohort artifacts. The paper keeps what stands independently: the baseline trait difference (marmosets more stochastic: entropy 0.50 vs 0.30 bits, β 1.2 vs 2.1) and the classifier-artifact result.
- **No reversal** (P6 fails): the change is time, not condition — the RA6 lesson again.
- **Intercept moves** (P2 fails): the side-bias account is partly revived and must be reported.

## 6. Risks and mitigations

1. b₁ under-powered at WCL-sized effects → composite primary; b₁/c₁ confirmatory only.
2. Carry-over from 70-30 into arm B's 90-10 → 10-session return phase as washout; order test; arm A's early 90-10 as fallback reference.
3. 70-30 motivation → arm B meets it by week 4 (feasibility known early); extend rather than shorten; trials/session covariate; 70-30 never touches the primary endpoint.
4. Block-length drift (happened in WCL) → one seeded list, weekly verification.
5. Attrition over 13 weeks → n = 15 raises MDEs ~10%; floor n = 14; exclusions pre-registered (< 8 analysed sessions in a phase; < 250 trials/session).
6. Analyst freedom → one pre-registered command, fits run once after the last phase, deviations logged before interpretation.
7. Pilot SDs come from 6–7 mice (±27% uncertain) → power quoted at the larger of the Beron/WCL spreads.

## 7. Decisions for the PI

(a) Include Phase 6 (volatility control, +3 weeks)? (b) Full 56-session crossover or the 34-session lean fallback? (c) Schedule the marmoset mirror ABA? (d) Whether these 18 mice are also earmarked for a circuit manipulation later — if so, this behavioral protocol should run *before* any surgery/expression, and the 80-20 return phases become the pre-manipulation baseline.

## Files

`figures/adaptation_dynamics_after_switch.svg` (re-tuning time course, Beron mice); `adaptation_dynamics_beron_per_session.csv`; `cohort_runs/beron_8020_7030/` (the 70-30 test); `sweep_summary_n18_s10.csv`, `sweep_summary_n18_s20.csv`, `sweep_summary_mouse_8020_7030_n18_s10.csv` (power); the design-panel proposals and synthesis are in this session's workflow journal (not committed).
