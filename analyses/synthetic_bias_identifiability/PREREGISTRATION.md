# Pre-registration: 80-20-trained mice switched to 90-10

*Frozen analysis plan, written 2026-09-25, before any data from the new cohort exist. Internal; not for distribution.*

## 1. Question

When the reward contingency of a two-armed bandit becomes **less** uncertain (80-20 → 90-10), do mice change their choice policy, and if so, how? The reverse step in Beron et al.'s mice (90-10 → 80-20) was previously read, via a state classifier, as "mice reallocate into spatial Bias." The synthetic study in this directory (`WRITEUP_for_PI.md`) showed that classifier reading is reproduced by an agent that changes nothing, and that the real change is in reward-history weighting. This experiment tests that account prospectively, in the opposite direction.

## 2. Primary readouts (pre-specified)

For each mouse and each condition, fit the Beron-style history logistic regression (5 lags; `lib.fit_history_lr`):

logit P(right_t) = **bias** + Σ_{k=1..5} [ **b_k** · r_{t−k} c_{t−k} + **c_k** · c_{t−k} ], c ∈ {−1,+1}, r ∈ {0,1}.

Primary parameters and tests (90-10 minus 80-20, paired across mice, two-sided, α = 0.05, paired t-test primary and Wilcoxon signed-rank reported alongside):

| Parameter | Meaning | Prediction for 80-20 → 90-10 | Reference magnitude (Beron mice, reverse step) |
|---|---|---|---|
| **bias** (intercept) | stable side preference | **no change** | Δ ≈ 0 (p = 0.40) |
| **b₁** | follow the side rewarded 1 trial ago | **decrease** | −0.41 |
| **b₂** | … 2 trials ago | **decrease** | −0.38 |
| **b₃**, **b₄** | … 3, 4 trials ago | **decrease** | −0.16, −0.10 |
| **c₁** | repeat the side chosen 1 trial ago | **decrease** | −0.32 |

Verdict rules (implemented in `lib.check_predictions`): a directional prediction is **confirmed** if p < 0.05 with the predicted sign, **disconfirmed** if p < 0.05 with the opposite sign, otherwise inconclusive. The intercept prediction is **null-consistent** if p ≥ 0.05, and flagged as an unexpected change otherwise.

What would falsify the account: a significant change in the intercept, or b₁/b₂ moving in the wrong direction (increasing when uncertainty falls).

## 3. Secondary readout (reported only with its null)

Classifier state occupancy (`classify_state_updated_noAdapting`, all three threshold sets) for 80-20 vs. 90-10 — **always presented next to the fixed-strategy null**: the same mice with their 80-20-fitted policy frozen and replayed on their own real schedules, 200 realizations. A real occupancy shift counts as evidence of a strategy change only to the extent it differs from the null (`real_minus_null`, `z_vs_null`, empirical p). Rationale and demonstration: `WRITEUP_for_PI.md`, Sections "What we tested"/"Results". Prediction under the account above: the real Bias_Total shift will be **smaller** in magnitude than the null's (as in Beron's mice: real +0.031 vs. null +0.053 for the reverse step).

## 4. Power

From the 200-seed sweeps in `synthetic_bias_identifiability.ipynb` (6 mice, ~25 sessions per condition, Beron structure):

- Intercept (side bias): minimum detectable change 0.09 logit units at 80% power (0.11 with 15 sessions/condition). False-positive rate under the null: 2%.
- Reward/choice weights: no effect was injected into these in the sweep, so their MDE is approximate — from the null's seed-to-seed spread of the cohort-mean change (SD ≈ 0.06 for b₁, 0.05 for b₂, 0.04 for c₁), a change of roughly 0.15–0.2 is detectable at 80% power with 6 mice. The predicted changes (0.3–0.4 for b₁, b₂, c₁) are 2× that. False-positive rates under the null: 4–9%.

Re-run with the actual cohort: `python3 run_sweep.py --workers 6 --n-mice N --n-sessions-80 S80 --n-sessions-90 S90 --tag _newcohort`.

## 5. Data handling (fixed in advance)

- Input: the lab's nosepoke_WL export (`--schema wcl`; columns `Mouse ID, Session ID, Trial, Decision, Reward, Switch, Target, Condition, Block ID, Block Trial, treatment, laser_stim`), or a Beron-format export (`--schema beron`).
- Conditions used: exactly `80-20` and `90-10`; any `100-0` or other sessions are ignored.
- Sessions with any laser stimulation are excluded (`laser_stim > 0`; override with `--include-laser`).
- Treatment (DCZ/saline) is pooled unless `--treatment` is given; the label is carried on every row.
- A mouse is excluded if it has fewer than 5 sessions in either condition (`--min-sessions 5`; same stability threshold used throughout `analyses/RA6_9010_vs_8020`). Exclusions are listed in the report, never silent.
- Trials whose 5-lag history crosses a session boundary contribute no LR row (fitting convention, unchanged).
- Burn-in for the null simulation is inferred from the data's first trial number (sessions trimmed of t−1 leading trials upstream get t−1 simulated-and-discarded trials).
- No parameter of the classifier, the LR, or the null is tuned to the new data.

## 6. The command

```bash
python3 analyze_cohort.py --data <path.csv> --schema wcl --from-cond 80-20 --to-cond 90-10 --tag newcohort
```

Outputs `cohort_runs/newcohort/report.md` (QC, primary table, prediction verdicts, occupancy real-vs-null), `manifest.json`, and figures (kernels per mouse, per-mouse parameter changes, occupancy real vs. null). Dress rehearsals of this exact command on the Beron mice and on the lab's own WCL DREADD cohort are in `cohort_runs/` (see `WRITEUP_for_PI.md` addendum / notebook Section 6c).

## 7. Cross-species comparison rule

Any cross-species strategy claim is made at the level of **fitted policy parameters** (per-animal Δ compared between species; exact permutation test on the species difference in mean Δ given n = 5–7 per species) or of **residuals from each species' own fixed-strategy null** — never on raw classifier occupancy. Implemented in `synthetic_bias_identifiability.ipynb`, Section 6c.

## 8. Deviations

Any departure from Sections 2–7 will be recorded here with the date and reason before results are interpreted.
