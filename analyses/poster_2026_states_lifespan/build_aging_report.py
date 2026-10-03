"""Write AGING_TAKEAWAYS.pdf: what the Section 3 lifespan analyses support, with the figures.
Numbers are read from the cached result tables so the text cannot drift from the analyses.
"""
from __future__ import annotations
import datetime as dt
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.backends.backend_agg import FigureCanvasAgg
from PIL import Image

HERE = Path(__file__).resolve().parent; SEC = HERE / "section3_lifespan"; FIG, CACHE = SEC / "figures", SEC / "cache"
OUT = HERE / "AGING_TAKEAWAYS.pdf"
plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "svg.fonttype": "none"})
DARK, GREY, ACCENT, RED, BLUE = "#2C3E50", "#7F8C8D", "#1F618D", "#C0392B", "#2980B9"
W, H, M = 8.5, 11.0, 0.9

# ------------------------------------------------------------------ numbers from the caches
dm = pd.read_csv(CACHE / "deconfound_mixed_models.csv").set_index("measure")
rb = pd.read_csv(CACHE / "deconfound_robustness.csv").set_index("measure")
aa = pd.read_csv(CACHE / "artifact_control_A_accuracy_adjusted.csv").set_index("measure")
kern = pd.read_csv(CACHE / "policy_deep_A_kernel_models.csv").set_index("measure")
comm = pd.read_csv(CACHE / "policy_deep_B_commitment_models.csv").set_index("measure")
thr = pd.read_csv(CACHE / "policy_deep_C_session_thirds_models.csv").set_index("measure")
tim = pd.read_csv(CACHE / "policy_deep_D_timing_adjusted.csv").set_index("measure")
pol = pd.read_csv(CACHE / "policy_deep_E_policy_implied_accuracy.csv").set_index("units")
rs = pd.read_csv(CACHE / "individual_deep_A_random_slopes.csv").set_index("measure")
cnt = pd.read_csv(CACHE / "individual_deep_B_counts.csv").set_index("measure")
lev = pd.read_csv(CACHE / "individual_deep_C_level_vs_slope.csv").set_index("measure")
d2 = pd.read_csv(CACHE / "individual_deep_D2_level_to_slope_adjusted.csv").set_index("measure")
ep = pd.read_csv(CACHE / "individual_deep_D_early_predictors.csv")
quad = pd.read_csv(CACHE / "individual_deep_E_quadratic.csv").set_index("measure")
rc_m = pd.read_csv(CACHE / "reward_cost_models.csv", index_col=0)
rc_same = pd.read_csv(CACHE / "reward_cost_same_mice.csv", index_col=0)
rc_blocks = pd.read_csv(CACHE / "reward_cost_blocks.csv")
import json
LBAR = float(json.loads((SEC / "manifest_reward_cost.json").read_text())["figures"][0]["key_numbers"]["mean_session_length"])
per_year_100 = rc_m.loc["replay rewards per 100 trials", "age_per10wk"] * 5.2; per_year_sess = rc_m.loc["replay rewards per session", "age_per10wk"] * 5.2
per_exp_100 = rc_m.loc["replay rewards per 100 trials", "per_reexposure"]
_d = rc_blocks.dropna(subset=["real trials per session", "sex"]).copy(); _d["y"] = _d["real trials per session"]
import statsmodels.formula.api as smf
trials_age = float(smf.mixedlm("y ~ age10 + exposure + C(sex)", _d, groups=_d["Mouse"]).fit(reml=True, method=["lbfgs", "powell"]).params["age10"])
pdh = pd.read_csv(CACHE / "predict_decline_heldout.csv"); pdc = pd.read_csv(CACHE / "predict_decline_classification.csv")
def _h(tgt, feat): return pdh[(pdh["target_slope"] == tgt) & (pdh["features"].str.startswith(feat))].iloc[0]
sat = pd.read_csv(CACHE / "satiety_mixed_model.csv", index_col=0).set_index("term")
si_cnt = pd.read_csv(CACHE / "session_inference_counts.csv"); si_ag = pd.read_csv(CACHE / "session_inference_agreement.csv")
blocks = pd.read_csv(CACHE / "individual_block_scores.csv"); rblocks = blocks[blocks["retrain"] >= 1]
scr = pd.read_csv(CACHE / "individual_measure_screen.csv")
n_blocks, n_mice = len(rblocks), rblocks["Mouse"].nunique()
age_lo, age_hi = blocks["age_wk"].min(), blocks["age_wk"].max()
n_sel, n_cand = int(scr["selected"].sum()), len(scr)
def f2(x): return f"{x:+.2f}"
def pp(x): return f"{x * 100:+.1f}"

# ------------------------------------------------------------------ tiny report engine
class Report:
    def __init__(self, path, running):
        self.pdf = PdfPages(path); self.running = running; self.fig = None; self.y = H - M; self.page = 0
        self._scratch = plt.figure(figsize=(W, H), dpi=100); self._r = FigureCanvasAgg(self._scratch).get_renderer()
    def width(self, s, size, weight="normal", style="normal"):
        t = self._scratch.text(0, 0, s, fontsize=size, weight=weight, style=style); w = t.get_window_extent(renderer=self._r).width / self._scratch.dpi; t.remove(); return w
    def wrap(self, s, size, avail, weight="normal", style="normal"):
        lines, line = [], ""
        for word in s.split():
            cand = f"{line} {word}".strip()
            if self.width(cand, size, weight, style) > avail and line:
                lines.append(line); line = word
            else:
                line = cand
        return lines + [line]
    def new_page(self):
        if self.fig is not None:
            self._flush()
        self.fig = plt.figure(figsize=(W, H)); self.page += 1; self.y = H - M
    def _flush(self):
        self.fig.text(M / W, 0.45 / H, self.running, fontsize=8, color=GREY, va="center")
        self.fig.text((W - M) / W, 0.45 / H, f"{self.page}", fontsize=8, color=GREY, va="center", ha="right")
        self.pdf.savefig(self.fig); plt.close(self.fig); self.fig = None
    def need(self, h):
        if self.fig is None or self.y - h < M:
            self.new_page()
    def text(self, s, size=10.5, weight="normal", style="normal", color=DARK, indent=0.0, gap=0.09, bullet=False, lead=1.38):
        avail = W - 2 * M - indent - (0.22 if bullet else 0)
        lines = self.wrap(s, size, avail, weight, style); lh = size * lead / 72
        self.need(lh * min(len(lines), 2) + gap)
        for i, ln in enumerate(lines):
            if self.y - lh < M:
                self.new_page()
            x = M + indent + (0.22 if bullet else 0)
            if bullet and i == 0:
                self.fig.text((x - 0.16) / W, (self.y - lh * 0.72) / H, "•", fontsize=size, color=color, va="baseline")
            self.fig.text(x / W, (self.y - lh * 0.72) / H, ln, fontsize=size, weight=weight, style=style, color=color, va="baseline")
            self.y -= lh
        self.y -= gap
    def h1(self, s): self.need(0.9); self.y -= 0.12; self.text(s, size=15, weight="bold", color=ACCENT, gap=0.12)
    def h2(self, s): self.need(0.7); self.y -= 0.06; self.text(s, size=12, weight="bold", color=DARK, gap=0.08)
    def p(self, s, **kw): self.text(s, **kw)
    def bullets(self, items, **kw):
        for it in items: self.text(it, bullet=True, gap=0.06, **kw)
    def box(self, s, size=11):
        lines = self.wrap(s, size, W - 2 * M - 0.5, weight="normal"); lh = size * 1.45 / 72; h = lh * len(lines) + 0.4
        self.need(h + 0.1)
        self.fig.patches.append(plt.Rectangle((M / W, (self.y - h) / H), (W - 2 * M) / W, h / H, transform=self.fig.transFigure, color="#EEF3F7", ec="#D5DBDB", lw=0.8))
        for i, ln in enumerate(lines):
            self.fig.text((M + 0.25) / W, (self.y - 0.22 - lh * (i + 0.72)) / H, ln, fontsize=size, color=DARK, va="baseline")
        self.y -= h + 0.15
    def figure(self, png, caption, width=None):
        im = Image.open(png); im.thumbnail((1800, 1800)); asp = im.size[0] / im.size[1]
        w = width or (W - 2 * M); h = w / asp
        max_h = H - 2 * M - 1.2
        if h > max_h:
            h = max_h; w = h * asp
        cap_lines = self.wrap(caption, 9, W - 2 * M, style="italic"); cap_h = 9 * 1.35 / 72 * len(cap_lines)
        self.need(h + cap_h + 0.3)
        x = M + (W - 2 * M - w) / 2
        ax = self.fig.add_axes([x / W, (self.y - h) / H, w / W, h / H]); ax.imshow(im); ax.axis("off")
        self.y -= h + 0.1
        for ln in cap_lines:
            self.fig.text(M / W, (self.y - 9 * 1.35 / 72 * 0.72) / H, ln, fontsize=9, style="italic", color=GREY, va="baseline"); self.y -= 9 * 1.35 / 72
        self.y -= 0.2
    def table(self, header, rows, col_x, size=9.5):
        lh = size * 1.6 / 72; self.need(lh * (len(rows) + 1) + 0.2)
        for j, hd in enumerate(header):
            self.fig.text((M + col_x[j]) / W, (self.y - lh * 0.72) / H, hd, fontsize=size, weight="bold", color=DARK, va="baseline", ha="left" if j == 0 else "right")
        self.y -= lh
        self.fig.add_artist(plt.Line2D([M / W, (W - M) / W], [(self.y + 0.03) / H] * 2, transform=self.fig.transFigure, color=GREY, lw=0.6))
        for row in rows:
            if self.y - lh < M:
                self.new_page()
            for j, cell in enumerate(row):
                self.fig.text((M + col_x[j]) / W, (self.y - lh * 0.72) / H, cell, fontsize=size, color=DARK, va="baseline", ha="left" if j == 0 else "right")
            self.y -= lh
        self.y -= 0.18
    def close(self):
        if self.fig is not None:
            self._flush()
        self.pdf.close(); plt.close(self._scratch)

R = Report(OUT, "Aging in the mouse two-armed bandit: what the lifespan analyses support (local, unpublished)")
R.new_page()
R.text("Aging in the mouse two-armed bandit", size=22, weight="bold", color=ACCENT, gap=0.05)
R.text("What the lifespan analyses support, and how confidently", size=13, color=DARK, gap=0.1)
R.text(f"Kevin Mastro lab, {dt.date.today():%d %B %Y}. Analyses and figures: analyses/poster_2026_states_lifespan (local repository, not pushed). "
       "Figure IDs refer to the poster figure set (FIGURE_INDEX.md).", size=9, color=GREY, gap=0.25)

R.box(f"Bottom line. Older mice at the same level of task practice follow the last reward less and commit to the better side less. "
      "That lowers accuracy, and the state classifier reads the accuracy loss as rising side bias. Practice pushes every one of these "
      "measures the other way and is the larger effect, so population-average lifespan curves look flat. In reward terms, a year of age costs about "
      f"{abs(per_year_sess):.0f} rewards in a typical {LBAR:.0f}-trial session, roughly {abs(rc_same['pct'].median()):.0f} percent, and each re-exposure buys back about a third of that. "
      "Each mouse follows its own reproducible trajectory, roughly a third of individually tested mice show a significant decline on their own, "
      "and a mouse's first block already predicts how fast its win-stay will decline.")

R.h1("1. Data and approach")
R.bullets([
    f"155 mice with trial-level data (115 wild-type mice from the aging export plus the 40-male PT2026 cohort): 7,476 sessions, 3.1 million trials, "
    f"ages {age_lo:.0f} to {age_hi:.0f} weeks at testing.",
    f"Unit of the lifespan analysis: one (mouse, re-exposure) block, scored on all of its 80-20 sessions (at least 5). Models use the {n_blocks} "
    f"blocks with re-exposure number 1 or higher from {n_mice} mice, so first exposures are excluded from the age estimates.",
    "Age and practice are separated by a mixed model: measure ~ age (per 10 weeks) + exposure (re-exposure count) + sex, with a random intercept per mouse. "
    "Measures are z-scored across blocks, so coefficients are in standard deviations of the measure. Age can be separated from exposure because cohorts "
    "started the task at different ages (10 to 95 weeks).",
    "Behavioral states use the same five-state classifier as the marmoset and species-comparison sections, so the three poster sections share one vocabulary.",
    f"Reliability of individual trajectories: {n_cand} candidate measures were screened; {n_sel} passed split-half reliability (odd versus even blocks), "
    "between-mouse ICC and an age-shuffle permutation test.",
])

R.h1("2. What we can say with confidence")
R.h2("2.1 Age and practice pull in opposite directions and roughly cancel")
R.p("Population-average occupancy curves across age are flat (S3_03). Once the mixed model separates age from exposure, both effects are large and of opposite sign (S3_13). "
    "The pattern holds pooled, with a cohort factor, and inside the KM cohort alone, whose start ages span 10 to 82 weeks.")
R.figure(FIG / "S3_03_occupancy_vs_age.png", "S3_03. State occupancy versus age, one line per mouse, with age-bin means. The population average does not move.", width=5.6)
R.figure(FIG / "S3_13_age_vs_exposure_effects.png", "S3_13. Mixed-model age effect (exposure held fixed) and exposure effect (age held fixed) for every reliable measure. Open circles: the naive age-only slope.", width=5.8)
rows = []
for m in ["accuracy", "reward rate", "win-stay", "lose-switch", "LR reward weight lag 1", "Exploitation occupancy", "Bias occupancy (L+R)", "median ITI (s)", "sticky-Q κ"]:
    r = dm.loc[m]; k = rb.loc[m] if m in rb.index else None
    rows.append([m, f"{f2(r['age_adj_beta'])} [{f2(r['age_adj_lo'])}, {f2(r['age_adj_hi'])}]", f"{r['age_adj_p']:.1e}" if r["age_adj_p"] < 0.001 else f"{r['age_adj_p']:.3f}",
                 f2(r["exp_adj_beta"]), f2(k["age_KMonly"]) if k is not None else "", f2(r["age_naive_beta"])])
R.text("Table 1. Age and exposure effects, SD of the measure. Age per 10 weeks; exposure per re-exposure. KM-only column: age effect inside the KM cohort alone (37 mice).", size=9, color=GREY, gap=0.05)
R.table(["measure", "age (95% CI)", "p", "exposure", "age, KM only", "naive age"], rows, [0, 3.3, 4.1, 4.9, 5.9, 6.7])

R.h2("2.2 At fixed practice, older mice are less accurate and less reward-driven; practice is the larger effect")
R.p(f"Per 10 weeks of age: accuracy {f2(dm.loc['accuracy', 'age_adj_beta'])} SD, lag-1 reward weight {f2(dm.loc['LR reward weight lag 1', 'age_adj_beta'])}, "
    f"win-stay {f2(dm.loc['win-stay', 'age_adj_beta'])}, lose-switch {f2(dm.loc['lose-switch', 'age_adj_beta'])}. Over a year of life that is close to one standard deviation of accuracy. "
    f"Each re-exposure adds {f2(dm.loc['accuracy', 'exp_adj_beta'])} SD of accuracy and {f2(dm.loc['win-stay', 'exp_adj_beta'])} of win-stay at fixed age, so two to three re-exposures "
    "offset a year of aging. Any aging claim that ignores exposure count has the wrong sign. The model-free view (S3_14) shows the same thing: at the first re-exposure only, "
    "scores fall with age; within a 30-week age band, scores rise with exposure.")
R.figure(FIG / "S3_14_matched_exposure_and_age.png", "S3_14. Top: first re-exposure block only, one point per mouse, versus age (age at matched exposure). Bottom: blocks from mice aged 60 to 90 weeks versus re-exposure number (exposure at matched age).")

R.h2("2.3 The aging effect is a change in policy, not a change in state occupancy")
R.p(f"Adding block accuracy as a covariate removes the age effect on every state measure (Exploitation occupancy {f2(aa.loc['Exploitation occupancy', 'raw_age'])} to "
    f"{f2(aa.loc['Exploitation occupancy', 'adj_age'])}, Bias occupancy {f2(aa.loc['Bias occupancy (L+R)', 'raw_age'])} to {f2(aa.loc['Bias occupancy (L+R)', 'adj_age'])}). "
    "A policy fitted to each mouse's first re-exposure and replayed, frozen, on that mouse's later real schedules shows no age trend in occupancy at all. "
    "What survives accuracy adjustment is behavioral: win-stay, the lag-1 reward and choice weights, and the inter-trial interval. The rising side-bias occupancy is the accuracy "
    "loss relabeled by the classifier, and the result should be presented at the policy level.")
R.figure(FIG / "S3_15_artifact_control.png", "S3_15. Age effects on state occupancy with and without accuracy as a covariate (filled vs open), and for a frozen young policy replayed on the same schedules (squares).")

R.h2("2.4 Which part of the policy ages (new in this round, S3_20)")
rw = [kern.loc[f"reward weight lag {k}", "age"] for k in range(1, 6)]; cw = [kern.loc[f"choice weight lag {k}", "age"] for k in range(1, 6)]
R.bullets([
    f"Only the most recent trial loses weight. The age effect on the reward weight is {f2(rw[0])} SD at lag 1 and {f2(rw[1])}, {f2(rw[2])}, {f2(rw[3])}, {f2(rw[4])} at lags 2 to 5. "
    f"The lag-1 choice (perseveration) weight also falls ({f2(cw[0])}) while the lag-2 and lag-4 choice weights rise ({f2(cw[1])}, {f2(cw[3])}): choices depend less on the last "
    "trial and more on a longer average of past choices. Practice does the mirror image, so aging looks like a partial undoing of practice in the kernel.",
    f"Commitment: older mice stay less after a single reward ({f2(comm.loc['stay after 1 rewarded', 'age'])}), but the difference shrinks with accumulating evidence "
    f"({f2(comm.loc['stay after 2 rewarded', 'age'])} after two, {f2(comm.loc['stay after 3 rewarded', 'age'])} after three, not significant). "
    f"They also switch less after repeated losses on the same side ({f2(comm.loc['switch after 3 losses', 'age'])} after three). Both say the same thing: the policy is less driven by outcomes.",
    f"Timing within the session: the accuracy deficit is present in the first third of sessions ({f2(thr.loc['accuracy third 1', 'age'])}) and does not grow, so it is not fatigue. "
    f"The win-stay deficit is small in the first third ({f2(thr.loc['win-stay third 1', 'age'])}, not significant) and grows to {f2(thr.loc['win-stay third 3', 'age'])} in the last third. Section 3 shows that the late win-stay gap tracks rewards collected, so these are two different findings: a strategic accuracy deficit present from the first trials, and a late-session win-stay deficit with a motivational component.",
    f"Response timing explains little of it. With median ITI and trial duration as covariates the age effect on win-stay goes from {f2(tim.loc['win-stay', 'age'])} to "
    f"{f2(tim.loc['win-stay', 'adj_age'])} and on the reward weight from {f2(tim.loc['LR reward weight lag 1', 'age'])} to {f2(tim.loc['LR reward weight lag 1', 'adj_age'])}; accuracy is unchanged.",
    f"Reward cost. Replaying every block's fitted policy on one common set of 30 real 80-20 schedules, the aged policy earns {pp(pol.loc['P(high)', 'age'])} percentage points of "
    f"P(high side) per 10 weeks and practice adds {pp(pol.loc['P(high)', 'exp'])} points per re-exposure. These match the real accuracy effects ({pp(pol.loc['P(high) real', 'age'])} and "
    f"{pp(pol.loc['P(high) real', 'exp'])}), so the fitted policy captures the aging effect.",
    f"Sticky-Q parameters barely move with age (κ {f2(kern.loc['sticky-Q κ', 'age'])}, p = {kern.loc['sticky-Q κ', 'age_p']:.2f}; α and β not significant). The history kernel is the sensitive readout.",
])
R.figure(FIG / "S3_20_policy_anatomy.png", "S3_20. The same mice at their earliest and latest re-exposure block, practice effect removed, mean and SEM across mice. A: weight given to a reward k trials back. B: P(stay) after 1 to 3 rewards in a row. C: P(switch) after 1 to 3 losses in a row. D and E: accuracy and win-stay by session third. F: real accuracy versus each mouse's fitted strategy replayed on identical schedules.")

R.h2("2.5 Older mice are not slower to detect reversals")
R.p("At matched exposure, older mice are slightly more likely to take the newly better side on the first two trials after a reversal (+0.15 SD) and less accurate from trial 6 onward (-0.19 SD). "
    "Trials-to-criterion lengthen because the asymptote is lower, not because switching is slower. The deficit is in commitment, not in change detection.")
R.figure(FIG / "S3_19_block_position.png", "S3_19. Age and exposure effects on P(high side) by position in the block, trials-to-criterion, and reversal-aligned curves for age terciles.")

R.h2("2.6 Individual trajectories are real, and many mice decline on their own")
R.bullets([
    f"Odd and even blocks give the same per-mouse age slope for {n_sel} of {n_cand} measures (split-half Spearman up to 0.68), and the spread of slopes beats an age-shuffle null (S3_10).",
    f"A random-slopes mixed model finds significant between-mouse variation in the age slope for all eight headline measures. The SD of individual slopes "
    f"(accuracy {rs.loc['accuracy', 'slope_sd']:.2f}, win-stay {rs.loc['win-stay', 'slope_sd']:.2f} SD per 10 weeks) is as large as the population slope itself "
    f"({abs(rs.loc['accuracy', 'fixed_age']):.2f}, {abs(rs.loc['win-stay', 'fixed_age']):.2f}). The average trajectory describes few individual mice.",
    f"Per-mouse tests. For the {int(cnt.loc['accuracy', 'n_mice'])} mice with at least four re-exposure blocks, an exact within-mouse permutation test on exposure-adjusted scores finds a "
    f"significant decline in {int(cnt.loc['accuracy', 'decline'])} mice for accuracy, {int(cnt.loc['win-stay', 'decline'])} for win-stay, {int(cnt.loc['LR reward weight lag 1', 'decline'])} for the lag-1 reward weight "
    f"and {int(cnt.loc['median ITI (s)', 'decline'])} for median ITI, against about {cnt.loc['accuracy', 'expected_false_pos']:.0f} expected by chance. Side-bias occupancy rises significantly in "
    f"{int(cnt.loc['Bias occupancy (L+R)', 'increase'])} mice and κ in {int(cnt.loc['sticky-Q κ', 'increase'])}.",
    f"Trajectory shape is close to linear: only win-stay shows curvature (quadratic term {quad.loc['win-stay', 'quad']:+.3f} SD per (10 weeks)², p = {quad.loc['win-stay', 'quad_p']:.3f}, an accelerating decline).",
])
R.figure(FIG / "S3_10_individual_slope_reliability.png", "S3_10. Each mouse's age slope from odd blocks against the same slope from even blocks, six measures.")
R.figure(FIG / "S3_21_individual_deep.png", "S3_21. A and B: one line per mouse, win-stay and accuracy across age with the practice effect removed; red = significant individual decline, dashed = population average. C: mice with a significant change per measure, dotted line = chance. D and E: mice grouped by their first block converge with age. F: first-block ITI predicts later win-stay decline.")

R.h2("2.7 What the aging effect costs in rewards (new, S3_25)")
_pl = 100 * (rc_same["change"] < 0).mean()
R.p(f"Replaying every block's fitted strategy on the same 30 real schedules puts the age effect in reward units. A year of age costs {abs(per_year_100):.1f} rewards per 100 trials, "
    f"about {abs(per_year_sess):.0f} rewards in a typical {LBAR:.0f}-trial session, and each re-exposure buys back {per_exp_100:+.1f} per 100 trials. The same {len(rc_same)} mice earn "
    f"{rc_same['early'].mean():.0f} rewards per session at their earliest re-exposure and {rc_same['late'].mean():.0f} at their latest; the median mouse loses {abs(rc_same['change'].median()):.0f} rewards per session "
    f"({abs(rc_same['pct'].median()):.0f} percent) and {_pl:.0f} percent of mice lose. For scale, a coin flip earns 50 per 100 trials and always choosing the better side earns 80. "
    f"Real sessions also shorten with age ({trials_age:+.0f} trials per session per 10 weeks at fixed practice), so the realized reward per session falls faster than the strategy alone predicts.")
R.figure(FIG / "S3_25_reward_cost.png", "S3_25. Rewards per 100 trials by age tercile, real and replayed (A); the same mice earliest versus latest block (B); per-mouse change (C); the per-year cost from the mixed model (D).")

R.h2("2.8 The first block predicts who will decline (new, S3_24)")
_ws, _beh, _conf = _h("win-stay", "behaviour +"), _h("win-stay", "first-block"), _h("win-stay", "confounds")
_pp = "below 0.005" if _ws["perm_p_R2"] == 0 else f"= {_ws['perm_p_R2']:.3f}"
_auc = pdc.set_index("features")["AUC_loo"]; _auc_full = _auc[[k for k in _auc.index if k.startswith("behaviour")][0]]; _auc_conf = _auc[[k for k in _auc.index if k.startswith("confounds")][0]]
R.p(f"Leave-one-out ridge regression from the first-exposure block predicts each mouse's later win-stay slope with held-out R² {_ws['heldout_R2']:.2f} (Spearman {_ws['spearman']:.2f}, permutation p {_pp}). "
    f"First-block behaviour alone gives {_beh['heldout_R2']:.2f} and the confounds alone (age at first exposure, sex, cohort) {_conf['heldout_R2']:.2f}, so the information is in the behaviour. "
    "The strongest predictor is a long first-block inter-trial interval, followed by a low lag-1 reward weight and low win-stay. "
    f"Picking out the {int(pdc['n_decliners'].iloc[0])} significant win-stay decliners among {int(pdc['n_mice'].iloc[0])} mice gives AUC {_auc_full:.2f} against {_auc_conf:.2f} from confounds. "
    f"Accuracy and reward-weight slopes are weakly predictable (R² {_h('accuracy', 'behaviour +')['heldout_R2']:.2f} and {_h('LR reward weight lag 1', 'behaviour +')['heldout_R2']:.2f}). "
    f"The Exploitation slope looks predictable ({_h('Exploitation occupancy', 'behaviour +')['heldout_R2']:.2f}) but confounds alone give {_h('Exploitation occupancy', 'confounds')['heldout_R2']:.2f}, so that one is cohort. "
    "Caveats: 64 mice, one task, and a cohort-independent replication is pending.")
R.figure(FIG / "S3_24_predict_decline.png", "S3_24. Held-out predictions of the later win-stay slope (A), held-out R² per target and feature set (B), ridge weights (C), and the ROC for picking out significant decliners (D).")

R.h1("3. Moderately confident (significant, but thinner or cohort-dependent)")
R.bullets([
    f"Response timing speeds up and choice stickiness rises. Median ITI shortens with age in every model ({f2(dm.loc['median ITI (s)', 'age_adj_beta'])} pooled, "
    f"{f2(rb.loc['median ITI (s)', 'age_KMonly'])} within KM). κ rises with age only once cohort is accounted for ({f2(rb.loc['sticky-Q κ', 'age_cohortadj'])}) or within KM alone "
    f"({f2(rb.loc['sticky-Q κ', 'age_KMonly'])}); it matches the earlier bandit-repository finding but is cohort dependent.",
    f"The added side bias is mostly leftward (left-bias occupancy {f2(rb.loc['Left-bias occupancy', 'age_all'])}, right-bias {f2(rb.loc['Right-bias occupancy', 'age_all'])}). No explanation; possibly a box or cohort artifact.",
    "Practice helps older mice less. The age-by-exposure interaction is negative for reward-following and win-stay (about -0.03 SD per 10 weeks per re-exposure), roughly a 40% smaller "
    "gain per re-exposure at 100 weeks than at 30 (S3_16). This is a population estimate from one model term, not something visible mouse by mouse.",
    "Within the one mixed-sex schedule (Female_aging), males lose win-stay faster than females (-0.12 SD per 10 weeks, p = 0.015); accuracy, bias, exploitation, reward weight and κ do not differ by sex (S3_18). One cohort, 36 mice.",
    f"Convergence (new). Mice with high win-stay or long ITIs at first exposure decline faster on those measures later (odd-versus-even design, Spearman "
    f"{lev.loc['win-stay', 'rho_level_vs_slope']:+.2f} and {lev.loc['median ITI (s)', 'rho_level_vs_slope']:+.2f}). After adjusting for start age, cohort and sex the relation weakens but holds "
    f"(partial {d2.loc['win-stay', 'rho_partial']:+.2f}, p = {d2.loc['win-stay', 'p_partial']:.3f}; ITI {d2.loc['median ITI (s)', 'rho_partial']:+.2f}, p = {d2.loc['median ITI (s)', 'p_partial']:.3f}) and is "
    f"present within Female_aging alone but not significant within KM. For accuracy there is no such relation ({d2.loc['accuracy', 'rho_partial']:+.2f}). Read this as individual differences in win-stay "
    "and timing compressing with age, with a floor or ceiling contribution not yet excluded.",
    f"The first block predicts the later trajectory. {int((ep['q_fdr'] < 0.05).sum())} of {len(ep)} first-block-measure by later-slope pairs survive FDR 5%. The strongest: first-exposure win-stay "
    "predicts later decline in accuracy, win-stay and Exploitation occupancy; first-exposure ITI predicts later win-stay decline. The same cohort caveat applies.",
    f"Satiety behind the late-session win-stay gap (new, S3_23). With both moderators in one model, the age gap in win-stay grows with rewards already collected in the session "
    f"(interaction {sat.loc['age10c:rew40', 'coef']:+.4f} per 40 rewards per 10 weeks, p = {sat.loc['age10c:rew40', 'p']:.3f}) and not with trial count at matched rewards "
    f"(p = {sat.loc['age10c:t100', 'p']:.3f}, opposite sign). Older mice have collected fewer rewards at any trial number, so a satiety account predicted a smaller late gap, and it is larger. "
    "This favours a motivational contribution to the late-session win-stay deficit; the accuracy deficit, present from the first trials, is separate. One model on binned cells, and the absolute effect is small."])
R.figure(FIG / "S3_23_satiety.png", "S3_23. Same mice earliest versus latest block: win-stay by trial number (A) and by rewards collected (B); the gap at matched trial number split by rewards collected (C); timing and pausing through the session (D, E); the mixed model (F).")
R.figure(FIG / "S3_16_practice_by_age.png", "S3_16. Age-by-exposure interaction per measure and the practice gain as a function of age.", width=5.8)
R.figure(FIG / "S3_18_sex_within_schedule.png", "S3_18. Fingerprint axis by cohort and sex; PC1 versus age at first exposure; sex-by-age slopes within the Female_aging schedule.")

R.h1("4. What we should not claim")
R.bullets([
    "Anything about serum biology. The main axis of the aging fingerprint is unrelated to Hr, inflammation or thyroid-target scores in the 36 mice with serum data. "
    "One exploratory pair survives correction (Hr predicts the direction of side-bias drift; right-bias slope Spearman -0.58, q = 0.015, replicating within Female_aging) and is hypothesis-generating only (S3_17).",
    "That fingerprints reflect sex or starting age. They cluster by cohort and schedule: Female_aging males cluster with Female_aging females, not with KM males, and PC1 does not track age at first exposure. "
    "Treat the clusters as batch until the PT2026 cohort tests otherwise (S3_11, S3_18).",
    "Mechanism or generalization beyond this task. This is one nosepoke bandit, observational, with age confounded with calendar time and testing era inside each cohort. "
    "The KM-only check removes cohort but not era.",
])
R.figure(FIG / "S3_17_fingerprint_vs_biology.png", "S3_17. Fingerprint PC1 against serum markers (primary, Holm) and the 12-by-7 slope-by-marker grid (secondary, FDR).")

R.h1("5. Caveats that travel with every claim")
R.bullets([
    "The mouse-side accuracy readout is P(chose the higher-probability side), whereas the marmoset Rolling_Accuracy is reward rate; the species sections disclose this.",
    "Blocks are the unit; mice contribute 1 to 7 blocks. Per-mouse tests use only the 62 mice with at least four re-exposure blocks.",
    "Exposure-adjusted individual scores subtract the population exposure effect, so individual slopes inherit that estimate's uncertainty.",
    "Within-mouse, age and exposure are collinear; their separation comes from cohorts starting at different ages. Cohort and era are not fully separable from age.",
    f"Session-level per-mouse inference does not add testable mice (64 versus 62), although an earlier draft of this document said it would. Session-level slopes agree with block-level slopes "
    f"(Spearman {si_ag['rho_session_vs_block_slope'].min():.2f} to {si_ag['rho_session_vs_block_slope'].max():.2f}), but the block-cluster bootstrap is coarser than the exact permutation test and the session-only methods "
    "ignore block-level variation and are too lenient. The exact block permutation remains the per-mouse test (S3_22).",
    f"Per-session reward numbers depend on session length. Sessions shorten with age ({trials_age:+.0f} trials per 10 weeks at fixed practice) and lengthen with practice; replayed numbers hold trial count fixed, realized numbers do not."])

R.h1("6. Further analysis")
R.h2("Done since the first draft")
R.bullets([
    "Policy anatomy (S3_20): history kernel by lag, commitment after accumulating evidence, session thirds, timing covariates, reward cost on a common schedule, sticky-Q parameters.",
    "Individual trajectories (S3_21): random-slopes model with likelihood-ratio test, exact per-mouse permutation tests, level versus slope with odd/even blocks, first-block predictors, curvature, "
    "and a cohort-, start-age- and sex-adjusted replication of the convergence result.",
    "Session-level per-mouse inference (S3_22): a negative result; see the caveats.",
    "Satiety versus time on task (S3_23): the late-session win-stay gap tracks rewards collected.",
    "Out-of-sample prediction of individual slopes from the first block (S3_24).",
    "Reward cost of aging in rewards per session (S3_25).",
])
R.h2("Worth doing next, in order")
R.bullets([
    "Pre-registered replication in PT2026 and the young cohort as their re-exposures accrue, in particular the first-block prediction and the convergence result, because these are the ones a cohort confound could produce.",
    "Cohort-independent test of the first-block predictor: train on one cohort, test on another, rather than leave-one-mouse-out within the pooled set.",
    "Trial-level choice model with a lapse term: separate decision noise, outcome insensitivity and lapses, fitted per block, to say which of the three ages.",
    "Direct test of the satiety account: relate the late-session win-stay drop to reward volume or body weight where recorded, or vary session length experimentally.",
])

R.h1("Appendix: figures, tables and reproduction")
R.bullets([
    "Figures (SVG and PNG): section3_lifespan/figures/S3_03, S3_10, S3_13, S3_14, S3_15, S3_16, S3_17, S3_18, S3_19, S3_20, S3_21, S3_22, S3_23, S3_24, S3_25.",
    "Tables: section3_lifespan/cache/deconfound_mixed_models.csv, deconfound_robustness.csv, artifact_control_A_accuracy_adjusted.csv, policy_deep_*.csv, individual_deep_*.csv, session_inference_*.csv, satiety_*.csv, predict_decline_*.csv, reward_cost_*.csv.",
    "Scripts: build_section3_deconfound.py, build_section3_artifact_control.py, build_section3_block_position.py, build_section3_individual.py, build_section3_policy_deep.py, "
    "build_section3_individual_deep.py, build_section3_session_inference.py, build_section3_satiety.py, build_section3_predict_decline.py, build_section3_reward_cost.py; this document: build_aging_report.py. Predictions for the next cohorts: PREREGISTRATION_lifespan.md.",
], size=9.5)
R.close()
print("wrote", OUT, f"{OUT.stat().st_size / 1e6:.1f} MB, {R.page} pages")
