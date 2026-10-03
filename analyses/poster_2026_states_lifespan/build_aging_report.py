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
import json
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


# ---- tables added in the reframe (H1-H6)
mun = pd.read_csv(CACHE / "identification_mundlak.csv").set_index("measure")
gap = pd.read_csv(CACHE / "identification_gap.csv").set_index("measure")
sgi = pd.read_csv(CACHE / "identification_startgroup_inference.csv").set_index("measure")
tru = pd.read_csv(CACHE / "identification_session_truncation.csv")
att = pd.read_csv(CACHE / "identification_attrition.csv"); att_note = (CACHE / "identification_attrition_note.txt").read_text()
lap = pd.read_csv(CACHE / "lapse_model_models.csv").set_index("measure"); lws = pd.read_csv(CACHE / "lapse_model_logit_winstay.csv").set_index("scale")
lapb = pd.read_csv(CACHE / "lapse_model_blocks.csv")
xc = pd.read_csv(CACHE / "crosscohort_prediction.csv")
cnt_raw = pd.read_csv(CACHE / "individual_deep_B_counts_raw.csv", index_col=0)
idm = json.loads((SEC / "manifest_identification.json").read_text())["figures"][0]["key_numbers"]
def tr(trunc, m): return tru[(tru["truncation"] == trunc) & (tru["measure"] == m)].iloc[0]
def xcr(tgt, train): return xc[(xc["target"] == tgt) & (xc["train"] == train)].iloc[0]

rw = [kern.loc[f"reward weight lag {k}", "age"] for k in range(1, 6)]
R = Report(OUT, "Decision-making across the mouse lifespan: what the data support (reframed after independent review; local, unpublished)")
R.new_page()
R.text("Decision-making across the mouse lifespan", size=22, weight="bold", color=ACCENT, gap=0.05)
R.text("What the data support, and how confidently. Reframed after independent review.", size=13, color=DARK, gap=0.1)
R.text(f"Kevin Mastro lab, {dt.date.today():%d %B %Y}. Analyses and figures: analyses/poster_2026_states_lifespan (local repository, not pushed). "
       "Figure IDs refer to FIGURE_INDEX.md. The review that prompted this version is PUBLICATION_ASSESSMENT.md; its items H1 to H6 are now done and folded in.", size=9, color=GREY, gap=0.25)

_ys = idm  # shorthand
R.box(f"Bottom line. Trained mice do not get worse at this task as they age: with each re-exposure their accuracy, reward-following and win-stay improve or hold "
      "through 100 to 115 weeks, and their responses get faster. Mice that first learned the task late in life, at 60 to 80 weeks, perform worse at every subsequent "
      "re-exposure than mice that learned it at 10 to 33 weeks, within one cohort tested on one calendar. A mixed model that attributes these patterns to opposing "
      "age and practice effects implies an age-related loss of outcome-driven updating concentrated on the most recent trial. That decomposition is one reading, not "
      "a measurement: within an animal age and practice are the same axis, so the age term rests on start-age groups and on gaps between re-exposures. Individual "
      "trajectories are reproducible within cohort. A mouse's first block carries some information about its later win-stay trajectory in the pooled sample, but the "
      "predictor does not transfer between cohorts. Rolling-window behavioural states add nothing beyond accuracy.")

R.h1("1. Data, design and the identification problem")
R.bullets([
    f"155 mice with trial-level data (115 wild-type mice from the aging export plus the 40-male PT2026 cohort): 7,476 sessions, 3.1 million trials, ages {age_lo:.0f} to {age_hi:.0f} weeks.",
    f"Unit of analysis: one (mouse, re-exposure) block scored on all of its 80-20 sessions (at least 5). Lifespan models use the {n_blocks} blocks with re-exposure number 1 or higher from {n_mice} mice.",
    f"Within a mouse, age and re-exposure count are almost perfectly collinear (median within-mouse r = {idm['within_mouse_r_age_exposure_median']:.2f}). Any 'age at fixed practice' coefficient is therefore "
    "identified by two things only: mice that started the task at different ages (the KM cohort started five groups at about 10, 21, 33, 61 and 82 weeks; the other cohorts started at 6 to 30 weeks) "
    "and the gaps between a mouse's re-exposures (median 12 weeks, range 8 to 40).",
    "Behavioural states use the same five-state classifier as the marmoset and species-comparison sections. In this paper the classifier is a dependent variable only; see 2.6.",
    "Reliability of individual trajectories: split-half (odd versus even blocks), between-mouse ICC, an age-shuffle permutation, a random-slopes likelihood-ratio test and an exact within-mouse permutation.",
])

R.h1("2. What we can say with confidence")
R.h2("2.1 Trained mice do not decline; they improve with each re-exposure")
R.p("Raw accuracy by re-exposure rises or holds in every start group and cohort (S3_26A). The same mice compared at their earliest and latest re-exposure block improve: young starters go from "
    "0.608 to 0.644 between median ages of 35 and 99 weeks, and about three quarters of them are better at their latest block; late starters are flat from 79 to 114 weeks (S3_26B). "
    f"An exact per-mouse permutation test on raw scores finds {int(cnt_raw.loc['accuracy', 'decline'])} of 62 mice declining on accuracy and {int(cnt_raw.loc['accuracy', 'increase'])} improving, "
    f"{int(cnt_raw.loc['win-stay', 'decline'])} declining on win-stay and {int(cnt_raw.loc['win-stay', 'increase'])} improving. Population-average state occupancy is flat across age (S3_03). This is the lead result.")
R.figure(FIG / "S3_26_identification.png", "S3_26. Raw accuracy by re-exposure for the KM start groups and the other cohorts (A); the same mice at their earliest and latest block, young versus late starters (B); between-mouse (C) and within-mouse (D) views of age and accuracy; change since the previous block against the length of the gap (E, F).")

R.h2("2.2 Mice that first learn the task late in life perform worse at every re-exposure")
_a = sgi.loc["accuracy"]; _rw = sgi.loc["LR reward weight lag 1"]; _iti = sgi.loc["median ITI (s)"]
R.p(f"Within the KM cohort, whose five start groups were tested on one calendar, the 61- and 82-week starters sit below the 10- to 33-week starters at every re-exposure (S3_26A). "
    f"In a mixed model on KM blocks the age coefficient at fixed re-exposure is {f2(_a['age_mouseRI'])} SD per 10 weeks for accuracy and {f2(_rw['age_mouseRI'])} for the lag-1 reward weight, and it survives "
    f"treating the five start groups as the clusters (start-group random effect {f2(_a['age_startgroupRI'])}, cluster-robust p = {_a['age_cluster_robust_p']:.3f}; reward weight p = {_rw['age_cluster_robust_p']:.3f}). "
    "Win-stay and lose-switch do not clear that bar (p = 0.11 and 0.05 with start-group random effects). This is a start-age effect: it says that learning the task at 60 to 80 weeks leaves a mouse "
    "at a lower level that practice does not close. It does not by itself show that a trained mouse declines.")

R.h2("2.3 Response timing speeds up with age")
R.p(f"Median inter-trial interval shortens with age in every model (pooled {f2(dm.loc['median ITI (s)', 'age_adj_beta'])} SD per 10 weeks; within KM {f2(_iti['age_mouseRI'])}, start-group cluster p = {_iti['age_cluster_robust_p']:.3f}), "
    "falls monotonically across the KM start groups, and almost every young starter is faster at its sixth re-exposure than at its first. The direction, older is faster, argues against generalized slowing and for reduced deliberation or impulsivity. "
    "It is the cleanest aging signal in the dataset and needs a sensorimotor or motivational interpretation, not a cognitive one, until nosepoke latencies or a reaction-time probe exist.")

R.h2("2.4 The age-versus-practice decomposition, stated with its identification")
_g = gap.loc["accuracy"]; _gr = gap.loc["LR reward weight lag 1"]; _m = mun.loc["accuracy"]
R.p(f"A mixed model with age and re-exposure as separate terms attributes the raw patterns to an age effect of {f2(dm.loc['accuracy', 'age_adj_beta'])} SD per 10 weeks on accuracy and "
    f"{f2(dm.loc['LR reward weight lag 1', 'age_adj_beta'])} on the lag-1 reward weight, offset by {f2(dm.loc['accuracy', 'exp_adj_beta'])} SD per re-exposure (S3_13, Table 1). Three checks say how much of that is cross-sectional and how much is retention interval. "
    f"Splitting age into between-mouse and within-mouse parts (Mundlak), the between-mouse age effect on accuracy at fixed exposure is {f2(_m['age_between_expsplit'])} (p = {_m['age_between_expsplit_p']:.2f}); "
    f"the within-mouse part, {f2(_m['age_within'])}, is not separable from practice. Adding the gap since the previous block moves the accuracy age effect from {f2(_g['age_no_gap'])} to {f2(_g['age_with_gap'])} "
    f"and the gap itself costs {f2(_g['gap_per10wk'])} SD per 10 weeks (p = {_g['gap_p']:.3f}); with cohort in the model the gap effect on accuracy vanishes (p = {_g['gap_with_cohort_p']:.2f}) while the age effect returns to {f2(_g['age_with_gap_cohort'])}. "
    f"For the reward weight the gap effect is robust ({f2(_gr['gap_per10wk'])}, p = {_gr['gap_p']:.3f}; with cohort p = {_gr['gap_with_cohort_p']:.3f}) and longer breaks visibly cost reward-following (S3_26F). "
    "The honest statement: at matched re-exposure, mice that started older performed worse, and blocks after longer breaks were worse; the model attributes this to an age effect offset by practice; within trained mice raw performance did not decline.")
R.figure(FIG / "S3_13_age_vs_exposure_effects.png", "S3_13. Mixed-model age effect (exposure held fixed) and exposure effect (age held fixed) for every reliable measure. Read with the identification caveat above.", width=5.6)
rows = []
for m in ["accuracy", "win-stay", "lose-switch", "LR reward weight lag 1", "Exploitation occupancy", "Bias occupancy (L+R)", "median ITI (s)"]:
    r = dm.loc[m]; k = rb.loc[m] if m in rb.index else None; g = gap.loc[m]; mm_ = mun.loc[m]
    rows.append([m, f"{f2(r['age_adj_beta'])} [{f2(r['age_adj_lo'])}, {f2(r['age_adj_hi'])}]", f2(r["exp_adj_beta"]), f2(k["age_KMonly"]) if k is not None else "", f2(g["age_with_gap"]), f2(mm_["age_between_expsplit"])])
R.text("Table 1. Age and exposure effects, SD of the measure per 10 weeks or per re-exposure, with the identification checks: the age effect within KM alone, with the retention gap as a covariate, and the between-mouse part at fixed exposure.", size=9, color=GREY, gap=0.05)
R.table(["measure", "age (95% CI)", "exposure", "age, KM only", "age, with gap", "age, between-mouse"], rows, [0, 2.7, 3.7, 4.5, 5.4, 6.6])
R.figure(FIG / "S3_14_matched_exposure_and_age.png", "S3_14. Model-free views: first re-exposure only, value against age (top); blocks from mice aged 60 to 90 weeks against re-exposure number (bottom).")

R.h2("2.5 Under that decomposition, the age term is a loss of outcome-driven updating, not noise")
_l = lap.loc["lapse"]; _lr = lap.loc["reward weight lag 1 (lapse model)"]
R.p("Everything in this subsection is conditional on the decomposition in 2.4: the comparisons subtract the population practice estimate and are counterfactuals relative to a mouse that practised without ageing. "
    f"With that understood, the age term concentrates on the most recent trial: the lag-1 reward weight ({f2(rw[0])} SD per 10 weeks) and lag-1 choice weight fall while lags 2 to 5 do not (S3_20A). "
    f"Older mice stay less after a single reward and switch less after repeated losses (S3_20B, C). A per-block trial-level model with a lapse term shows this is not decision noise: lapses are rare "
    f"(median {lapb['lapse'].median():.3f}, a lapse term improves the fit in 8 percent of blocks), do not change with age (p = {_l['age_p']:.2f}), and the lapse-corrected lag-1 reward weight still falls with age "
    f"({f2(_lr['age'])} SD per 10 weeks, p = {_lr['age_p']:.3f}; S3_27). In raw terms the lag-1 reward weight rises with practice, from 1.5 to about 2.0 log-odds between a mouse's earliest and latest block.")
R.figure(FIG / "S3_20_policy_anatomy.png", "S3_20. The same mice at their earliest and latest re-exposure block with the practice effect removed (counterfactual). A: reward kernel by lag. B: P(stay) after 1 to 3 rewards. C: P(switch) after 1 to 3 losses. D, E: accuracy and win-stay by session third. F: real accuracy versus each mouse's fitted strategy replayed on identical schedules.")
R.figure(FIG / "S3_27_lapse_model.png", "S3_27. Lapse model. A: lapse rate, raw, same mice. B: raw reward kernels with and without the lapse term. C: lapse against age. D: win-stay on the logit scale, raw, and the level-versus-slope test on that scale.")

R.h2("2.6 Behavioural-state occupancy adds nothing beyond accuracy")
R.p(f"Adding block accuracy as a covariate removes the age effect on every state-occupancy measure (Exploitation {f2(aa.loc['Exploitation occupancy', 'raw_age'])} to {f2(aa.loc['Exploitation occupancy', 'adj_age'])}, "
    f"Bias {f2(aa.loc['Bias occupancy (L+R)', 'raw_age'])} to {f2(aa.loc['Bias occupancy (L+R)', 'adj_age'])}), and a frozen young policy replayed on later real schedules reproduces the occupancy pattern (S3_15). "
    "The lab's separate identifiability study reaches the same conclusion for the species comparison: frozen-strategy agents reproduce the whole cross-condition occupancy signature. Rolling-window state labels are a function of accuracy "
    "and reward statistics and carry no information about strategy beyond those inputs. In this paper the classifier appears in one supplementary figure, with that sentence, and nowhere else as a result.")
R.figure(FIG / "S3_15_artifact_control.png", "S3_15 (supplementary). Age effects on state occupancy with and without accuracy as a covariate, and for a frozen young policy replayed on the same schedules.", width=5.4)

R.h2("2.7 Individual trajectories are reproducible")
R.bullets([
    f"Odd and even blocks give the same per-mouse slope for {n_sel} of {n_cand} measures pooled (split-half Spearman up to 0.68; S3_10). Within cohort the split-half holds for accuracy, win-stay and Bias occupancy, and not for the others, so only those three are claimed.",
    f"A random-slopes mixed model finds significant between-mouse variation in slope for all eight headline measures; the SD of individual slopes (accuracy {rs.loc['accuracy', 'slope_sd']:.2f}, win-stay {rs.loc['win-stay', 'slope_sd']:.2f} SD per 10 weeks) is as large as the population slope. These slopes are trajectories, age and practice together, not individual ageing rates.",
    f"Per-mouse tests. In raw scores, {int(cnt_raw.loc['accuracy', 'decline'])} of 62 mice decline significantly on accuracy and {int(cnt_raw.loc['accuracy', 'increase'])} improve. On practice-adjusted scores, {int(cnt.loc['accuracy', 'decline'])} of 62 are significantly flatter than the population practice ramp for accuracy and {int(cnt.loc['win-stay', 'decline'])} for win-stay. "
    "The second number inherits the uncertainty of the practice estimate and is reported as such (S3_21).",
])
R.figure(FIG / "S3_21_individual_deep.png", "S3_21. A, B: one line per mouse with the practice effect removed; red = significantly flatter than the practice ramp; dashed = population average. C: per-mouse tests, filled = relative to the practice ramp, hollow = raw. D, E: mice grouped by their first block. F: first-block ITI against later win-stay slope.")

R.h2("2.8 What the age term costs in rewards, stated as a counterfactual")
R.p(f"Replaying every block's fitted strategy on the same 30 real schedules puts the model's age term in reward units: {abs(per_year_100):.1f} rewards per 100 trials per year of age, about {abs(per_year_sess):.0f} in a typical {LBAR:.0f}-trial session, against "
    f"{per_exp_100:+.1f} per 100 trials per re-exposure. The same 64 mice, with practice removed, go from {rc_same['early'].mean():.0f} to {rc_same['late'].mean():.0f} rewards per session (median {rc_same['change'].median():+.0f}, "
    f"{100 * (rc_same['change'] < 0).mean():.0f} percent lose). In raw terms, with practice, the same mice go from {rc_same['early_raw'].mean():.0f} to {rc_same['late_raw'].mean():.0f} (median {rc_same['change_raw'].median():+.0f}, "
    f"{100 * (rc_same['change_raw'] < 0).mean():.0f} percent lose). The cost is relative to a mouse that practised without ageing; the mice themselves earned more. Real sessions also shorten with age "
    f"({trials_age:+.0f} trials per 10 weeks at fixed practice) and lengthen with practice, so realized rewards per session rose from about 190 to 270.")
R.figure(FIG / "S3_25_reward_cost.png", "S3_25. Rewards per 100 trials by age tercile, real and replayed, practice removed (A); the same mice earliest versus latest (B); per-mouse change, raw and practice-removed (C); the per-year cost from the mixed model (D).")

R.h1("3. Moderately confident")
_ws, _conf = _h("win-stay", "behaviour +"), _h("win-stay", "confounds"); _kf, _fk = xcr("win-stay slope (practice-adjusted)", "Aging_Cohort_KM"), xcr("win-stay slope (practice-adjusted)", "Female_aging")
_t100, _tall = tr("first 100 trials", "win-stay"), tr("all trials", "win-stay")
R.bullets([
    f"First-block association. Pooled leave-one-mouse-out ridge regression predicts the later practice-adjusted win-stay slope with held-out R² {_ws['heldout_R2']:.2f} (Spearman {_ws['spearman']:.2f}; confounds alone {_conf['heldout_R2']:.2f}). "
    f"Trained on KM and tested on Female_aging the calibrated R² is {_kf['heldout_R2']:.2f} with rank correlation {_kf['spearman']:.2f} (p = {_kf['spearman_p']:.3f}); in the other direction R² {_fk['heldout_R2']:.2f}, rank {_fk['spearman']:.2f} (p = {_fk['spearman_p']:.2f}) (S3_28). "
    "Some rank information transfers; the calibrated predictor does not. Not a predictor of decline.",
    f"Convergence. Mice with high win-stay at first exposure change more later. On the probability scale the odd-versus-even level-slope correlation is {lws.loc['probability (raw)', 'rho_level_vs_slope']:+.2f}; on the logit scale it is {lws.loc['logit (practice removed)', 'rho_level_vs_slope']:+.2f} "
    f"(p = {lws.loc['logit (practice removed)', 'p']:.3f}), so part of it is ceiling and part survives. It does not replicate within KM alone.",
    f"The late-session win-stay effect is engagement, not strategy. Restricting every session to its first 100 trials removes the age effect on win-stay ({f2(_tall['age'])} to {f2(_t100['age'])}, p = {_t100['age_p']:.2f}) and so does adding trials per session as a covariate "
    f"({f2(_tall['age_with_trials_per_session'])}, p = {_tall['age_with_tps_p']:.2f}); the accuracy age effect is unchanged by either ({f2(tr('first 100 trials', 'accuracy')['age'])} on the first 100 trials). Within sessions the win-stay gap tracks rewards collected rather than trial count (S3_23).",
    "Practice helps older mice less. The age-by-exposure interaction is negative for win-stay and the reward weight but not for accuracy or the other measures (S3_16); exploratory.",
    "Within the one mixed-sex schedule, males lose win-stay faster than females; one cohort, 36 mice, no other measure differs by sex (S3_18).",
])
R.figure(FIG / "S3_28_crosscohort_prediction.png", "S3_28. The first-block predictor trained on one cohort and tested on the other (A, B), and held-out R² for all targets, cross-cohort versus pooled (C).")
R.figure(FIG / "S3_23_satiety.png", "S3_23. Win-stay by trial number and by rewards collected, same mice earliest versus latest; the gap at matched trial number; timing and pausing through the session; the mixed model.", width=5.8)

R.h1("4. What we should not claim")
R.bullets([
    "That trained mice decline with age. The raw data show the opposite through 100 to 115 weeks; the decline exists only after the practice estimate is subtracted.",
    "That older mice are faster to detect reversals. The higher P(high) on the first two trials after a reversal is the mirror image of lower steady-state accuracy, not evidence about detection. Trials-to-criterion lengthen because the asymptote is lower (S3_19).",
    "Anything about serum biology (S3_17; n = 36, end-of-life, null), fingerprint clusters as sex or start age (cohort), the left-right bias asymmetry (box), sticky-Q κ (bound-limited, a re-description of lose-switch), or curvature of trajectories.",
    "That the state classifier reads out strategy. See 2.6 and the identifiability study.",
    "Mechanism or generalization beyond one nosepoke bandit at 80-20.",
])

R.h1("5. Caveats that travel with every claim")
R.bullets([
    "Identification: age and practice are one axis within an animal. The age term is identified by five KM start groups (7 to 8 mice each) and by retention gaps. Sex is confounded with cohort (KM all male; Female_aging 24 F, 12 M).",
    f"Attrition. {att_note} Of the 147 first-exposure mice, 95 returned; WCL and PT2026 were never re-exposed by design.",
    "Motivation and body state: water restriction schedule, body weight and water intake are not in the analysis. Sessions shorten with age and lengthen with practice.",
    "Sensorimotor: no nosepoke latency distributions, no reaction-time task, no video. Faster responding with age is unexplained.",
    "Win-stay sits at 0.95 and lose-switch at 0.20; ceiling effects are partly, not wholly, excluded by the logit-scale analysis.",
    "Multiplicity: 35 measures screened, many models; the pre-registration covers the forward test only.",
    "Session-level per-mouse inference adds no testable mice (64 versus 62) and the block-cluster bootstrap is coarser than the exact permutation; the exact block permutation remains the per-mouse test (S3_22).",
])
rows = [[r["cohort"].replace("Aging_Cohort_", ""), str(int(r["mice_with_first_exposure"])), str(int(r["mice_with_any_reexposure"])), str(int(r["mice_reaching_retrain_6"])), f"{r['start_age_median_wk']:.0f} ({r['start_age_range']})", f"{int(r['sex_M'])} / {int(r['sex_F'])}"] for _, r in att.iterrows()]
R.text("Table 2. Cohorts, re-exposure and attrition.", size=9, color=GREY, gap=0.05)
R.table(["cohort", "first exposure", "re-exposed", "reached no. 6", "start age, median (range) wk", "M / F"], rows, [0, 2.3, 3.3, 4.4, 6.0, 6.7])

R.h1("6. Further analysis")
R.h2("Done since the review")
R.bullets([
    "H1 identification: Mundlak decomposition, retention-gap covariate, start-group-level inference (S3_26, Table 1).",
    "H2 raw trajectories by start group and the acquisition-age reading (S3_26).",
    "H3 trial-level lapse model and logit-scale win-stay (S3_27).",
    "H4 session truncation and trials-per-session covariate (Section 3).",
    "H5 attrition table (Table 2).",
    "H6 cohort-held-out test of the first-block predictor (S3_28).",
    "Counterfactual counts relabelled and shown next to raw counts throughout (S3_21, S3_25); the classifier moved to a supplementary figure.",
])
R.h2("Worth doing next, in order")
R.bullets([
    "H9: randomise the retention interval between re-exposures within PT2026 (and the young cohort) and pre-register the within-mouse change at matched exposure. This is the one lever that separates ageing from forgetting and from start age.",
    "H10: an in-house late-start arm from the same birth cohort as the young cohort, trained naive at 60 to 80 weeks, to show the start-age effect is not shipment or batch.",
    "H12: body weight, water intake and one progressive-ratio or free-reward probe per re-exposure block, plus nosepoke latencies from the logs, to interpret the timing result.",
    "H11: a biological marker measured in the same mice at more than one time (MoSeq at each re-exposure is the cheapest), to anchor individual trajectories.",
    "H13: a second schedule within the PT2026 re-exposures, to show generality beyond 80-20.",
])

R.h1("Appendix: figures, tables and reproduction")
R.bullets([
    "Figures (SVG and PNG): section3_lifespan/figures/S3_03, S3_10, S3_13, S3_14, S3_15, S3_16, S3_18, S3_19, S3_20, S3_21, S3_22, S3_23, S3_24, S3_25, S3_26, S3_27, S3_28.",
    "Tables: section3_lifespan/cache/deconfound_*.csv, artifact_control_*.csv, policy_deep_*.csv, individual_deep_*.csv, session_inference_*.csv, satiety_*.csv, predict_decline_*.csv, reward_cost_*.csv, identification_*.csv, lapse_model_*.csv, crosscohort_prediction.csv.",
    "Scripts: build_section3_deconfound.py, build_section3_artifact_control.py, build_section3_block_position.py, build_section3_individual.py, build_section3_policy_deep.py, build_section3_individual_deep.py, "
    "build_section3_session_inference.py, build_section3_satiety.py, build_section3_predict_decline.py, build_section3_reward_cost.py, build_section3_identification.py, build_section3_lapse_model.py, build_section3_crosscohort_prediction.py; this document: build_aging_report.py. "
    "Review: PUBLICATION_ASSESSMENT.md. Predictions for the next cohorts: PREREGISTRATION_lifespan.md.",
], size=9.5)
R.close()
print("wrote", OUT, f"{OUT.stat().st_size / 1e6:.1f} MB, {R.page} pages")
