"""Section 3, point 4 -- sex vs schedule: the Female_aging cohort ran 12 males and 24 females on one schedule.

(a) Fingerprint: PC1 score (and 2-cluster membership from the S3_11 clustering) by group: KM males,
    Female_aging males, Female_aging females. If FC males sit with FC females, the heatmap split is schedule;
    if with KM males, it is sex.
(b) Within Female_aging only: mixed model y ~ age10 * sex + exposure (mouse random intercept) for the key
    measures -> sex x age interaction = sex difference in the age slope on an identical schedule.
Figure S3_18.
"""
from __future__ import annotations
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from scipy import stats
from scipy.cluster.hierarchy import linkage, fcluster
warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import poster_style as ps
ps.apply()
SEC = HERE / "section3_lifespan"; FIG, CACHE = SEC / "figures", SEC / "cache"
sl = pd.read_csv(CACHE / "individual_slopes_per_mouse.csv").set_index("Mouse")
coh = pd.read_csv(CACHE / "block_summary_marmoset.csv")[["Mouse", "cohort"]].drop_duplicates("Mouse").set_index("Mouse")["cohort"]
screen = pd.read_csv(CACHE / "individual_measure_screen.csv"); HEAT = screen.loc[screen.selected, "measure"].tolist()[:12]
Z = sl[HEAT].dropna(); Zs = (Z - Z.mean()) / Z.std()
U, S, Vt = np.linalg.svd(Zs.to_numpy(), full_matrices=False); load = Vt[0]; pc1 = U[:, 0] * S[0]
if load[HEAT.index("accuracy")] < 0: pc1 = -pc1
fp = pd.DataFrame({"PC1": pc1}, index=Zs.index); fp["sex"] = sl.loc[fp.index, "sex"]; fp["cohort"] = coh.reindex(fp.index)
fp["cluster"] = fcluster(linkage(Zs.to_numpy(), method="average", metric="euclidean"), 2, criterion="maxclust")
fp["group"] = np.select([(fp.cohort == "Aging_Cohort_KM"), (fp.cohort == "Female_aging") & (fp.sex == "M"), (fp.cohort == "Female_aging") & (fp.sex == "F")],
                        ["KM male", "FC male", "FC female"], default="other")
fp = fp[fp.group != "other"]
print(pd.crosstab(fp.group, fp.cluster)); print(fp.groupby("group")["PC1"].agg(["count", "median"]).round(2))
tests = {}
for a, b_ in [("FC male", "FC female"), ("FC male", "KM male"), ("FC female", "KM male")]:
    u = stats.mannwhitneyu(fp[fp.group == a].PC1, fp[fp.group == b_].PC1); tests[f"{a} vs {b_}"] = float(u.pvalue)
print("Mann-Whitney PC1:", {k: round(v, 3) for k, v in tests.items()})
ct = pd.crosstab(fp[fp.cohort == "Female_aging"].sex, fp[fp.cohort == "Female_aging"].cluster)
fisher_p = float(stats.fisher_exact(ct.to_numpy())[1]) if ct.shape == (2, 2) else np.nan
print("Fisher sex x cluster within FC:", round(fisher_p, 3))

b = pd.read_csv(CACHE / "individual_block_scores.csv"); b = b.merge(coh.rename("cohort"), left_on="Mouse", right_index=True)
fc = b[(b.cohort == "Female_aging") & (b.retrain >= 1)].copy(); fc["age10"] = fc.age_wk / 10; fc["exposure"] = fc.retrain.astype(float)
M = ["accuracy", "Bias occupancy (L+R)", "Exploitation occupancy", "win-stay", "LR reward weight lag 1", "switch after 2 same-side losses", "sticky-Q κ", "median ITI (s)", "median trial duration (s)"]
rows = []
for m in M:
    d = fc.dropna(subset=[m]).copy(); d["y"] = (d[m] - d[m].mean()) / d[m].std(); d["a"] = d.age10 - d.age10.mean()
    r = smf.mixedlm("y ~ a * C(sex) + exposure", d, groups=d["Mouse"]).fit(reml=True, method=["lbfgs", "powell"])
    k = [c for c in r.params.index if c.startswith("a:C(sex)")][0]; ci = r.conf_int()
    rows.append({"measure": m, "age_F": r.params["a"], "age_F_p": r.pvalues["a"], "sexM_x_age": r.params[k], "lo": ci.loc[k, 0], "hi": ci.loc[k, 1], "p": r.pvalues[k], "n_blocks": len(d), "n_mice": d.Mouse.nunique()})
R = pd.DataFrame(rows); R.to_csv(CACHE / "sex_within_schedule_models.csv", index=False)
pd.set_option("display.width", 200); print(R.round(3).to_string(index=False))
print(f"FC blocks: {len(fc)}, mice {fc.Mouse.nunique()} ({fc.drop_duplicates('Mouse').sex.value_counts().to_dict()})")

start = b[b.retrain >= 1].sort_values("retrain").groupby("Mouse")["age_wk"].first()
fp["start_age"] = start.reindex(fp.index)
rho_s, p_s = stats.spearmanr(fp.start_age, fp.PC1)
within = {g: stats.spearmanr(fp[fp.group == g].start_age, fp[fp.group == g].PC1) for g in ["KM male"]}
print(f"PC1 vs age at first re-exposure: rho {rho_s:+.2f} p {p_s:.4f} (n {len(fp)}); within KM males rho {within['KM male'][0]:+.2f} p {within['KM male'][1]:.3f}")
fig, (ax1, ax3, ax2) = plt.subplots(1, 3, figsize=(16, 6.6), gridspec_kw={"width_ratios": [1, 1, 1.5], "wspace": 0.55})
order = ["KM male", "FC male", "FC female"]; cols = {"KM male": ps.SEX_COLORS["M"], "FC male": "#5D6D7E", "FC female": ps.SEX_COLORS["F"]}
rng = np.random.default_rng(3)
for i, g in enumerate(order):
    v = fp[fp.group == g].PC1; ax1.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=60, color=cols[g], alpha=0.75, linewidths=0)
    ax1.plot([i - 0.3, i + 0.3], [v.median()] * 2, color=ps.DARK, lw=3)
ax1.set_xticks(range(3)); ax1.set_xticklabels([f"{g.replace(' ', chr(10))}\n(n = {int((fp.group == g).sum())})" for g in order], fontsize=ps.FS_TICK - 2)
ax1.axhline(0, color=ps.LIGHT_GREY, lw=1); ax1.set_ylabel("fingerprint PC1 (accuracy rises with age →)")
ax1.set_title("Fingerprint by group", fontsize=ps.FS_LABEL - 1, pad=8)
ax1.text(0.02, 0.02, f"FC M vs FC F: p = {tests['FC male vs FC female']:.2f}\nFC M vs KM M: p = {tests['FC male vs KM male']:.2f}", transform=ax1.transAxes, va="bottom", fontsize=ps.FS_ANNOT - 3)
for g in order:
    v = fp[fp.group == g]; ax3.scatter(v.start_age, v.PC1, s=60, color=cols[g], alpha=0.75, linewidths=0, label=g)
k, c0 = np.polyfit(fp.start_age, fp.PC1, 1); xx = np.linspace(fp.start_age.min(), fp.start_age.max(), 20); ax3.plot(xx, k * xx + c0, color=ps.DARK, lw=ps.LW_LINE)
ax3.text(0.03, 0.03, f"ρ = {rho_s:+.2f}, p = {p_s:.3f}\nn = {len(fp)} mice", transform=ax3.transAxes, va="bottom", fontsize=ps.FS_ANNOT - 3)
ax3.set_xlabel("Age at first re-exposure (weeks)"); ax3.set_ylabel("fingerprint PC1"); ax3.set_title("PC1 vs start age: no relation", fontsize=ps.FS_LABEL - 1, pad=8)
ax3.axhline(0, color=ps.LIGHT_GREY, lw=1)
y = np.arange(len(R))[::-1]
for yi, (_, r) in zip(y, R.iterrows()):
    ax2.plot([r.lo, r.hi], [yi, yi], color=ps.DARK, lw=2.2, alpha=0.8)
    ax2.plot(r.sexM_x_age, yi, "o", ms=11, color=ps.DARK if r.p < 0.05 else "white", markeredgecolor=ps.DARK, markeredgewidth=2, zorder=4)
ax2.axvline(0, color=ps.DARK, lw=1.2); ax2.set_yticks(y); ax2.set_yticklabels(R.measure, fontsize=ps.FS_TICK - 1)
ax2.set_xlabel("male − female difference in age slope\n(SD per 10 wk, Female_aging cohort only)", fontsize=ps.FS_TICK)
ax2.set_title(f"Sex × age, one schedule ({fc.Mouse.nunique()} mice)", fontsize=ps.FS_LABEL - 1, pad=8); ax2.grid(axis="x", color="#eeeeee", lw=1)
fig.tight_layout()
p18 = ps.save(fig, FIG / "S3_18_sex_within_schedule.svg"); plt.close(fig); ps.assert_text_is_text(p18); print("saved", p18.name)
man = {"scripts": [str(HERE / "build_section3_sex_within_schedule.py")], "not_built": [], "notes": "sex vs schedule",
       "figures": [{"id": "S3_18", "file": str(p18), "title": "Sex versus schedule", "size_in": "16 x 6.6",
                    "description": "Left: fingerprint PC1 for KM males, Female_aging males and Female_aging females. Middle: PC1 vs age at first re-exposure. Right: male minus female difference in the age slope within the Female_aging cohort (mixed model y ~ age*sex + exposure).",
                    "data_sources": [str(CACHE / "individual_slopes_per_mouse.csv"), str(CACHE / "individual_block_scores.csv")],
                    "key_numbers": [f"PC1 vs age at first re-exposure: Spearman rho {rho_s:+.2f}, p {p_s:.4f}, n {len(fp)}; within KM males rho {within['KM male'][0]:+.2f}", f"PC1 medians: {fp.groupby('group')['PC1'].median().round(2).to_dict()}", f"Mann-Whitney: {tests}", f"Fisher sex x cluster within FC p = {fisher_p:.3f}", f"cluster crosstab: {pd.crosstab(fp.group, fp.cluster).to_dict()}"] +
                                   [f"{r.measure}: male-female age-slope difference {r.sexM_x_age:+.2f} SD/10 wk (p {r.p:.3g}); female age slope {r.age_F:+.2f} (p {r.age_F_p:.3g})" for _, r in R.iterrows()],
                    "caveats": ["Only 12 FC males; the within-cohort sex test is low-powered.", "KM males started at a wide range of ages; FC started at 11-30 wk."]}]}
(SEC / "manifest_sex.json").write_text(json.dumps(man, indent=1, default=str))
