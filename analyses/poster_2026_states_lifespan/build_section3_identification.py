"""Identification of the age effect (S3_26): H1, H2, H4, H5 of PUBLICATION_ASSESSMENT.md.

Within a mouse, age and re-exposure count move together, so an "age at fixed practice" coefficient is identified by
(i) mice that started the task at different ages and (ii) gaps between re-exposures.  This script shows the raw
data behind that and the models that make the decomposition explicit:
  A  raw accuracy by re-exposure, KM start groups and the other cohorts            (H2)
  B  same mice, raw earliest vs latest block: young starters and old starters      (H2)
  C  between-mouse view: each mouse's mean accuracy vs its mean age                 (H1, Mundlak between part)
  D  within-mouse view: deviations from the mouse's own mean (age and practice move together here)
  E/F change since the previous block vs the gap since the previous block          (H1, retention interval)
Tables: identification_mundlak.csv, identification_gap.csv, identification_startgroup_inference.csv (H1),
        identification_session_truncation.csv (H4), identification_attrition.csv (H5).
"""
from __future__ import annotations
import json, sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import matplotlib; matplotlib.use("Agg")  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import poster_style as ps  # noqa: E402
ps.apply()
SEC = HERE / "section3_lifespan"; FIG, CACHE = SEC / "figures", SEC / "cache"
T0 = time.time()
def log(m): print(f"[{time.time() - T0:6.1f}s] {m}", flush=True)
MEAS = ["accuracy", "win-stay", "lose-switch", "LR reward weight lag 1", "median ITI (s)", "Exploitation occupancy", "Bias occupancy (L+R)"]
allb = pd.read_csv(CACHE / "individual_block_scores.csv")
coh = pd.read_csv(CACHE / "sticky_fits_by_block.csv")[["Mouse", "cohort"]].drop_duplicates("Mouse")
allb = allb.merge(coh, on="Mouse", how="left").sort_values(["Mouse", "age_wk"]).reset_index(drop=True)
allb["start_age"] = allb.groupby("Mouse")["age_wk"].transform("min")
allb["gap10"] = allb.groupby("Mouse")["age_wk"].diff() / 10          # weeks since the previous block (incl. first exposure), /10
r = allb[allb["retrain"] >= 1].copy(); r["age10"] = r["age_wk"] / 10; r["exposure"] = r["retrain"].astype(float)
r["age_b"] = r.groupby("Mouse")["age10"].transform("mean"); r["age_w"] = r["age10"] - r["age_b"]
r["exp_b"] = r.groupby("Mouse")["exposure"].transform("mean"); r["exp_w"] = r["exposure"] - r["exp_b"]
SG_EDGES = [0, 15, 27, 45, 70, 200]
km = r[r["cohort"] == "Aging_Cohort_KM"].copy(); km["start_group"] = pd.cut(km["start_age"], SG_EDGES, labels=False)
sg_label = km.groupby("start_group")["start_age"].median().round().astype(int).to_dict()
def z(s): return (s - s.mean()) / s.std()
def fit(formula, d, groups):
    return smf.mixedlm(formula, d, groups=groups).fit(reml=True, method=["lbfgs", "powell"])

# ------------------------------------------------------------------ H1a Mundlak
rows = []
for m in MEAS:
    d = r.dropna(subset=[m, "sex"]).copy(); d["y"] = z(d[m])
    m0 = fit("y ~ age10 + exposure + C(sex)", d, d["Mouse"])
    m1 = fit("y ~ age_w + age_b + exposure + C(sex)", d, d["Mouse"])
    m2 = fit("y ~ age_w + age_b + exp_w + exp_b + C(sex)", d, d["Mouse"])
    rows.append({"measure": m, "age_pooled": m0.params["age10"], "age_pooled_p": m0.pvalues["age10"],
                 "age_within": m1.params["age_w"], "age_within_p": m1.pvalues["age_w"], "age_between": m1.params["age_b"], "age_between_p": m1.pvalues["age_b"],
                 "age_between_expsplit": m2.params["age_b"], "age_between_expsplit_p": m2.pvalues["age_b"], "exp_within": m2.params["exp_w"], "exp_between": m2.params["exp_b"]})
MUN = pd.DataFrame(rows); MUN.to_csv(CACHE / "identification_mundlak.csv", index=False)
w_r = r.groupby("Mouse").apply(lambda g: np.corrcoef(g["age10"], g["exposure"])[0, 1] if len(g) >= 3 else np.nan).dropna()
log(f"within-mouse r(age, exposure) median {w_r.median():.3f}; pooled {np.corrcoef(r['age10'], r['exposure'])[0, 1]:.2f}; between-mouse {np.corrcoef(r.groupby('Mouse')['age10'].mean(), r.groupby('Mouse')['exposure'].mean())[0, 1]:.2f}")
pd.set_option("display.width", 220); print("--- Mundlak (SD units per 10 wk)"); print(MUN.round(3).to_string(index=False))

# ------------------------------------------------------------------ H1b retention gap
rows = []
for m in MEAS:
    d = r.dropna(subset=[m, "sex", "gap10"]).copy(); d["y"] = z(d[m])
    m0 = fit("y ~ age10 + exposure + C(sex)", d, d["Mouse"]); m1 = fit("y ~ age10 + exposure + gap10 + C(sex)", d, d["Mouse"]); m2 = fit("y ~ age10 + exposure + gap10 + C(sex) + C(cohort)", d, d["Mouse"])
    rows.append({"measure": m, "n_blocks": len(d), "age_no_gap": m0.params["age10"], "age_with_gap": m1.params["age10"], "age_with_gap_p": m1.pvalues["age10"],
                 "gap_per10wk": m1.params["gap10"], "gap_p": m1.pvalues["gap10"], "age_with_gap_cohort": m2.params["age10"], "age_with_gap_cohort_p": m2.pvalues["age10"], "gap_with_cohort": m2.params["gap10"], "gap_with_cohort_p": m2.pvalues["gap10"]})
GAP = pd.DataFrame(rows); GAP.to_csv(CACHE / "identification_gap.csv", index=False)
log(f"gap since previous block: median {r['gap10'].median() * 10:.1f} wk, range {r['gap10'].min() * 10:.1f}-{r['gap10'].max() * 10:.1f}")
print("--- retention gap"); print(GAP.round(3).to_string(index=False))

# ------------------------------------------------------------------ H1c start-group-level inference (KM)
rows = []
for m in MEAS:
    d = km.dropna(subset=[m]).copy(); d["y"] = z(d[m])
    mm = fit("y ~ age10 + exposure", d, d["Mouse"]); ms = fit("y ~ age10 + exposure", d, d["start_group"])
    ols = smf.ols("y ~ age10 + exposure", d).fit(cov_type="cluster", cov_kwds={"groups": d["start_group"]})
    rows.append({"measure": m, "n_blocks": len(d), "n_mice": d["Mouse"].nunique(), "age_mouseRI": mm.params["age10"], "age_mouseRI_p": mm.pvalues["age10"],
                 "age_startgroupRI": ms.params["age10"], "age_startgroupRI_p": ms.pvalues["age10"], "age_cluster_robust_p": ols.pvalues["age10"], "exposure": mm.params["exposure"]})
SGI = pd.DataFrame(rows); SGI.to_csv(CACHE / "identification_startgroup_inference.csv", index=False)
print("--- KM start-group inference"); print(SGI.round(3).to_string(index=False))

# ------------------------------------------------------------------ H5 attrition
first = allb[allb["retrain"] == 0].set_index("Mouse"); maxr = allb.groupby("Mouse")["retrain"].max(); nblk = allb.groupby("Mouse").size()
rows = []
for c, g in allb.drop_duplicates("Mouse").groupby("cohort"):
    mice = g["Mouse"]; f = first.reindex(mice).dropna(subset=["age_wk"])
    rows.append({"cohort": c, "mice_with_first_exposure": len(f), "mice_with_any_reexposure": int((maxr.reindex(mice) >= 1).sum()), "mice_reaching_retrain_6": int((maxr.reindex(mice) >= 6).sum()),
                 "median_blocks": float(nblk.reindex(mice).median()), "start_age_median_wk": float(f["age_wk"].median()), "start_age_range": f"{f['age_wk'].min():.0f}-{f['age_wk'].max():.0f}",
                 "sex_M": int((g["sex"] == "M").sum()), "sex_F": int((g["sex"] == "F").sum())})
ATT = pd.DataFrame(rows)
r1 = r[r["retrain"] == 1].set_index("Mouse"); reach6 = maxr.reindex(r1.index) >= 6
long_coh = r1["cohort"].isin(["Aging_Cohort_KM", "Female_aging"])
drop_age = r1.loc[long_coh & ~reach6, "age_wk"]; keep_age = r1.loc[long_coh & reach6, "age_wk"]
ATT.attrs["note"] = (f"KM+FA mice at retrain 1: {int(reach6[long_coh].sum())} of {int(long_coh.sum())} reached retrain 6; those that did not were older at retrain 1 "
                     f"(median {drop_age.median():.0f} vs {keep_age.median():.0f} wk, Mann-Whitney p = {stats.mannwhitneyu(drop_age, keep_age).pvalue:.3f}) with the same retrain-1 accuracy "
                     f"({r1.loc[long_coh & ~reach6, 'accuracy'].mean():.3f} vs {r1.loc[long_coh & reach6, 'accuracy'].mean():.3f}).")
ATT.to_csv(CACHE / "identification_attrition.csv", index=False); (CACHE / "identification_attrition_note.txt").write_text(ATT.attrs["note"])
print("--- attrition"); print(ATT.to_string(index=False)); print(ATT.attrs["note"])

# ------------------------------------------------------------------ H4 session truncation + engagement covariate
cols = ["Mouse", "Session ID", "Date", "retrain", "Trial", "Decision", "Reward", "Target"]
t = pd.read_parquet(CACHE / "trials_classified_marmoset_thresholds.parquet", columns=cols)
t = t[t["retrain"] >= 1].merge(r[["Mouse", "retrain"]], on=["Mouse", "retrain"]).sort_values(["Mouse", "retrain", "Date", "Session ID", "Trial"]).reset_index(drop=True)
sess = t["Session ID"].to_numpy(); c = t["Decision"].to_numpy(float); rw = t["Reward"].to_numpy(float)
c1 = np.roll(c, 1); r1v = np.roll(rw, 1); ok = np.roll(sess, 1) == sess
t["acc"] = (c == t["Target"].to_numpy(float)).astype(float); t["ws"] = np.where(ok & (r1v == 1), (c == c1).astype(float), np.nan)
t["k"] = t.groupby("Session ID", sort=False).cumcount()
rows = []
for N, lab in [(100, "first 100 trials"), (200, "first 200 trials"), (10 ** 6, "all trials")]:
    tt = t[t["k"] < N]; bs = tt.groupby(["Mouse", "retrain"]).agg(acc=("acc", "mean"), ws=("ws", "mean")).reset_index().merge(r[["Mouse", "retrain", "age10", "exposure", "sex", "trials per session"]], on=["Mouse", "retrain"])
    bs["tps_z"] = z(bs["trials per session"])
    for m, col in [("accuracy", "acc"), ("win-stay", "ws")]:
        d = bs.dropna(subset=[col, "sex"]).copy(); d["y"] = z(d[col])
        m0 = fit("y ~ age10 + exposure + C(sex)", d, d["Mouse"])
        row = {"truncation": lab, "measure": m, "n_blocks": len(d), "age": m0.params["age10"], "age_p": m0.pvalues["age10"], "exposure": m0.params["exposure"]}
        if N >= 10 ** 6:
            m1 = fit("y ~ age10 + exposure + tps_z + C(sex)", d, d["Mouse"]); row.update({"age_with_trials_per_session": m1.params["age10"], "age_with_tps_p": m1.pvalues["age10"], "tps_coef": m1.params["tps_z"], "tps_p": m1.pvalues["tps_z"]})
        rows.append(row)
TRU = pd.DataFrame(rows); TRU.to_csv(CACHE / "identification_session_truncation.csv", index=False)
print("--- session truncation / engagement covariate"); print(TRU.round(3).to_string(index=False))

# ------------------------------------------------------------------ figure (raw data only)
TFS = ps.FS_LEGEND + 1
fig, axes = plt.subplots(2, 3, figsize=(18, 13), gridspec_kw={"wspace": 0.45, "hspace": 1.05}); fig.subplots_adjust(bottom=0.1, top=0.9)
# A raw accuracy by re-exposure, KM start groups + other cohorts
ax = axes[0, 0]; cmap = plt.get_cmap("viridis")
for gidx, g in km.groupby("start_group"):
    mu = g.groupby("retrain")["accuracy"].agg(["mean", "sem", "count"]); mu = mu[mu["count"] >= 3]
    ax.errorbar(mu.index, mu["mean"], yerr=mu["sem"], color=cmap(gidx / 4.5), marker="o", ms=ps.MS - 2, lw=ps.LW_LINE, capsize=3, label=f"KM, started at {sg_label[gidx]} wk (n = {g['Mouse'].nunique()})")
for cname, col, lab in [("Female_aging", "#C0392B", "Female_aging (started 11-30 wk)"), ("young_cohort", "#7F8C8D", "young cohort (started 6-16 wk)")]:
    g = r[r["cohort"] == cname]; mu = g.groupby("retrain")["accuracy"].agg(["mean", "sem", "count"]); mu = mu[mu["count"] >= 3]
    ax.errorbar(mu.index, mu["mean"], yerr=mu["sem"], color=col, marker="s", ms=ps.MS - 2, lw=ps.LW_THIN, ls="--", capsize=3, label=f"{lab}, n = {g['Mouse'].nunique()}")
ax.set_xlabel("re-exposure number"); ax.set_ylabel("P(chose the better side), raw"); ax.set_title("A  Raw accuracy by re-exposure:\n    late starters sit lower at every\n    re-exposure; nobody declines", loc="left", fontsize=TFS)
ax.legend(frameon=False, fontsize=ps.FS_LEGEND - 6, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
# B same mice raw earliest vs latest: young vs old starters
ax = axes[0, 1]
def paired(ax, mice, x0, col, lab):
    d = r[r["Mouse"].isin(mice)]; cnt = d.groupby("Mouse").size(); d = d[d["Mouse"].isin(cnt[cnt >= 3].index)]
    e = d.groupby("Mouse").head(1).set_index("Mouse"); l = d.groupby("Mouse").tail(1).set_index("Mouse")
    for mo in e.index:
        ax.plot([x0, x0 + 1], [e.loc[mo, "accuracy"], l.loc[mo, "accuracy"]], color=col, lw=0.9, alpha=0.45)
    ax.errorbar([x0, x0 + 1], [e["accuracy"].mean(), l["accuracy"].mean()], yerr=[e["accuracy"].sem(), l["accuracy"].sem()], color=col, marker="o", ms=ps.MS + 1, lw=3.2, capsize=4, zorder=5, label=f"{lab} (n = {len(e)}): {e['age_wk'].median():.0f} -> {l['age_wk'].median():.0f} wk")
    return e, l
ey, ly = paired(ax, r.loc[r["start_age"] <= 35, "Mouse"].unique(), 0, "#2E86C1", "started young")
eo, lo = paired(ax, r.loc[r["start_age"] >= 55, "Mouse"].unique(), 2.5, "#C0392B", "started old")
ax.set_xticks([0, 1, 2.5, 3.5]); ax.set_xticklabels(["earliest", "latest", "earliest", "latest"]); ax.set_ylabel("P(chose the better side), raw")
ax.set_title(f"B  Same mice, raw: young starters\n    improve ({(ly['accuracy'] > ey['accuracy']).mean() * 100:.0f}% better at their latest);\n    late starters stay flat", loc="left", fontsize=TFS)
ax.legend(frameon=False, fontsize=ps.FS_LEGEND - 5, loc="upper center", bbox_to_anchor=(0.5, -0.2))
# C between-mouse
ax = axes[0, 2]; mm = r.groupby("Mouse").agg(age=("age_wk", "mean"), acc=("accuracy", "mean"), cohort=("cohort", "first"))
CC = {"Aging_Cohort_KM": "#2C3E50", "Female_aging": "#C0392B", "young_cohort": "#7F8C8D"}
for cname, g in mm.groupby("cohort"):
    ax.scatter(g["age"], g["acc"], color=CC.get(cname, "#BDC3C7"), s=45, alpha=0.8, label=cname.replace("Aging_Cohort_", ""))
rho, p = stats.spearmanr(mm["age"], mm["acc"]); k = np.polyfit(mm["age"], mm["acc"], 1); xs = np.linspace(mm["age"].min(), mm["age"].max(), 10); ax.plot(xs, np.polyval(k, xs), color=ps.DARK, lw=2.5)
ax.set_xlabel("mouse's mean age (weeks)"); ax.set_ylabel("mouse's mean accuracy")
mb = MUN.set_index("measure").loc["accuracy"]
ax.set_title(f"C  Between mice: mean age does not predict\n    mean accuracy (rho = {rho:+.2f}, p = {p:.2f}); the\n    age effect appears only at fixed practice", loc="left", fontsize=TFS); ax.legend(frameon=False, fontsize=ps.FS_LEGEND - 4, loc="lower left")
ax.set_ylim(top=ax.get_ylim()[1] + 0.03); ax.text(0.98, 0.97, f"between-mouse age effect at fixed practice\n(Mundlak): {mb['age_between_expsplit']:+.2f} SD per 10 wk, p = {mb['age_between_expsplit_p']:.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=ps.FS_ANNOT - 4, color=ps.DARK)
# D within-mouse
ax = axes[1, 0]; d = r.copy(); d["acc_w"] = d["accuracy"] - d.groupby("Mouse")["accuracy"].transform("mean")
ax.scatter(d["age_w"] * 10, d["acc_w"], color="#8E44AD", s=18, alpha=0.4); k = np.polyfit(d["age_w"] * 10, d["acc_w"], 1); xs = np.linspace(d["age_w"].min() * 10, d["age_w"].max() * 10, 10)
ax.plot(xs, np.polyval(k, xs), color=ps.DARK, lw=2.5); ax.axhline(0, color=ps.GREY, lw=0.8); ax.axvline(0, color=ps.GREY, lw=0.8)
ax.set_xlabel("age minus the mouse's mean age (weeks)"); ax.set_ylabel("accuracy minus the mouse's mean")
ax.set_title(f"D  Within mice: a slight upward drift\n    ({k[0] * 10 * 100:+.1f} pp per 10 wk); here age and\n    practice are one axis (r = {w_r.median():.2f})", loc="left", fontsize=TFS)
# E/F change vs gap
for ax, m, lab in [(axes[1, 1], "accuracy", "accuracy"), (axes[1, 2], "LR reward weight lag 1", "lag-1 reward weight")]:
    d = allb.sort_values(["Mouse", "age_wk"]).copy(); d["delta"] = d.groupby("Mouse")[m].diff(); d = d[(d["retrain"] >= 1)].dropna(subset=["delta", "gap10"])
    ax.scatter(d["gap10"] * 10, d["delta"], color="#1F618D", s=18, alpha=0.45); rho, p = stats.spearmanr(d["gap10"], d["delta"])
    k = np.polyfit(d["gap10"] * 10, d["delta"], 1); xs = np.linspace(d["gap10"].min() * 10, d["gap10"].max() * 10, 10); ax.plot(xs, np.polyval(k, xs), color=ps.DARK, lw=2.5); ax.axhline(0, color=ps.GREY, lw=0.8)
    ax.set_xlabel("weeks since the previous block"); ax.set_ylabel(f"change in {lab}\nfrom the previous block")
    gp = GAP.set_index("measure").loc[m]
    ax.set_title(f"{'E' if m == 'accuracy' else 'F'}  Longer breaks, smaller gains:\n    {lab} (rho = {rho:.2f}, p = {p:.3f})\n    gap effect p = {gp['gap_p']:.3f}; with cohort p = {gp['gap_with_cohort_p']:.2f}", loc="left", fontsize=TFS)
for a in axes.ravel(): ps.despine(a)
fig.text(0.01, 0.005, f"All values raw (no model adjustment) unless stated. Re-exposure blocks with >= 5 sessions, {len(r)} blocks from {r['Mouse'].nunique()} mice. "
         "Tables: cache/identification_*.csv (Mundlak decomposition, retention-gap models, KM start-group inference, session truncation, attrition).", fontsize=ps.FS_ANNOT - 3, color=ps.GREY, va="bottom")
path = ps.save(fig, FIG / "S3_26_identification.svg"); plt.close(fig); ps.assert_text_is_text(path); log(f"saved {path.name}")
man = {"scripts": [str(HERE / "build_section3_identification.py")], "not_built": [], "notes": "identification of the age effect (H1, H2, H4, H5)",
       "figures": [{"id": "S3_26", "file": str(path), "title": "Where the age effect comes from: raw trajectories, between vs within mice, retention gaps", "size_in": "18 x 11.5",
                    "description": "A: raw accuracy by re-exposure for KM start groups and the other cohorts. B: same mice raw earliest vs latest, young vs old starters. C: between-mouse mean accuracy vs mean age. D: within-mouse deviations (age and practice collinear). E-F: change since previous block vs gap length.",
                    "data_sources": ["cache/individual_block_scores.csv", "cache/sticky_fits_by_block.csv", "cache/trials_classified_marmoset_thresholds.parquet"],
                    "key_numbers": {"within_mouse_r_age_exposure_median": round(float(w_r.median()), 3), "mundlak": MUN.round(3).to_dict("records"), "gap": GAP.round(3).to_dict("records"),
                                    "startgroup_inference": SGI.round(3).to_dict("records"), "truncation": TRU.round(3).to_dict("records"), "attrition": ATT.to_dict("records"), "attrition_note": ATT.attrs["note"]}}]}
(SEC / "manifest_identification.json").write_text(json.dumps(man, indent=1, default=str)); log("manifest written")
