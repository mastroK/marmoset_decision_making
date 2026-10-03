"""Cohort-held-out test of the first-block predictor (S3_28): H6 of PUBLICATION_ASSESSMENT.md.

Train the ridge model (first-exposure block features -> later per-mouse slope) on one cohort and test on the other
(KM -> Female_aging and Female_aging -> KM), for raw, practice-adjusted and logit-scale win-stay slopes and for accuracy.
Outputs: cache/crosscohort_prediction.csv; figures/S3_28_crosscohort_prediction.svg.
"""
from __future__ import annotations
import json, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import matplotlib; matplotlib.use("Agg")  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import poster_style as ps  # noqa: E402
ps.apply()
SEC = HERE / "section3_lifespan"; FIG, CACHE = SEC / "figures", SEC / "cache"
BEH = ["accuracy", "win-stay", "lose-switch", "median ITI (s)", "Bias occupancy (L+R)", "Exploitation occupancy", "LR reward weight lag 1", "sticky-Q κ", "switch rate", "trials per session"]
allb = pd.read_csv(CACHE / "individual_block_scores.csv"); coh = pd.read_csv(CACHE / "sticky_fits_by_block.csv")[["Mouse", "cohort"]].drop_duplicates("Mouse").set_index("Mouse")["cohort"]
b = allb[allb["retrain"] >= 1].copy(); b["age10"] = b["age_wk"] / 10; b["exposure"] = b["retrain"].astype(float)
b["logit win-stay"] = np.log(b["win-stay"].clip(0.5, 0.999) / (1 - b["win-stay"].clip(0.5, 0.999)))
base = allb[allb["retrain"] == 0].set_index("Mouse")
def slopes(m, adjust):
    d = b.dropna(subset=[m, "sex"]).copy(); d["y"] = d[m]
    beta = float(smf.mixedlm("y ~ age10 + exposure + C(sex)", d, groups=d["Mouse"]).fit(reml=True, method=["lbfgs", "powell"]).params["exposure"]) if adjust else 0.0
    d["y_adj"] = d[m] - beta * (d["exposure"] - 1)
    return pd.Series({mo: np.polyfit(g["age10"], g["y_adj"], 1)[0] for mo, g in d.groupby("Mouse") if len(g) >= 3 and g["age10"].nunique() >= 3})
TARGETS = {"win-stay slope (practice-adjusted)": ("win-stay", True), "win-stay slope (raw)": ("win-stay", False), "logit win-stay slope (practice-adjusted)": ("logit win-stay", True),
           "accuracy slope (practice-adjusted)": ("accuracy", True), "accuracy slope (raw)": ("accuracy", False)}
Y = pd.DataFrame({k: slopes(*v) for k, v in TARGETS.items()})
X = base[BEH].copy(); X["age_wk"] = base["age_wk"]; X["sex_M"] = (base["sex"] == "M").astype(float)
mice = X.dropna().index.intersection(Y.index); X, Y = X.loc[mice], Y.loc[mice]; co = coh.reindex(mice)
def r2(y, p): return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
def model(): return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30)))
FEATS = BEH + ["age_wk"]   # sex is constant within KM, so it is left out of the cross-cohort models
rows, preds = [], {}
for tgt in Y.columns:
    for tr, te in [("Aging_Cohort_KM", "Female_aging"), ("Female_aging", "Aging_Cohort_KM")]:
        itr, ite = co.index[co == tr], co.index[co == te]
        mdl = model().fit(X.loc[itr, FEATS].to_numpy(), Y.loc[itr, tgt].to_numpy()); p = mdl.predict(X.loc[ite, FEATS].to_numpy()); y = Y.loc[ite, tgt].to_numpy()
        rho, pr = stats.spearmanr(p, y); rows.append({"target": tgt, "train": tr, "test": te, "n_train": len(itr), "n_test": len(ite), "heldout_R2": r2(y, p), "spearman": rho, "spearman_p": pr}); preds[(tgt, tr)] = (p, y)
    # pooled leave-one-mouse-out for reference
    pred = np.zeros(len(mice)); Xa = X[FEATS + ["sex_M"]].to_numpy(); ya = Y[tgt].to_numpy()
    for a, c_ in LeaveOneOut().split(Xa):
        pred[c_] = model().fit(Xa[a], ya[a]).predict(Xa[c_])
    rho, pr = stats.spearmanr(pred, ya); rows.append({"target": tgt, "train": "pooled (leave-one-mouse-out)", "test": "pooled", "n_train": len(mice) - 1, "n_test": len(mice), "heldout_R2": r2(ya, pred), "spearman": rho, "spearman_p": pr})
R = pd.DataFrame(rows); R.to_csv(CACHE / "crosscohort_prediction.csv", index=False)
pd.set_option("display.width", 220); print(R.round(3).to_string(index=False))

TFS = ps.FS_LEGEND + 1
fig, axes = plt.subplots(1, 3, figsize=(18, 6.5), gridspec_kw={"wspace": 0.4}); fig.subplots_adjust(bottom=0.2, top=0.78)
tgt = "win-stay slope (practice-adjusted)"
for ax, (tr, te), letter in zip(axes[:2], [("Aging_Cohort_KM", "Female_aging"), ("Female_aging", "Aging_Cohort_KM")], "AB"):
    p, y = preds[(tgt, tr)]; rr = R[(R["target"] == tgt) & (R["train"] == tr)].iloc[0]
    ax.scatter(p, y, color="#8E44AD", s=60, alpha=0.85); lim = [min(p.min(), y.min()) * 1.1, max(p.max(), y.max()) * 1.1]; ax.plot(lim, lim, color=ps.GREY, ls="--", lw=1)
    ax.set_xlabel("predicted from the first block"); ax.set_ylabel("actual later win-stay slope\n(per 10 wk, practice-adjusted)")
    ax.set_title(f"{letter}  Train on {tr.replace('Aging_Cohort_', '')} (n = {int(rr['n_train'])}),\n    test on {te.replace('Aging_Cohort_', '')} (n = {int(rr['n_test'])}):\n    R² = {rr['heldout_R2']:.2f}, rho = {rr['spearman']:.2f}, p = {rr['spearman_p']:.3f}", loc="left", fontsize=TFS)
ax = axes[2]; sub = R[R["train"] != "pooled (leave-one-mouse-out)"]; tg = list(TARGETS); yy = np.arange(len(tg))[::-1]
for i, (tr, col, dy) in enumerate([("Aging_Cohort_KM", "#2C3E50", 0.18), ("Female_aging", "#C0392B", -0.18)]):
    s = sub[sub["train"] == tr].set_index("target").reindex(tg); ax.barh(yy + dy, s["heldout_R2"].clip(lower=-1), 0.36, color=col, label=f"train {tr.replace('Aging_Cohort_', '')}, test the other")
pl = R[R["train"] == "pooled (leave-one-mouse-out)"].set_index("target").reindex(tg); ax.plot(pl["heldout_R2"], yy, "o", color="#8E44AD", ms=ps.MS, label="pooled leave-one-mouse-out")
ax.axvline(0, color=ps.DARK, lw=1); ax.set_yticks(yy); ax.set_yticklabels([t.replace(" (practice-adjusted)", "\n(practice-adj.)").replace(" (raw)", "\n(raw)") for t in tg], fontsize=ps.FS_TICK - 3); ax.set_xlabel("held-out R² (clipped at -1)")
ax.set_title("C  Across cohorts the predictor\n    weakens: pooled vs cross-cohort R²", loc="left", fontsize=TFS); ax.legend(frameon=False, fontsize=ps.FS_LEGEND - 4, loc="upper center", bbox_to_anchor=(0.5, -0.25))
for a in axes.ravel(): ps.despine(a)
path = ps.save(fig, FIG / "S3_28_crosscohort_prediction.svg"); plt.close(fig); ps.assert_text_is_text(path); print("saved", path.name)
man = {"scripts": [str(HERE / "build_section3_crosscohort_prediction.py")], "not_built": [], "notes": "cohort-held-out test of the first-block predictor (H6)",
       "figures": [{"id": "S3_28", "file": str(path), "title": "Does the first-block predictor transfer across cohorts?", "size_in": "18 x 6.5",
                    "description": "A-B: ridge model trained on one cohort, tested on the other, for the practice-adjusted win-stay slope. C: held-out R2 for all targets, cross-cohort vs pooled leave-one-mouse-out.",
                    "data_sources": ["cache/individual_block_scores.csv", "cache/sticky_fits_by_block.csv"], "key_numbers": {"results": R.round(3).to_dict("records")}}]}
(SEC / "manifest_crosscohort.json").write_text(json.dumps(man, indent=1)); print("manifest written")
