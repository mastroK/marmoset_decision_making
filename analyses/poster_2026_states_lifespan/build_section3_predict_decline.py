"""Out-of-sample prediction of individual aging slopes from the FIRST block (S3_24).

Can we tell from a mouse's first exposure (median age at first block in the table) who will decline?  Targets:
per-mouse practice-adjusted age slopes over later blocks (mice with >= 3 re-exposure blocks).  Features: the
first-exposure block's behaviour, plus confounds (age at first exposure, sex, cohort).  Leave-one-out ridge
regression (inner RidgeCV picks the penalty on the training fold); held-out R2 and Spearman; permutation p for the
main targets.  Also: leave-one-out logistic classification of 'significant win-stay decliner' (exact permutation
class from build_section3_individual_deep.py), AUC.
Outputs: cache/predict_decline_*.csv, figures/S3_24_predict_decline.svg, manifest_predict.json.
"""
from __future__ import annotations
import json, sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import roc_auc_score, roc_curve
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
RNG = np.random.default_rng(3); N_PERM = 200
T0 = time.time()
def log(m): print(f"[{time.time() - T0:6.1f}s] {m}", flush=True)
TARGETS = ["win-stay", "accuracy", "LR reward weight lag 1", "median ITI (s)", "Bias occupancy (L+R)", "Exploitation occupancy"]
BEH = ["accuracy", "win-stay", "lose-switch", "median ITI (s)", "Bias occupancy (L+R)", "Exploitation occupancy", "LR reward weight lag 1", "sticky-Q κ", "switch rate", "trials per session"]
SHORT = {"accuracy": "accuracy", "win-stay": "win-stay", "lose-switch": "lose-switch", "median ITI (s)": "median ITI", "Bias occupancy (L+R)": "Bias occupancy", "Exploitation occupancy": "Exploitation occ.",
         "LR reward weight lag 1": "reward wt lag 1", "sticky-Q κ": "sticky-Q κ", "switch rate": "switch rate", "trials per session": "trials / session", "age_wk": "age at 1st exposure", "sex_M": "male"}
allb = pd.read_csv(CACHE / "individual_block_scores.csv"); b = allb[allb["retrain"] >= 1].copy(); b["age10"] = b["age_wk"] / 10; b["exposure"] = b["retrain"].astype(float)
cohort = pd.read_csv(CACHE / "sticky_fits_by_block.csv")[["Mouse", "cohort"]].drop_duplicates("Mouse").set_index("Mouse")["cohort"]
base = allb[allb["retrain"] == 0].set_index("Mouse")
def slopes_for(m):
    d = b.dropna(subset=[m, "sex"]).copy(); d["y"] = d[m]
    beta = float(smf.mixedlm("y ~ age10 + exposure + C(sex)", d, groups=d["Mouse"]).fit(reml=True, method=["lbfgs", "powell"]).params["exposure"])
    d["y_adj"] = d[m] - beta * (d["exposure"] - 1)
    return pd.Series({mo: np.polyfit(g["age10"], g["y_adj"], 1)[0] for mo, g in d.groupby("Mouse") if len(g) >= 3 and g["age10"].nunique() >= 3})
Y = pd.DataFrame({m: slopes_for(m) for m in TARGETS}); log(f"slopes for {len(Y)} mice")
X = base[BEH].copy(); X["age_wk"] = base["age_wk"]; X["sex_M"] = (base["sex"] == "M").astype(float)
coh = pd.get_dummies(cohort.reindex(X.index), prefix="cohort", dtype=float); X = X.join(coh)
COHORT_COLS = list(coh.columns); CONF = ["age_wk", "sex_M"] + COHORT_COLS
SETS = {"confounds only (age at 1st exposure, sex, cohort)": CONF, "first-block behaviour only": BEH, "behaviour + confounds": BEH + CONF}
mice = X.dropna(subset=BEH).index.intersection(Y.index); X = X.loc[mice]; Y = Y.loc[mice]; log(f"{len(mice)} mice with a first block and >= 3 later blocks")

def loo_predict(Xm, y):
    pred = np.zeros(len(y))
    for tr, te in LeaveOneOut().split(Xm):
        mdl = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30))).fit(Xm[tr], y[tr]); pred[te] = mdl.predict(Xm[te])
    return pred
def r2(y, p): return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
rows, preds = [], {}
for tgt in TARGETS:
    y = Y[tgt].to_numpy()
    for name, cols in SETS.items():
        p = loo_predict(X[cols].to_numpy(), y); rho, prho = stats.spearmanr(p, y)
        rows.append({"target_slope": tgt, "features": name, "n_mice": len(y), "heldout_R2": r2(y, p), "spearman": rho, "spearman_p": prho}); preds[(tgt, name)] = p
R = pd.DataFrame(rows); log("LOO done")
MAIN = "behaviour + confounds"
for tgt in ["win-stay", "accuracy", "LR reward weight lag 1"]:
    y = Y[tgt].to_numpy(); obs = R[(R["target_slope"] == tgt) & (R["features"] == MAIN)]["heldout_R2"].iloc[0]
    null = np.array([r2(yp, loo_predict(X[SETS[MAIN]].to_numpy(), yp)) for yp in (RNG.permutation(y) for _ in range(N_PERM))])
    R.loc[(R["target_slope"] == tgt) & (R["features"] == MAIN), "perm_p_R2"] = (null >= obs).mean()
    log(f"perm {tgt}: R2 {obs:.3f}, null 95th pct {np.percentile(null, 95):.3f}, p = {(null >= obs).mean():.3f}")
R.to_csv(CACHE / "predict_decline_heldout.csv", index=False)
full = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30))).fit(X[SETS[MAIN]].to_numpy(), Y["win-stay"].to_numpy())
coef = pd.Series(full[-1].coef_, index=SETS[MAIN]).sort_values(); coef.to_csv(CACHE / "predict_decline_coefficients_winstay.csv")
# classification: significant win-stay decliner (exact permutation, mice with >= 4 blocks)
ex = pd.read_csv(CACHE / "individual_deep_B_per_mouse_slopes.csv"); ex = ex[ex["measure"] == "win-stay"].set_index("Mouse")
cls = ((ex["perm_p"] < 0.05) & (ex["slope_adj_per10wk"] < 0)).astype(int); cm = cls.index.intersection(X.index); cls = cls.loc[cm]
roc = {}
for name in ["confounds only (age at 1st exposure, sex, cohort)", MAIN]:
    Xc = X.loc[cm, SETS[name]].to_numpy(); yc = cls.to_numpy(); prob = np.zeros(len(yc))
    for tr, te in LeaveOneOut().split(Xc):
        prob[te] = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(Xc[tr], yc[tr]).predict_proba(Xc[te])[:, 1]
    fpr, tpr, _ = roc_curve(yc, prob); roc[name] = (fpr, tpr, roc_auc_score(yc, prob), prob)
pd.DataFrame({"features": list(roc), "AUC_loo": [v[2] for v in roc.values()], "n_mice": len(cm), "n_decliners": int(cls.sum())}).to_csv(CACHE / "predict_decline_classification.csv", index=False)
pd.set_option("display.width", 220); print(R.round(3).to_string(index=False)); print("AUC:", {k: round(v[2], 3) for k, v in roc.items()})

# ------------------------------------------------------------------ figure
TFS = ps.FS_LEGEND + 1
fig, axes = plt.subplots(2, 2, figsize=(16, 12.5), gridspec_kw={"wspace": 0.45, "hspace": 0.7}); fig.subplots_adjust(bottom=0.12, top=0.9)
ax = axes[0, 0]; tgt = "win-stay"; y = Y[tgt].to_numpy(); p = preds[(tgt, MAIN)]; rr = R[(R["target_slope"] == tgt) & (R["features"] == MAIN)].iloc[0]
sx = base.loc[mice, "sex"]
for s_ in ["M", "F"]:
    k = (sx == s_).to_numpy(); ax.scatter(p[k], y[k], color=ps.SEX_COLORS[s_], s=60, alpha=0.85, label={"M": "Male", "F": "Female"}[s_])
lim = [min(p.min(), y.min()) * 1.1, max(p.max(), y.max()) * 1.1]; ax.plot(lim, lim, color=ps.GREY, ls="--", lw=1)
ax.set_xlabel("predicted from the first block\n(held out)"); ax.set_ylabel("actual later win-stay slope\n(per 10 wk)")
ax.set_title(f"A  Predicting each mouse's later win-stay\n    decline from its first block: held-out\n    R² = {rr['heldout_R2']:.2f}, rho = {rr['spearman']:.2f}, perm p = {rr['perm_p_R2']:.3f}", loc="left", fontsize=TFS)
ax.legend(frameon=False, fontsize=ps.FS_LEGEND - 2, loc="upper left")
ax = axes[0, 1]; yy = np.arange(len(TARGETS))[::-1]; h = 0.26; SC = ["#BDC3C7", "#8E44AD", "#2C3E50"]
for i, (name, col) in enumerate(zip(SETS, SC)):
    sub = R[R["features"] == name].set_index("target_slope").reindex(TARGETS)
    ax.barh(yy + h * (1 - i), sub["heldout_R2"].clip(lower=-0.3), h, color=col, label=name.split(" (")[0])
ax.axvline(0, color=ps.DARK, lw=1); ax.set_yticks(yy); ax.set_yticklabels([SHORT[m] for m in TARGETS]); ax.set_xlabel("held-out R² (leave-one-out)")
ax.set_title("B  How much of each later slope is\n    predictable from the first block", loc="left", fontsize=TFS); ax.legend(frameon=False, fontsize=ps.FS_LEGEND - 3, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
ax = axes[1, 0]; yy = np.arange(len(coef))
ax.barh(yy, coef.values, color=np.where(coef.values < 0, "#C0392B", "#2980B9"))
ax.axvline(0, color=ps.DARK, lw=1); ax.set_yticks(yy); ax.set_yticklabels([SHORT.get(c, c.replace("cohort_", "cohort: ")) for c in coef.index]); ax.set_xlabel("standardized weight on the later win-stay slope")
ax.set_title("C  What in the first block predicts a\n    faster win-stay decline (negative = decline)", loc="left", fontsize=TFS)
ax = axes[1, 1]
for (name, (fpr, tpr, auc, _)), col in zip(roc.items(), ["#BDC3C7", "#2C3E50"]):
    ax.plot(fpr, tpr, color=col, lw=ps.LW_LINE, label=f"{name.split(' (')[0]}: AUC = {auc:.2f}")
ax.plot([0, 1], [0, 1], color=ps.GREY, ls="--", lw=1); ax.set_xlabel("false-positive rate"); ax.set_ylabel("true-positive rate")
ax.set_title(f"D  Picking out the {int(cls.sum())} significant win-stay\n    decliners among {len(cm)} mice from their first block", loc="left", fontsize=TFS); ax.legend(frameon=False, fontsize=ps.FS_LEGEND - 3, loc="lower right")
for a in axes.ravel(): ps.despine(a)
fig.text(0.01, 0.01, f"Leave-one-out ridge regression (penalty chosen inside each training fold) on {len(mice)} mice with a first-exposure block and >= 3 later re-exposure blocks; targets are practice-adjusted per-mouse age slopes. "
         f"Permutation p: {N_PERM} shuffles of the target.", fontsize=ps.FS_ANNOT - 3, color=ps.GREY)
path = ps.save(fig, FIG / "S3_24_predict_decline.svg"); plt.close(fig); ps.assert_text_is_text(path); log(f"saved {path.name}")
man = {"scripts": [str(HERE / "build_section3_predict_decline.py")], "not_built": [], "notes": "out-of-sample prediction of individual slopes from the first block",
       "figures": [{"id": "S3_24", "file": str(path), "title": "Can the first block predict who will decline?", "size_in": "16 x 12.5",
                    "description": "A: held-out predictions vs actual later win-stay slope. B: held-out R2 per target for confounds-only, behaviour-only and combined features. C: standardized ridge weights for the win-stay slope. D: ROC for classifying significant win-stay decliners.",
                    "data_sources": ["cache/individual_block_scores.csv", "cache/individual_deep_B_per_mouse_slopes.csv", "cache/sticky_fits_by_block.csv"],
                    "key_numbers": {"heldout": R.round(3).to_dict("records"), "auc": {k: round(v[2], 3) for k, v in roc.items()}, "coef_winstay": coef.round(4).to_dict()}}]}
(SEC / "manifest_predict.json").write_text(json.dumps(man, indent=1)); log("manifest written")
