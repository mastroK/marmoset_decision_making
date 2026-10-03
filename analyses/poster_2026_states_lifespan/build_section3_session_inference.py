"""Session-level per-mouse inference (S3_22).

Per-mouse age slopes from SESSION scores (not block means), on practice-adjusted values, for mice with >= 3
re-exposure blocks.  Uncertainty per mouse from (a) a block-cluster bootstrap (resample blocks with replacement,
keep their sessions), (b) a stratified session bootstrap within blocks (session noise only), (c) cluster-robust OLS.
Compared with the exact block-permutation test of build_section3_individual_deep.py on the mice both cover.
Outputs: cache/session_inference_per_mouse.csv, _counts.csv, _agreement.csv; figures/S3_22_session_inference.svg.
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
RNG = np.random.default_rng(11); N_BOOT = 2000; MIN_TRIALS, MIN_BLOCKS = 50, 3
T0 = time.time()
def log(m): print(f"[{time.time() - T0:6.1f}s] {m}", flush=True)
MEAS = ["accuracy", "win-stay", "lose-switch", "median ITI (s)", "Bias occupancy (L+R)", "reward rate"]
SHORT = {"accuracy": "accuracy", "win-stay": "win-stay", "lose-switch": "lose-switch", "median ITI (s)": "median ITI", "Bias occupancy (L+R)": "Bias occupancy", "reward rate": "reward rate"}

blocks = pd.read_csv(CACHE / "individual_block_scores.csv"); b = blocks[blocks["retrain"] >= 1]
cols = ["Mouse", "Session ID", "Date", "age_wk", "sex", "retrain", "Trial", "Decision", "Reward", "Target", "0_ITI", "Behavioral_State"]
t = pd.read_parquet(CACHE / "trials_classified_marmoset_thresholds.parquet", columns=cols)
t = t[t["retrain"] >= 1].merge(b[["Mouse", "retrain"]], on=["Mouse", "retrain"]).sort_values(["Mouse", "retrain", "Date", "Session ID", "Trial"]).reset_index(drop=True)
c = t["Decision"].to_numpy(float); r = t["Reward"].to_numpy(float); sess = t["Session ID"].to_numpy()
def prev(a, lag=1):
    out = np.roll(a, lag).astype(float); out[np.roll(sess, lag) != sess] = np.nan; return out
c1, r1 = prev(c), prev(r); stay = np.where(np.isnan(c1), np.nan, (c == c1).astype(float))
t["acc"] = (c == t["Target"].to_numpy(float)).astype(float); t["win_stay"] = np.where(r1 == 1, stay, np.nan); t["lose_switch"] = np.where(r1 == 0, 1 - stay, np.nan)
t["iti"] = t["0_ITI"].where(t["0_ITI"] <= 60); t["bias"] = t["Behavioral_State"].isin(["Left Bias", "Right Bias"]).astype(float); t.loc[t["Behavioral_State"] == "Unknown", "bias"] = np.nan
S = t.groupby(["Mouse", "retrain", "Session ID"], sort=False).agg(age_wk=("age_wk", "mean"), sex=("sex", "first"), n=("Trial", "size"), **{
    "accuracy": ("acc", "mean"), "win-stay": ("win_stay", "mean"), "lose-switch": ("lose_switch", "mean"), "median ITI (s)": ("iti", "median"),
    "Bias occupancy (L+R)": ("bias", "mean"), "reward rate": ("Reward", "mean")}).reset_index()
S = S[S["n"] >= MIN_TRIALS].copy(); S["age10"] = S["age_wk"] / 10; S["exposure"] = S["retrain"].astype(float)
log(f"{len(S)} sessions, {S['Mouse'].nunique()} mice")
BETA = {}
for m in MEAS:
    d = S.dropna(subset=[m]).copy(); d["y"] = d[m]
    res = smf.mixedlm("y ~ age10 + exposure + C(sex)", d, groups=d["Mouse"]).fit(reml=True, method=["lbfgs", "powell"])
    BETA[m] = float(res.params["exposure"]); S[f"{m}_adj"] = S[m] - BETA[m] * (S["exposure"] - 1)
log("session-level exposure effects: " + ", ".join(f"{m} {v:+.4f}" for m, v in BETA.items()))

def slope(x, y):
    xm = x.mean(); den = ((x - xm) ** 2).sum()
    return np.nan if den == 0 else float(((x - xm) * (y - y.mean())).sum() / den)
rows = []
for m in MEAS:
    for mouse, g in S.dropna(subset=[f"{m}_adj"]).groupby("Mouse"):
        blks = g["retrain"].unique()
        if len(blks) < MIN_BLOCKS:
            continue
        x, y, bl = g["age10"].to_numpy(), g[f"{m}_adj"].to_numpy(), g["retrain"].to_numpy()
        groups = [np.flatnonzero(bl == k) for k in blks]; s0 = slope(x, y)
        cl = np.array([slope(x[idx], y[idx]) for idx in (np.concatenate([groups[p] for p in RNG.integers(0, len(blks), len(blks))]) for _ in range(N_BOOT))])
        cl = cl[~np.isnan(cl)]
        ss = np.array([slope(x[idx], y[idx]) for idx in (np.concatenate([RNG.choice(gi, len(gi)) for gi in groups]) for _ in range(N_BOOT))])
        ols = sm.OLS(y, sm.add_constant(x)).fit(cov_type="cluster", cov_kwds={"groups": bl})
        rows.append({"measure": m, "Mouse": mouse, "sex": g["sex"].iloc[0], "n_blocks": len(blks), "n_sessions": len(g), "slope_per10wk": s0,
                     "cl_lo": np.percentile(cl, 2.5), "cl_hi": np.percentile(cl, 97.5), "p_cluster_boot": 2 * min((cl <= 0).mean(), (cl >= 0).mean()), "n_cluster_boot_valid": len(cl),
                     "sess_lo": np.percentile(ss, 2.5), "sess_hi": np.percentile(ss, 97.5), "p_session_boot": 2 * min((ss <= 0).mean(), (ss >= 0).mean()),
                     "p_cluster_robust": float(ols.pvalues[1])})
P = pd.DataFrame(rows); P.to_csv(CACHE / "session_inference_per_mouse.csv", index=False); log(f"per-mouse table: {P['Mouse'].nunique()} mice")
def classify(p, s): return np.select([(p < 0.05) & (s < 0), (p < 0.05) & (s > 0)], ["decline", "increase"], "flat")
for tag, col in [("cluster_boot", "p_cluster_boot"), ("session_boot", "p_session_boot"), ("cluster_robust", "p_cluster_robust")]:
    P[f"class_{tag}"] = classify(P[col], P["slope_per10wk"])
ex = pd.read_csv(CACHE / "individual_deep_B_per_mouse_slopes.csv"); ex["class_exact_perm"] = classify(ex["perm_p"], ex["slope_adj_per10wk"])
cnt_rows = []
for m in MEAS:
    pm = P[P["measure"] == m]; em = ex[ex["measure"] == m]
    for tag, src, col in [("exact block permutation (>= 4 blocks)", em, "class_exact_perm"), ("block-cluster bootstrap (>= 3 blocks)", pm, "class_cluster_boot"),
                          ("session bootstrap within blocks (>= 3 blocks)", pm, "class_session_boot"), ("cluster-robust OLS (>= 3 blocks)", pm, "class_cluster_robust")]:
        if len(src) == 0:
            continue
        vc = src[col].value_counts(); cnt_rows.append({"measure": m, "method": tag, "n_mice": len(src), "decline": int(vc.get("decline", 0)), "increase": int(vc.get("increase", 0)), "flat": int(vc.get("flat", 0))})
CNT = pd.DataFrame(cnt_rows); CNT.to_csv(CACHE / "session_inference_counts.csv", index=False)
agree = []
for m in MEAS:
    mm = P[P["measure"] == m].merge(ex[ex["measure"] == m][["Mouse", "slope_adj_per10wk", "class_exact_perm"]], on="Mouse")
    if len(mm) < 10:
        continue
    rho = stats.spearmanr(mm["slope_per10wk"], mm["slope_adj_per10wk"])[0]
    agree.append({"measure": m, "n_common": len(mm), "rho_session_vs_block_slope": rho, "pct_same_class_cluster_boot": 100 * (mm["class_cluster_boot"] == mm["class_exact_perm"]).mean(),
                  "pct_same_class_session_boot": 100 * (mm["class_session_boot"] == mm["class_exact_perm"]).mean()})
AG = pd.DataFrame(agree); AG.to_csv(CACHE / "session_inference_agreement.csv", index=False)
pd.set_option("display.width", 220); print(CNT.to_string(index=False)); print(AG.round(2).to_string(index=False))

# ------------------------------------------------------------------ figure
CC = {"decline": "#C0392B", "increase": "#2980B9", "flat": "#BDC3C7"}; TFS = ps.FS_LEGEND + 1
fig, axes = plt.subplots(2, 2, figsize=(16, 12.5), gridspec_kw={"wspace": 0.4, "hspace": 0.75}); fig.subplots_adjust(bottom=0.16, top=0.9)
def forest(ax, m):
    pm = P[P["measure"] == m].sort_values("slope_per10wk").reset_index(drop=True); yy = np.arange(len(pm))
    col = pm["class_cluster_boot"].map(CC)
    lim = 2.5 * max(abs(pm["slope_per10wk"].min()), abs(pm["slope_per10wk"].max()))
    ax.hlines(yy, pm["cl_lo"].clip(-lim, lim), pm["cl_hi"].clip(-lim, lim), color=col, lw=1.6, alpha=0.9); ax.scatter(pm["slope_per10wk"], yy, color=col, s=28, zorder=3)
    clipped = int(((pm["cl_lo"] < -lim) | (pm["cl_hi"] > lim)).sum()); ax.set_xlim(-lim, lim)
    ax.axvline(0, color=ps.DARK, lw=1); ax.set_yticks([]); ax.set_ylabel(f"{len(pm)} mice, sorted by slope"); ax.set_xlabel(f"{m}: change per 10 wk (practice removed)")
    if clipped:
        ax.text(0.98, 0.02, f"{clipped} CI{'s' if clipped > 1 else ''} clipped", transform=ax.transAxes, ha="right", fontsize=ps.FS_ANNOT - 3, color=ps.GREY)
    nd, ni = (pm["class_cluster_boot"] == "decline").sum(), (pm["class_cluster_boot"] == "increase").sum(); return nd, ni, len(pm)
nd, ni, n = forest(axes[0, 0], "win-stay")
axes[0, 0].set_title(f"A  Each mouse's win-stay slope from its\n    sessions, with a block-bootstrap 95% CI:\n    {nd} of {n} decline, {ni} increase", loc="left", fontsize=TFS)
nd, ni, n = forest(axes[0, 1], "accuracy")
axes[0, 1].set_title(f"B  Same for accuracy:\n    {nd} of {n} decline, {ni} increase", loc="left", fontsize=TFS)
axes[0, 1].legend(handles=[Line2D([], [], marker="o", color=CC[k], ls="-", label=l) for k, l in [("decline", "CI below zero"), ("increase", "CI above zero"), ("flat", "CI includes zero")]],
                  frameon=False, fontsize=ps.FS_LEGEND - 2, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3)
ax = axes[1, 0]; methods = CNT["method"].unique(); yy = np.arange(len(MEAS))[::-1]; h = 0.8 / len(methods)
MC = ["#2C3E50", "#8E44AD", "#E67E22", "#7F8C8D"]
for i, meth in enumerate(methods):
    sub = CNT[CNT["method"] == meth].set_index("measure").reindex(MEAS)
    ax.barh(yy + 0.4 - h * (i + 0.5), sub["decline"] + sub["increase"], h, color=MC[i], label=meth)
ax.axvline(0.05 * 62, color=ps.DARK, ls=":", lw=2, label="expected by chance (5%)")
ax.set_yticks(yy); ax.set_yticklabels([SHORT[m] for m in MEAS]); ax.set_xlabel("mice with a significant change (either direction)")
ax.set_title("C  Sessions add no testable mice (64 vs 62);\n    the block bootstrap is stricter than the exact\n    test, the session-only methods too lenient", loc="left", fontsize=TFS)
ax.legend(frameon=False, fontsize=ps.FS_LEGEND - 4, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
ax = axes[1, 1]; m = "win-stay"; mm = P[P["measure"] == m].merge(ex[ex["measure"] == m][["Mouse", "slope_adj_per10wk", "class_exact_perm"]], on="Mouse")
ax.scatter(mm["slope_adj_per10wk"], mm["slope_per10wk"], c=mm["class_cluster_boot"].map(CC), s=50, edgecolor=ps.DARK, lw=0.5)
lim = [min(mm["slope_adj_per10wk"].min(), mm["slope_per10wk"].min()) * 1.1, max(mm["slope_adj_per10wk"].max(), mm["slope_per10wk"].max()) * 1.1]
ax.plot(lim, lim, color=ps.GREY, lw=1, ls="--"); ax.axhline(0, color=ps.GREY, lw=0.8); ax.axvline(0, color=ps.GREY, lw=0.8)
ag = AG.set_index("measure").loc[m]
ax.set_xlabel("slope from block means (exact permutation analysis)"); ax.set_ylabel("slope from sessions (this analysis)")
ax.set_title(f"D  Session-level and block-level slopes agree\n    (win-stay, rho = {ag['rho_session_vs_block_slope']:.2f}; same verdict in\n    {ag['pct_same_class_cluster_boot']:.0f}% of {int(ag['n_common'])} mice)", loc="left", fontsize=TFS)
for a in axes.ravel(): ps.despine(a)
fig.text(0.01, 0.01, f"Sessions with >= {MIN_TRIALS} trials in re-exposure blocks; practice removed = session-level population re-exposure effect subtracted. Bootstraps: {N_BOOT} resamples; "
         "block-cluster bootstrap resamples whole blocks, so with 3 blocks its CI is coarse.", fontsize=ps.FS_ANNOT - 3, color=ps.GREY)
path = ps.save(fig, FIG / "S3_22_session_inference.svg"); plt.close(fig); ps.assert_text_is_text(path); log(f"saved {path.name}")
man = {"scripts": [str(HERE / "build_section3_session_inference.py")], "not_built": [], "notes": "session-level per-mouse inference",
       "figures": [{"id": "S3_22", "file": str(path), "title": "Per-mouse age slopes from sessions, with bootstrap confidence intervals", "size_in": "16 x 12",
                    "description": "A-B: one row per mouse, slope of practice-adjusted win-stay / accuracy across its sessions vs age, block-cluster bootstrap 95% CI. C: mice significant by method. D: agreement with the block-level exact permutation analysis.",
                    "data_sources": ["cache/trials_classified_marmoset_thresholds.parquet", "cache/individual_block_scores.csv", "cache/individual_deep_B_per_mouse_slopes.csv"],
                    "key_numbers": {"counts": CNT.to_dict("records"), "agreement": AG.round(3).to_dict("records"), "session_exposure_effects_raw": {k: round(v, 5) for k, v in BETA.items()}}}]}
(SEC / "manifest_session_inference.json").write_text(json.dumps(man, indent=1)); log("manifest written")
