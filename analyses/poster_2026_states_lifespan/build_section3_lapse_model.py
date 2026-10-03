"""Trial-level choice model with a lapse term, per block (S3_27): H3 of PUBLICATION_ASSESSMENT.md.

P(right) = eps/2 + (1 - eps) * sigmoid(b0 + sum_k b_k r c + c_k c)  for lags 1..5, fitted per block by maximum
likelihood (analytic gradient, L-BFGS-B).  Separates decision noise / lapses (eps) from outcome sensitivity (b_1) and
perseveration (c_1).  Also puts win-stay on the logit scale (ceiling check) and repeats the level-vs-slope test there.
Outputs: cache/lapse_model_blocks.csv, lapse_model_models.csv, lapse_model_logit_winstay.csv; figures/S3_27_lapse_model.svg.
"""
from __future__ import annotations
import json, sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import matplotlib; matplotlib.use("Agg")  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import poster_style as ps  # noqa: E402
ps.apply()
SEC = HERE / "section3_lifespan"; FIG, CACHE = SEC / "figures", SEC / "cache"
K = 5; T0 = time.time()
def log(m): print(f"[{time.time() - T0:6.1f}s] {m}", flush=True)
allb = pd.read_csv(CACHE / "individual_block_scores.csv"); coh = pd.read_csv(CACHE / "sticky_fits_by_block.csv")[["Mouse", "cohort"]].drop_duplicates("Mouse")
allb = allb.merge(coh, on="Mouse", how="left"); b = allb[allb["retrain"] >= 1].copy(); b["age10"] = b["age_wk"] / 10; b["exposure"] = b["retrain"].astype(float)
cols = ["Mouse", "Session ID", "Date", "retrain", "Trial", "Decision", "Reward"]
t = pd.read_parquet(CACHE / "trials_classified_marmoset_thresholds.parquet", columns=cols)
t = t[t["retrain"] >= 1].merge(b[["Mouse", "retrain"]], on=["Mouse", "retrain"]).sort_values(["Mouse", "retrain", "Date", "Session ID", "Trial"]).reset_index(drop=True)

def design(df):
    cc = df["Decision"].to_numpy(float) * 2 - 1; rr = df["Reward"].to_numpy(float); ss = df["Session ID"].to_numpy(); feats = []
    for lag in range(1, K + 1):
        cl, rl, ok = np.roll(cc, lag), np.roll(rr, lag), np.roll(ss, lag) == ss; cl[~ok] = np.nan; rl[~ok] = np.nan; feats += [rl * cl, cl]
    X = np.column_stack(feats); y = df["Decision"].to_numpy(float); m = ~np.isnan(X).any(axis=1)
    return np.column_stack([np.ones(m.sum()), X[m]]), y[m]
def sig(x): return 1 / (1 + np.exp(-x))
def fit_lapse(X, y):
    lr = LogisticRegression(C=100.0, max_iter=2000).fit(X[:, 1:], y); th0 = np.concatenate([lr.intercept_, lr.coef_[0], [-3.0]])
    def nll_grad(th):
        beta, a = th[:-1], th[-1]; eps = 0.5 * sig(a); s = sig(X @ beta); p = np.clip(eps / 2 + (1 - eps) * s, 1e-9, 1 - 1e-9)
        dLdp = y / p - (1 - y) / (1 - p); g_beta = -X.T @ (dLdp * (1 - eps) * s * (1 - s)); g_a = -np.sum(dLdp * (0.5 - s)) * 0.5 * sig(a) * (1 - sig(a))
        return -np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)), np.concatenate([g_beta, [g_a]])
    res = minimize(nll_grad, th0, jac=True, method="L-BFGS-B", options={"maxiter": 500})
    nll0 = -np.sum(y * np.log(np.clip(sig(X @ th0[:-1]), 1e-9, 1 - 1e-9)) + (1 - y) * np.log(np.clip(1 - sig(X @ th0[:-1]), 1e-9, 1 - 1e-9)))
    return res.x, res.fun, nll0, th0[:-1], len(y)
rows = []
for (mo, rt), g in t.groupby(["Mouse", "retrain"]):
    X, y = design(g); th, nll, nll0, th_nolapse, n = fit_lapse(X, y)
    rows.append({"Mouse": mo, "retrain": rt, "n_trials": n, "lapse": 0.5 * sig(th[-1]), "b0_lapse": th[0], "reward weight lag 1 (lapse model)": th[1], "choice weight lag 1 (lapse model)": th[2],
                 "reward weight lag 1 (no lapse)": th_nolapse[1], "choice weight lag 1 (no lapse)": th_nolapse[2], "delta_nll_lapse": nll0 - nll, **{f"rw{k}_lapse": th[2 * k - 1] for k in range(1, K + 1)}, **{f"rw{k}_nolapse": th_nolapse[2 * k - 1] for k in range(1, K + 1)}})
L = pd.DataFrame(rows); log(f"fitted {len(L)} blocks; median lapse {L['lapse'].median():.3f} (IQR {L['lapse'].quantile(.25):.3f}-{L['lapse'].quantile(.75):.3f}); lapse improves fit (dNLL > 2) in {(L['delta_nll_lapse'] > 2).mean() * 100:.0f}% of blocks")
d = b.merge(L, on=["Mouse", "retrain"]); d["logit win-stay"] = np.log(d["win-stay"].clip(0.5, 0.999) / (1 - d["win-stay"].clip(0.5, 0.999)))
d["age_b"] = d.groupby("Mouse")["age10"].transform("mean"); d["age_w"] = d["age10"] - d["age_b"]; d.to_csv(CACHE / "lapse_model_blocks.csv", index=False)
def z(s): return (s - s.mean()) / s.std()
MEAS = ["lapse", "reward weight lag 1 (lapse model)", "choice weight lag 1 (lapse model)", "reward weight lag 1 (no lapse)", "logit win-stay", "win-stay"]
rows = []
for m in MEAS:
    dd = d.dropna(subset=[m, "sex"]).copy(); dd["y"] = z(dd[m]); raw = dd[m].std()
    m0 = smf.mixedlm("y ~ age10 + exposure + C(sex)", dd, groups=dd["Mouse"]).fit(reml=True, method=["lbfgs", "powell"])
    m1 = smf.mixedlm("y ~ age_w + age_b + exposure + C(sex)", dd, groups=dd["Mouse"]).fit(reml=True, method=["lbfgs", "powell"])
    rows.append({"measure": m, "age": m0.params["age10"], "age_p": m0.pvalues["age10"], "exposure": m0.params["exposure"], "exp_p": m0.pvalues["exposure"], "age_between": m1.params["age_b"], "age_between_p": m1.pvalues["age_b"],
                 "age_raw_units_per10wk": m0.params["age10"] * raw, "exposure_raw_units": m0.params["exposure"] * raw, "mean": dd[m].mean(), "sd": raw})
M = pd.DataFrame(rows); M.to_csv(CACHE / "lapse_model_models.csv", index=False)
pd.set_option("display.width", 220); print(M.round(3).to_string(index=False))
# logit win-stay: per-mouse slopes (raw) and level-vs-slope on odd/even blocks (ceiling check)
beta_exp = float(smf.mixedlm("y ~ age10 + exposure + C(sex)", d.assign(y=d["logit win-stay"]), groups=d["Mouse"]).fit(reml=True, method=["lbfgs", "powell"]).params["exposure"])
d["lws_adj"] = d["logit win-stay"] - beta_exp * (d["exposure"] - 1); lev, slo = [], []
for mo, g in d.groupby("Mouse"):
    g = g.sort_values("age10"); odd, even = g.iloc[0::2], g.iloc[1::2]
    if len(even) >= 2 and even["age10"].nunique() >= 2:
        lev.append(odd["lws_adj"].mean()); slo.append(np.polyfit(even["age10"], even["lws_adj"], 1)[0])
rho_l, p_l = stats.spearmanr(lev, slo); lev_p, slo_p = [], []
for mo, g in d.groupby("Mouse"):
    g = g.sort_values("age10"); odd, even = g.iloc[0::2], g.iloc[1::2]
    if len(even) >= 2 and even["age10"].nunique() >= 2:
        lev_p.append(odd["win-stay"].mean()); slo_p.append(np.polyfit(even["age10"], even["win-stay"] - 0, 1)[0])
rho_p, p_p = stats.spearmanr(lev_p, slo_p)
pd.DataFrame([{"scale": "logit (practice removed)", "n_mice": len(lev), "rho_level_vs_slope": rho_l, "p": p_l}, {"scale": "probability (raw)", "n_mice": len(lev_p), "rho_level_vs_slope": rho_p, "p": p_p}]).to_csv(CACHE / "lapse_model_logit_winstay.csv", index=False)
log(f"level vs slope, win-stay: logit scale rho {rho_l:+.2f} (p={p_l:.3f}); raw probability rho {rho_p:+.2f} (p={p_p:.3f}); n={len(lev)}")

# ------------------------------------------------------------------ figure: same mice earliest vs latest, raw
cnt = d.groupby("Mouse").size(); dd = d[d["Mouse"].isin(cnt[cnt >= 3].index)].sort_values(["Mouse", "age_wk"])
early = dd.groupby("Mouse").head(1).set_index("Mouse"); late = dd.groupby("Mouse").tail(1).set_index("Mouse"); EC, LC = "#2E86C1", "#C0392B"; TFS = ps.FS_LEGEND + 1
fig, axes = plt.subplots(2, 2, figsize=(16, 12), gridspec_kw={"wspace": 0.4, "hspace": 0.7}); fig.subplots_adjust(bottom=0.1, top=0.86)
def paired(ax, col, ylabel):
    for mo in early.index:
        ax.plot([0, 1], [early.loc[mo, col], late.loc[mo, col]], color=ps.LIGHT_GREY, lw=0.9, alpha=0.8)
    ax.errorbar([0, 1], [early[col].mean(), late[col].mean()], yerr=[early[col].sem(), late[col].sem()], color=ps.DARK, marker="o", ms=ps.MS + 1, lw=3.2, capsize=4, zorder=5)
    ax.set_xticks([0, 1]); ax.set_xticklabels([f"earliest\n({early['age_wk'].median():.0f} wk)", f"latest\n({late['age_wk'].median():.0f} wk)"]); ax.set_xlim(-0.35, 1.35); ax.set_ylabel(ylabel)
    w = stats.wilcoxon(early[col], late[col]).pvalue; return w
w = paired(axes[0, 0], "lapse", "lapse rate (fraction of random choices)")
axes[0, 0].set_title(f"A  Lapses, raw, same {len(early)} mice:\n    {early['lapse'].mean():.3f} -> {late['lapse'].mean():.3f}\n    (Wilcoxon p = {w:.3f})", loc="left", fontsize=TFS)
ax = axes[0, 1]; lags = np.arange(1, K + 1)
for df_, col, lab in [(early, EC, "earliest"), (late, LC, "latest")]:
    ax.errorbar(lags - 0.05, [df_[f"rw{k}_lapse"].mean() for k in lags], yerr=[df_[f"rw{k}_lapse"].sem() for k in lags], color=col, marker="o", ms=ps.MS - 1, lw=ps.LW_LINE, capsize=3, label=f"{lab}, lapse model")
    ax.errorbar(lags + 0.05, [df_[f"rw{k}_nolapse"].mean() for k in lags], yerr=[df_[f"rw{k}_nolapse"].sem() for k in lags], color=col, marker="s", mfc="white", ms=ps.MS - 2, lw=1.2, ls=":", capsize=3, label=f"{lab}, no lapse term")
ax.set_xticks(lags); ax.set_xlabel("how many trials back the reward was"); ax.set_ylabel("pull of that reward (log-odds weight)")
ax.set_title("B  Raw reward kernels: later blocks weigh\n    the last reward MORE (practice); the\n    lapse term changes the kernel very little", loc="left", fontsize=TFS); ax.legend(frameon=False, fontsize=ps.FS_LEGEND - 4, loc="upper right")
ax = axes[1, 0]; CC = {"Aging_Cohort_KM": "#2C3E50", "Female_aging": "#C0392B", "young_cohort": "#7F8C8D"}
for cname, g in d.groupby("cohort"):
    ax.scatter(g["age_wk"], g["lapse"], color=CC.get(cname, "#BDC3C7"), s=18, alpha=0.5, label=cname.replace("Aging_Cohort_", ""))
mm = M.set_index("measure").loc["lapse"]
ax.set_xlabel("age (weeks)"); ax.set_ylabel("lapse rate"); ax.set_ylim(0, min(0.5, d["lapse"].quantile(0.99) * 1.2))
ax.set_title(f"C  Lapse rate vs age, all blocks:\n    mixed-model age effect {mm['age']:+.2f} SD/10 wk (p = {mm['age_p']:.3f}),\n    practice {mm['exposure']:+.2f} SD per re-exposure (p = {mm['exp_p']:.3f})", loc="left", fontsize=TFS); ax.legend(frameon=False, fontsize=ps.FS_LEGEND - 3, loc="upper right")
w = paired(axes[1, 1], "logit win-stay", "win-stay, logit scale")
axes[1, 1].set_title(f"D  Win-stay on the logit scale, raw, same mice:\n    {early['logit win-stay'].mean():.2f} -> {late['logit win-stay'].mean():.2f} (Wilcoxon p = {w:.3f});\n    level vs later slope rho = {rho_l:+.2f} (p = {p_l:.3f})", loc="left", fontsize=TFS)
for a in axes.ravel(): ps.despine(a)
fig.legend(handles=[Line2D([], [], color=EC, marker="o", lw=ps.LW_LINE, label=f"{len(early)} mice at their earliest re-exposure"), Line2D([], [], color=LC, marker="o", lw=ps.LW_LINE, label="the same mice at their latest")], loc="upper center", bbox_to_anchor=(0.5, 0.975), ncol=2, frameon=False, fontsize=ps.FS_LEGEND)
fig.text(0.01, 0.01, f"Per-block maximum-likelihood fit of a 5-lag history logistic model with a lapse term, {len(L)} blocks, {d['Mouse'].nunique()} mice. A, B, D: raw values (no practice adjustment). Tables: cache/lapse_model_*.csv.", fontsize=ps.FS_ANNOT - 3, color=ps.GREY)
path = ps.save(fig, FIG / "S3_27_lapse_model.svg"); plt.close(fig); ps.assert_text_is_text(path); log(f"saved {path.name}")
man = {"scripts": [str(HERE / "build_section3_lapse_model.py")], "not_built": [], "notes": "trial-level lapse model and logit win-stay (H3)",
       "figures": [{"id": "S3_27", "file": str(path), "title": "Lapses, outcome sensitivity and logit-scale win-stay", "size_in": "16 x 12",
                    "description": "A: lapse rate, same mice earliest vs latest, raw. B: reward kernel with and without the lapse term. C: lapse vs age, all blocks. D: win-stay on the logit scale and the level-vs-slope test on that scale.",
                    "data_sources": ["cache/trials_classified_marmoset_thresholds.parquet", "cache/individual_block_scores.csv"],
                    "key_numbers": {"models": M.round(4).to_dict("records"), "level_vs_slope_logit": [float(rho_l), float(p_l)], "level_vs_slope_prob": [float(rho_p), float(p_p)], "median_lapse": float(L["lapse"].median())}}]}
(SEC / "manifest_lapse.json").write_text(json.dumps(man, indent=1, default=str)); log("manifest written")
