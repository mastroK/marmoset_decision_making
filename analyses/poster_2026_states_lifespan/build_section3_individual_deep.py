"""Section 3 -- individual trajectories, deeper (S3_21).  Block-level, from cache/individual_block_scores.csv.

  A. Random-slopes mixed model (ML): y ~ age10c + exposure + sex, random intercept AND random age slope per mouse,
     vs random intercept only; LRT (50:50 chi2(1)/chi2(2) mixture).  SD of individual age slopes vs the fixed slope.
  B. Per-mouse age slopes on exposure-adjusted scores (population exposure effect in raw units removed), mice with
     >= 4 blocks, with an EXACT within-mouse permutation p (block ages shuffled; min p = 1/n! for n <= 6 blocks).
     -> how many individual mice show a significant decline / increase, per measure.
  C. Level vs slope without regression to the mean: level from odd blocks, slope from even blocks (age order).
  D. Early predictors: first-exposure (retrain 0) block measures and age at first exposure vs later adjusted slopes.
  E. Trajectory shape: quadratic age term per measure (population).
Outputs: cache/individual_deep_*.csv, figures/S3_21_individual_deep.svg/.png, manifest_individual_deep.json.
"""
from __future__ import annotations
import itertools, json, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests
warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import matplotlib; matplotlib.use("Agg")  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import poster_style as ps  # noqa: E402
ps.apply()
SEC = HERE / "section3_lifespan"; FIG, CACHE = SEC / "figures", SEC / "cache"
RNG = np.random.default_rng(7)
MEAS = ["accuracy", "win-stay", "lose-switch", "LR reward weight lag 1", "Bias occupancy (L+R)", "Exploitation occupancy", "median ITI (s)", "sticky-Q κ"]
SHORT = {"accuracy": "accuracy", "win-stay": "win-stay", "lose-switch": "lose-switch", "LR reward weight lag 1": "reward wt lag 1",
         "Bias occupancy (L+R)": "Bias occupancy", "Exploitation occupancy": "Exploitation occ.", "median ITI (s)": "median ITI", "sticky-Q κ": "sticky-Q κ"}
allb = pd.read_csv(CACHE / "individual_block_scores.csv")
b = allb[allb["retrain"] >= 1].copy()
b["age10"] = b["age_wk"] / 10; b["exposure"] = b["retrain"].astype(float); b["age10c"] = b["age10"] - b["age10"].mean()
def z(s): return (s - s.mean()) / s.std()

# ------------------------------------------------------------------ A. random slopes
rowsA = []
for m in MEAS:
    d = b.dropna(subset=[m, "sex"]).copy(); d["y"] = z(d[m])
    try:
        m0 = smf.mixedlm("y ~ age10c + exposure + C(sex)", d, groups=d["Mouse"]).fit(reml=False, method=["lbfgs", "powell"])
        m1 = smf.mixedlm("y ~ age10c + exposure + C(sex)", d, groups=d["Mouse"], re_formula="~age10c").fit(reml=False, method=["lbfgs", "powell"])
        lrt = max(2 * (m1.llf - m0.llf), 0.0); p = 0.5 * stats.chi2.sf(lrt, 1) + 0.5 * stats.chi2.sf(lrt, 2)
        cov = m1.cov_re.to_numpy(); sd_i, sd_s = np.sqrt(cov[0, 0]), np.sqrt(cov[1, 1]); corr = cov[0, 1] / (sd_i * sd_s) if sd_i * sd_s > 0 else np.nan
        rowsA.append({"measure": m, "fixed_age": float(m1.fe_params["age10c"]), "fixed_exp": float(m1.fe_params["exposure"]), "slope_sd": float(sd_s),
                      "intercept_sd": float(sd_i), "corr_int_slope": float(corr), "lrt": float(lrt), "p": float(p), "n_mice": int(d["Mouse"].nunique())})
    except Exception as exc:  # noqa: BLE001
        rowsA.append({"measure": m, "error": str(exc)[:100]})
A = pd.DataFrame(rowsA); A.to_csv(CACHE / "individual_deep_A_random_slopes.csv", index=False)
pd.set_option("display.width", 220); print("--- A random slopes (SD units per 10 wk)"); print(A.round(3).to_string(index=False))

# ------------------------------------------------------------------ B. per-mouse adjusted slopes + exact permutation
RAW_PARAMS = {}
def exposure_effect_raw(m):
    d = b.dropna(subset=[m, "sex"]).copy(); d["y"] = d[m]
    r = smf.mixedlm("y ~ age10 + exposure + C(sex)", d, groups=d["Mouse"]).fit(reml=True, method=["lbfgs", "powell"])
    RAW_PARAMS[m] = r.params; return float(r.params["exposure"])
BETA_EXP = {m: exposure_effect_raw(m) for m in MEAS}
def adjusted(m):
    d = b.dropna(subset=[m]).copy(); d["y_adj"] = d[m] - BETA_EXP[m] * (d["exposure"] - 1); return d
rowsB, slopes3 = [], {}
for m in MEAS:
    d = adjusted(m); sd_m = float(b[m].std())
    for mouse, gm in d.groupby("Mouse"):
        gm = gm.sort_values("age10"); n = len(gm)
        if n < 3 or gm["age10"].nunique() < 3:
            continue
        x, y = gm["age10"].to_numpy(), gm["y_adj"].to_numpy()
        slope = float(np.polyfit(x, y, 1)[0]); slopes3.setdefault(m, {})[mouse] = slope
        if n < 4:
            continue
        perms = [list(p) for p in itertools.permutations(range(n))] if n <= 6 else [RNG.permutation(n) for _ in range(2000)]
        null = np.array([np.polyfit(x[list(p)], y, 1)[0] for p in perms])
        pval = float(np.mean(np.abs(null) >= abs(slope) - 1e-12))
        yr = gm[m].to_numpy(); sr = float(np.polyfit(x, yr, 1)[0]); null_r = np.array([np.polyfit(x[list(p)], yr, 1)[0] for p in perms]); pval_r = float(np.mean(np.abs(null_r) >= abs(sr) - 1e-12))
        rowsB.append({"measure": m, "Mouse": mouse, "sex": gm["sex"].iloc[0], "n_blocks": n, "slope_adj_per10wk": slope, "slope_adj_sd_units": slope / sd_m,
                      "slope_raw_per10wk": sr, "perm_p": pval, "perm_p_raw": pval_r, "min_p": 1 / len(perms)})
B = pd.DataFrame(rowsB); B.to_csv(CACHE / "individual_deep_B_per_mouse_slopes.csv", index=False)
B["class"] = np.select([(B["perm_p"] < 0.05) & (B["slope_adj_per10wk"] < 0), (B["perm_p"] < 0.05) & (B["slope_adj_per10wk"] > 0)], ["decline", "increase"], "flat")
B["class_raw"] = np.select([(B["perm_p_raw"] < 0.05) & (B["slope_raw_per10wk"] < 0), (B["perm_p_raw"] < 0.05) & (B["slope_raw_per10wk"] > 0)], ["decline", "increase"], "flat")
counts_raw = B.groupby("measure")["class_raw"].value_counts().unstack(fill_value=0).reindex(MEAS).reindex(columns=["decline", "flat", "increase"], fill_value=0); counts_raw.to_csv(CACHE / "individual_deep_B_counts_raw.csv")
print("--- raw-score per-mouse tests"); print(counts_raw.to_string())
counts = B.groupby("measure")["class"].value_counts().unstack(fill_value=0).reindex(MEAS).reindex(columns=["decline", "flat", "increase"], fill_value=0)
counts["n_mice"] = counts.sum(axis=1); counts["expected_false_pos"] = (counts["n_mice"] * 0.05).round(1)
counts.to_csv(CACHE / "individual_deep_B_counts.csv"); print("--- B individually significant mice (>= 4 blocks, exact permutation)"); print(counts.to_string())

# ------------------------------------------------------------------ C. level (odd blocks) vs slope (even blocks)
rowsC, scatterC = [], {}
for m in MEAS:
    d = adjusted(m); lev, slo, sex = [], [], []
    for mouse, gm in d.groupby("Mouse"):
        gm = gm.sort_values("age10"); odd, even = gm.iloc[0::2], gm.iloc[1::2]
        if len(even) < 2 or even["age10"].nunique() < 2 or len(odd) < 1:
            continue
        lev.append(odd["y_adj"].mean()); slo.append(float(np.polyfit(even["age10"], even["y_adj"], 1)[0])); sex.append(gm["sex"].iloc[0])
    if len(lev) >= 8:
        rho, p = stats.spearmanr(lev, slo); rowsC.append({"measure": m, "n_mice": len(lev), "rho_level_vs_slope": float(rho), "p": float(p)})
        scatterC[m] = (np.array(lev), np.array(slo), np.array(sex))
Clev = pd.DataFrame(rowsC); Clev.to_csv(CACHE / "individual_deep_C_level_vs_slope.csv", index=False)
print("--- C level (odd blocks) vs later slope (even blocks)"); print(Clev.round(3).to_string(index=False))

# ------------------------------------------------------------------ D. early predictors of later slope
PRED = ["accuracy", "win-stay", "median ITI (s)", "Bias occupancy (L+R)", "LR reward weight lag 1", "age_wk"]
base = allb[allb["retrain"] == 0].set_index("Mouse")[PRED]
rowsD = []
for out in MEAS:
    s = pd.Series(slopes3.get(out, {}))
    for pr in PRED:
        common = s.index.intersection(base.index); xx, yy = base.loc[common, pr], s.loc[common]
        ok = xx.notna() & yy.notna()
        if ok.sum() < 10:
            continue
        rho, p = stats.spearmanr(xx[ok], yy[ok]); rowsD.append({"predictor_first_exposure": pr, "later_slope_of": out, "n_mice": int(ok.sum()), "rho": float(rho), "p": float(p)})
D = pd.DataFrame(rowsD); D["q_fdr"] = multipletests(D["p"], method="fdr_bh")[1]; D.to_csv(CACHE / "individual_deep_D_early_predictors.csv", index=False)
print("--- D early predictors, q < 0.1:"); print(D[D["q_fdr"] < 0.1].round(3).to_string(index=False) if (D["q_fdr"] < 0.1).any() else "none")

# ------------------------------------------------------------------ D2. same-measure level -> slope, adjusted for start age, cohort, sex
cohort = pd.read_csv(CACHE / "sticky_fits_by_block.csv")[["Mouse", "cohort"]].drop_duplicates("Mouse").set_index("Mouse")["cohort"]
rowsD2 = []
for m in MEAS:
    s = pd.Series(slopes3.get(m, {})); common = s.index.intersection(base.index)
    df2 = pd.DataFrame({"x": base.loc[common, m] if m in base else np.nan, "y": s.loc[common], "age0": base.loc[common, "age_wk"],
                        "cohort": cohort.reindex(common).to_numpy(), "sex": allb.drop_duplicates("Mouse").set_index("Mouse").loc[common, "sex"].to_numpy()}).dropna()
    if m not in base.columns or len(df2) < 15:
        continue
    rx = smf.ols("x ~ age0 + C(cohort) + C(sex)", df2).fit().resid; ry = smf.ols("y ~ age0 + C(cohort) + C(sex)", df2).fit().resid
    raw = stats.spearmanr(df2["x"], df2["y"]); part = stats.spearmanr(rx, ry)
    row = {"measure": m, "n_mice": len(df2), "rho_raw": float(raw[0]), "p_raw": float(raw[1]), "rho_partial": float(part[0]), "p_partial": float(part[1])}
    for co, g in df2.groupby("cohort"):
        if len(g) >= 10:
            rr = stats.spearmanr(g["x"], g["y"]); row[f"rho_within_{co}"] = float(rr[0]); row[f"p_within_{co}"] = float(rr[1]); row[f"n_{co}"] = len(g)
    rowsD2.append(row)
D2 = pd.DataFrame(rowsD2); D2.to_csv(CACHE / "individual_deep_D2_level_to_slope_adjusted.csv", index=False)
print("--- D2 first-block level -> later slope of the same measure, adjusted for start age, cohort, sex"); print(D2.round(3).to_string(index=False))

# ------------------------------------------------------------------ E. quadratic age term
rowsE = []
for m in MEAS:
    d = b.dropna(subset=[m, "sex"]).copy(); d["y"] = z(d[m]); d["age2"] = d["age10c"] ** 2
    r = smf.mixedlm("y ~ age10c + age2 + exposure + C(sex)", d, groups=d["Mouse"]).fit(reml=True, method=["lbfgs", "powell"])
    ci = r.conf_int(); rowsE.append({"measure": m, "linear": float(r.params["age10c"]), "quad": float(r.params["age2"]), "quad_lo": float(ci.loc["age2", 0]), "quad_hi": float(ci.loc["age2", 1]), "quad_p": float(r.pvalues["age2"])})
E = pd.DataFrame(rowsE); E.to_csv(CACHE / "individual_deep_E_quadratic.csv", index=False); print("--- E quadratic age term"); print(E.round(3).to_string(index=False))

# ------------------------------------------------------------------ figure: one line per mouse, real units
TFS = ps.FS_LEGEND + 1
fig, axes = plt.subplots(2, 3, figsize=(18, 11), gridspec_kw={"wspace": 0.5, "hspace": 0.85}); fig.subplots_adjust(bottom=0.15, top=0.9)
cls = B.set_index(["measure", "Mouse"])["class"]
CC = {"decline": "#C0392B", "increase": "#2980B9", "flat": "#BDC3C7"}
def spaghetti(ax, m, ylabel):
    d = adjusted(m); n = 0
    for mouse, gm in d.groupby("Mouse"):
        if (m, mouse) not in cls.index:
            continue
        gm = gm.sort_values("age_wk"); c = cls.loc[(m, mouse)]; n += 1
        ax.plot(gm["age_wk"], gm["y_adj"], color=CC[c], lw=2.2 if c != "flat" else 1.2, alpha=0.95 if c != "flat" else 0.7, zorder=3 if c != "flat" else 2)
    pr = RAW_PARAMS[m]; ages = np.linspace(d["age_wk"].min(), d["age_wk"].max(), 20); pm = (d.drop_duplicates("Mouse")["sex"] == "M").mean()
    ax.plot(ages, pr["Intercept"] + pr["age10"] * ages / 10 + pr["exposure"] + pr.get("C(sex)[T.M]", 0.0) * pm, color=ps.DARK, lw=3.5, ls="--", zorder=4)
    ax.set_xlabel("age (weeks)"); ax.set_ylabel(ylabel); return n
n = spaghetti(axes[0, 0], "win-stay", "P(stay after a win)")
axes[0, 0].set_title(f"A  One line per mouse: win-stay, practice\n    removed. Red = significantly flatter than\n    the practice ramp ({int(counts.loc['win-stay', 'decline'])} of {n}; raw declines: {int(counts_raw.loc['win-stay', 'decline'])})", loc="left", fontsize=TFS)
n = spaghetti(axes[0, 1], "accuracy", "P(chose the better side)")
axes[0, 1].set_title(f"B  Same for accuracy ({int(counts.loc['accuracy', 'decline'])} of {n} flatter than\n    the ramp; in RAW scores {int(counts_raw.loc['accuracy', 'decline'])} decline and\n    {int(counts_raw.loc['accuracy', 'increase'])} improve)", loc="left", fontsize=TFS)
axes[0, 1].legend(handles=[Line2D([], [], color=CC["decline"], lw=2.2, label="significant decline"), Line2D([], [], color=CC["increase"], lw=2.2, label="significant increase"),
                           Line2D([], [], color=CC["flat"], lw=1.2, label="no significant change"), Line2D([], [], color=ps.DARK, lw=3, ls="--", label="population average")],
                  frameon=False, fontsize=ps.FS_LEGEND - 3, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2)
ax = axes[0, 2]; yy = np.arange(len(counts))[::-1]
ax.barh(yy + 0.2, counts["decline"], 0.4, color=CC["decline"], label="flatter than the practice ramp (adjusted)"); ax.barh(yy - 0.2, counts["increase"], 0.4, color=CC["increase"], label="steeper than the practice ramp (adjusted)")
ax.barh(yy + 0.2, counts_raw["decline"], 0.4, fill=False, edgecolor=CC["decline"], lw=2, label="raw decline"); ax.barh(yy - 0.2, counts_raw["increase"], 0.4, fill=False, edgecolor=CC["increase"], lw=2, label="raw increase")
ax.axvline(counts["expected_false_pos"].iloc[0], color=ps.DARK, ls=":", lw=2.2, label="expected by chance")
ax.set_yticks(yy); ax.set_yticklabels([SHORT[m] for m in counts.index]); ax.set_xlabel(f"number of mice (of {int(counts['n_mice'].iloc[0])})")
ax.set_title("C  Per-mouse tests: filled = significantly\n    flatter/steeper than the practice ramp;\n    hollow = significant change in RAW scores", loc="left", fontsize=TFS); ax.legend(frameon=False, fontsize=ps.FS_LEGEND - 3, loc="upper left", bbox_to_anchor=(0.15, -0.2), ncol=1)
def convergence(ax, m, ylabel, ytop):
    d = adjusted(m); b0 = base[m].dropna(); ter = pd.qcut(b0, 3, labels=["started low", "started mid", "started high"])
    d = d[d["Mouse"].isin(b0.index)].copy(); d["group"] = d["Mouse"].map(ter)
    for g, col in [("started low", "#2E86C1"), ("started mid", "#7F8C8D"), ("started high", "#C0392B")]:
        gd = d[d["group"] == g]
        ax.scatter(gd["age_wk"], gd["y_adj"], color=col, s=18, alpha=0.35)
        k = np.polyfit(gd["age_wk"], gd["y_adj"], 1); xs = np.linspace(gd["age_wk"].min(), gd["age_wk"].max(), 10)
        ax.plot(xs, np.polyval(k, xs), color=col, lw=3.2, label=f"{g} ({gd['Mouse'].nunique()} mice)")
    ax.set_xlabel("age (weeks)"); ax.set_ylabel(ylabel); ax.set_ylim(top=ytop); ax.legend(frameon=False, fontsize=ps.FS_LEGEND - 3, loc="upper right", title="first-exposure block", title_fontsize=ps.FS_LEGEND - 3)
convergence(axes[1, 0], "win-stay", "P(stay after a win)", 1.06)
axes[1, 0].set_title("D  Mice grouped by their FIRST block:\n    those that started high lose\n    win-stay; the others stay flat", loc="left", fontsize=TFS)
convergence(axes[1, 1], "median ITI (s)", "median inter-trial interval (s)", 2.9)
axes[1, 1].set_title("E  Same for response timing:\n    the slow starters speed up most", loc="left", fontsize=TFS)
ax = axes[1, 2]; sl = pd.Series(slopes3["win-stay"]); common = sl.index.intersection(base.index)
x0, y0 = base.loc[common, "median ITI (s)"], sl.loc[common]; ok = x0.notna() & y0.notna(); rho, pval = stats.spearmanr(x0[ok], y0[ok])
sexes = allb.drop_duplicates("Mouse").set_index("Mouse").loc[common, "sex"]
for sx in ["M", "F"]:
    k = (sexes == sx) & ok; ax.scatter(x0[k], y0[k], color=ps.SEX_COLORS[sx], s=60, alpha=0.85, label={"M": "Male", "F": "Female"}[sx])
kk = np.polyfit(x0[ok], y0[ok], 1); xs = np.linspace(x0[ok].min(), x0[ok].max(), 10); ax.plot(xs, np.polyval(kk, xs), color=ps.DARK, lw=2.5)
ax.axhline(0, color=ps.GREY, lw=1); ax.set_xlabel("median ITI in the FIRST block (s)"); ax.set_ylabel("later change in win-stay\n(per 10 wk)")
ax.set_title(f"F  Can the first block predict later\n    decline? Slow responders at the start\n    lose win-stay fastest (rho = {rho:.2f})", loc="left", fontsize=TFS); ax.legend(frameon=False, fontsize=ps.FS_LEGEND - 3, loc="upper right")
for a in axes.ravel(): ps.despine(a)
fig.text(0.01, 0.005, "All y values have the population practice (re-exposure) effect subtracted, so the lines show age alone.\nA-C: mice with >= 4 re-exposure blocks, exact within-mouse permutation test. D-F: mice with a first-exposure block and >= 3 later blocks; lines are least-squares fits per group.",
         fontsize=ps.FS_ANNOT - 3, color=ps.GREY, va="bottom")
path = ps.save(fig, FIG / "S3_21_individual_deep.svg"); plt.close(fig); ps.assert_text_is_text(path); print("saved", path.name)

man = {"scripts": [str(HERE / "build_section3_individual_deep.py")], "not_built": [], "notes": "individual trajectories, deeper",
       "figures": [{"id": "S3_21", "file": str(path), "title": "Individual aging trajectories: variance, significance, predictors, shape", "size_in": "18 x 11",
                    "description": "A-B: one line per mouse, win-stay and accuracy across age with the practice effect removed; red = significant individual decline (exact permutation), dashed = population average. C: number of mice with a significant change per measure, dotted = chance. D-E: mice grouped by their first-exposure block converge with age (win-stay, ITI). F: first-block ITI predicts later win-stay decline. Model statistics are in cache/individual_deep_*.csv.",
                    "data_sources": ["cache/individual_block_scores.csv"],
                    "key_numbers": {"random_slopes": {r["measure"]: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "measure"} for r in rowsA},
                                    "counts": {m: counts.loc[m, ["decline", "flat", "increase"]].astype(int).tolist() for m in counts.index}, "counts_raw": {m: counts_raw.loc[m, ["decline", "flat", "increase"]].astype(int).tolist() for m in counts_raw.index},
                                    "level_vs_slope": {r["measure"]: [round(r["rho_level_vs_slope"], 3), round(r["p"], 4)] for r in rowsC},
                                    "early_predictors_q_lt_0_1": D[D["q_fdr"] < 0.1][["predictor_first_exposure", "later_slope_of", "rho", "q_fdr"]].round(3).to_dict("records"),
                                    "quadratic": {r["measure"]: [round(r["quad"], 3), round(r["quad_p"], 4)] for r in rowsE},
                                    "level_to_slope_adjusted": D2.round(3).to_dict("records")}}]}
(SEC / "manifest_individual_deep.json").write_text(json.dumps(man, indent=1)); print("manifest written")
