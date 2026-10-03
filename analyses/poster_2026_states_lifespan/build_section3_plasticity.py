"""Section 3, point 2 -- does practice help older animals less?  (age x exposure interaction)

Mixed model per measure on re-exposure blocks: y ~ age10 * exposure + sex, random intercept per mouse,
y z-scored.  The interaction coefficient is the change in the per-re-exposure benefit per 10 weeks of age.
Also: age at first exposure as a between-animal moderator of each mouse's own practice slope
(slope of the measure across its re-exposure blocks vs its start age).
Figure S3_16: (left) interaction coefficients per measure; (right) model-implied exposure curves at
young / middle / old ages for accuracy and the lag-1 reward weight.
"""
from __future__ import annotations
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from scipy import stats
warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import poster_style as ps
ps.apply()
SEC = HERE / "section3_lifespan"; FIG, CACHE = SEC / "figures", SEC / "cache"

b = pd.read_csv(CACHE / "individual_block_scores.csv"); b = b[b.retrain >= 1].copy()
b["age10"] = b.age_wk / 10; b["exposure"] = b.retrain.astype(float)
screen = pd.read_csv(CACHE / "individual_measure_screen.csv")
M = ["accuracy", "reward rate", "Exploitation occupancy", "Bias occupancy (L+R)", "win-stay", "lose-switch", "switch after 2 same-side losses",
     "LR reward weight lag 1", "LR choice weight lag 1", "LR side bias |b0|", "sticky-Q κ", "median ITI (s)", "median trial duration (s)"]
rows = []
for m in M:
    d = b.dropna(subset=[m]).copy(); d["y"] = (d[m] - d[m].mean()) / d[m].std()
    # centre so main effects are at the mean age / mean exposure
    d["a"] = d.age10 - d.age10.mean(); d["e"] = d.exposure - d.exposure.mean()
    r = smf.mixedlm("y ~ a * e + C(sex)", d, groups=d["Mouse"]).fit(reml=True, method=["lbfgs", "powell"])
    ci = r.conf_int()
    rows.append({"measure": m, "n_blocks": len(d), "age": r.params["a"], "age_p": r.pvalues["a"], "exposure": r.params["e"], "exposure_p": r.pvalues["e"],
                 "interaction": r.params["a:e"], "int_lo": ci.loc["a:e", 0], "int_hi": ci.loc["a:e", 1], "interaction_p": r.pvalues["a:e"],
                 "age_mean10": d.age10.mean(), "exp_mean": d.exposure.mean(), "sd": d[m].std(), "mean": d[m].mean(),
                 "params": r.params.to_dict()})
R = pd.DataFrame(rows); R.drop(columns=["params"]).to_csv(CACHE / "plasticity_interaction_models.csv", index=False)
pd.set_option("display.width", 200)
print(R[["measure", "age", "age_p", "exposure", "exposure_p", "interaction", "interaction_p"]].round(3).to_string(index=False))

# between-animal moderator: each mouse's own practice slope (per re-exposure) vs its age at first re-exposure
mod = []
for m in ["accuracy", "LR reward weight lag 1", "win-stay", "Exploitation occupancy"]:
    per = []
    for mouse, g in b.dropna(subset=[m]).groupby("Mouse"):
        if g.retrain.nunique() >= 3:
            per.append({"Mouse": mouse, "start_age": g.sort_values("retrain").age_wk.iloc[0], "slope": np.polyfit(g.exposure, g[m], 1)[0], "sex": g.sex.iloc[0]})
    per = pd.DataFrame(per); rho, p = stats.spearmanr(per.start_age, per.slope)
    mod.append({"measure": m, "n_mice": len(per), "spearman_rho_startage_vs_practice_slope": rho, "p": p})
    per.to_csv(CACHE / f"plasticity_practice_slope_vs_startage_{m.split(' ')[0].lower()}.csv", index=False)
MOD = pd.DataFrame(mod); MOD.to_csv(CACHE / "plasticity_moderation.csv", index=False); print(MOD.round(3).to_string(index=False))

# ---------------- figure
fig = plt.figure(figsize=(12.5, 7.2)); gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1, 1], wspace=0.45)
ax = fig.add_subplot(gs[0]); y = np.arange(len(R))[::-1]
for yi, (_, r) in zip(y, R.iterrows()):
    sig = r.interaction_p < 0.05
    ax.plot([r.int_lo, r.int_hi], [yi, yi], color=ps.DARK, lw=2.2, alpha=0.8)
    ax.plot(r.interaction, yi, "o", ms=11, color=ps.DARK if sig else "white", markeredgecolor=ps.DARK, markeredgewidth=2, zorder=4)
ax.axvline(0, color=ps.DARK, lw=1.2); ax.set_yticks(y); ax.set_yticklabels(R.measure, fontsize=ps.FS_TICK - 1)
ax.set_xlabel("age × exposure interaction\n(change in per-re-exposure benefit\nper 10 weeks of age, SD units)", fontsize=ps.FS_TICK)
ax.set_title("Does practice help older mice less?", pad=10, fontsize=ps.FS_LABEL); ax.grid(axis="x", color="#eeeeee", lw=1)
ages = [30, 60, 100]; cmap = {30: "#1ABC9C", 60: "#7F8C8D", 100: "#8E44AD"}
for k, m in enumerate(["accuracy", "LR reward weight lag 1"]):
    axp = fig.add_subplot(gs[k + 1]); r = R.set_index("measure").loc[m]; P = r.params
    d = b.dropna(subset=[m]); sexF = (d.sex == "F").mean()
    ex = np.arange(1, 7)
    for a_wk in ages:
        a = a_wk / 10 - r.age_mean10; e = ex - r.exp_mean
        yhat = P["Intercept"] + P["a"] * a + P["e"] * e + P["a:e"] * a * e + P.get("C(sex)[T.M]", 0) * (1 - sexF)
        axp.plot(ex, yhat * r.sd + r["mean"], "-o", color=cmap[a_wk], lw=ps.LW_LINE, ms=8, label=f"{a_wk} wk")
    axp.set_xlabel("Re-exposure #"); axp.set_title(m, fontsize=ps.FS_LABEL - 2, pad=8)
    axp.set_ylabel("model-implied value", fontsize=ps.FS_TICK)
    if k == 0:
        axp.legend(title="age", fontsize=ps.FS_TICK - 2, title_fontsize=ps.FS_TICK - 2, loc="lower right", handlelength=1.4)
fig.suptitle("Practice gains across re-exposures at different ages (mixed model, 95 mice)", y=1.0, fontsize=ps.FS_TITLE - 2)
fig.tight_layout(rect=[0, 0, 1, 0.95])
p16 = ps.save(fig, FIG / "S3_16_practice_by_age.svg"); plt.close(fig); ps.assert_text_is_text(p16); print("saved", p16.name)
man = {"scripts": [str(HERE / "build_section3_plasticity.py")], "not_built": [], "notes": "age x exposure interaction",
       "figures": [{"id": "S3_16", "file": str(p16), "title": "Practice gains by age", "size_in": "12.5 x 7.2",
                    "description": "Left: age × exposure interaction per measure (mixed model y ~ age*exposure + sex, mouse random intercept; centred). Right: model-implied curves across re-exposures at 30, 60 and 100 weeks for accuracy and the lag-1 reward weight.",
                    "data_sources": [str(CACHE / "individual_block_scores.csv")],
                    "key_numbers": [f"{r.measure}: interaction {r.interaction:+.3f} SD per (10 wk × re-exposure), p {r.interaction_p:.3g}; age {r.age:+.2f}, exposure {r.exposure:+.2f}" for _, r in R.iterrows()]
                                   + [f"{r.measure}: Spearman(start age, own practice slope) rho {r.spearman_rho_startage_vs_practice_slope:+.2f}, p {r.p:.3g}, n {r.n_mice}" for _, r in MOD.iterrows()],
                    "caveats": ["Interaction estimated on 418 re-exposure blocks; age and exposure centred at their means, so main effects are evaluated at the average block.",
                                "Within-animal practice slopes vs start age use mice with >= 3 re-exposure blocks."]}]}
(SEC / "manifest_plasticity.json").write_text(json.dumps(man, indent=1, default=str))
