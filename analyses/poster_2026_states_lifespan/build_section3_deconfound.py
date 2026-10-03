"""Section 3 -- separating AGE from TASK EXPOSURE (retrain number).

Within one animal age and exposure are perfectly collinear (every re-exposure happens later), so the
separation has to come from BETWEEN animals: cohorts started the task at different ages (PT males 5-16 wk,
Female_aging / young cohorts 2-6 months, KM males ~20 / 57 / 78 / 95 wk), so at a fixed re-exposure number
ages spread widely and at a fixed age exposure counts spread.

1. Identifiability: correlation of age and exposure across blocks; spread of age within each exposure level.
2. Mixed model per measure (blocks with retrain >= 1; y z-scored across blocks):
       y ~ age/10wk + exposure + sex, random intercept per mouse
   vs the naive model  y ~ age/10wk + sex.  Coefficients in SD units with 95 % CI.
3. Model-free views: (a) matched exposure -- first re-exposure (retrain 1) only, value vs age, one block per
   mouse; (b) matched age -- a 30-wk age band chosen to contain the most exposure levels, value vs exposure.

Figures: S3_13 coefficient plot (age | exposure vs exposure | age, all selected measures);
         S3_14 matched-exposure and matched-age scatters for four headline measures.
Inputs: section3_lifespan/cache/individual_block_scores.csv, individual_measure_screen.csv.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import poster_style as ps  # noqa: E402

ps.apply()
SEC = HERE / "section3_lifespan"; FIG, CACHE = SEC / "figures", SEC / "cache"
SEX_LABEL = {"M": "Male", "F": "Female"}

blocks = pd.read_csv(CACHE / "individual_block_scores.csv")
screen = pd.read_csv(CACHE / "individual_measure_screen.csv")
selected = screen.loc[screen["selected"], "measure"].tolist()
MEASURES = selected + [m for m in ["median ITI (s)", "LR reward weight lag 1", "LR choice weight lag 1"] if m not in selected]
FAMILY = dict(zip(screen["measure"], screen["family"]))
FAM_COLORS = {"performance": "#2C3E50", "strategy": "#8E44AD", "states": "#1ABC9C", "model": "#E67E22", "timing / engagement": "#7F8C8D"}

b = blocks[blocks["retrain"] >= 1].copy()
b["age10"] = b["age_wk"] / 10.0
b["exposure"] = b["retrain"].astype(float)

# ---------------------------------------------------------------- 1. identifiability
r_age_exp = float(np.corrcoef(b["age10"], b["exposure"])[0, 1])
spread = b.groupby("retrain")["age_wk"].agg(["count", "min", "median", "max", "std"]).round(1)
vif = 1.0 / (1.0 - r_age_exp ** 2)
print(f"blocks (retrain>=1): {len(b)}, mice {b['Mouse'].nunique()}; r(age, exposure) = {r_age_exp:.3f}, VIF = {vif:.2f}")
print(spread.to_string())


# ---------------------------------------------------------------- 2. mixed models
def fit_models(df: pd.DataFrame, m: str) -> dict:
    d = df.dropna(subset=[m, "age10", "exposure", "sex"]).copy()
    d["y"] = (d[m] - d[m].mean()) / d[m].std()
    out = {"measure": m, "family": FAMILY.get(m, "model"), "n_blocks": int(len(d)), "n_mice": int(d["Mouse"].nunique())}
    try:
        full = smf.mixedlm("y ~ age10 + exposure + C(sex)", d, groups=d["Mouse"]).fit(reml=True, method=["lbfgs", "powell"])
        naive = smf.mixedlm("y ~ age10 + C(sex)", d, groups=d["Mouse"]).fit(reml=True, method=["lbfgs", "powell"])
    except Exception as exc:  # noqa: BLE001
        out["error"] = str(exc)[:120]; return out
    for tag, res in [("age_adj", (full, "age10")), ("exp_adj", (full, "exposure")), ("age_naive", (naive, "age10"))]:
        r, term = res
        ci = r.conf_int().loc[term]
        out.update({f"{tag}_beta": float(r.params[term]), f"{tag}_lo": float(ci[0]), f"{tag}_hi": float(ci[1]), f"{tag}_p": float(r.pvalues[term])})
    out["sex_beta_F_vs_M"] = float(full.params.get("C(sex)[T.M]", np.nan)) * -1 if "C(sex)[T.M]" in full.params else float(full.params.get("C(sex)[T.F]", np.nan))
    out["mouse_var"] = float(full.cov_re.iloc[0, 0]); out["resid_var"] = float(full.scale)
    return out


res = pd.DataFrame([fit_models(b, m) for m in MEASURES])
res["age_sign_flips"] = np.sign(res["age_adj_beta"]) != np.sign(res["age_naive_beta"])
res.to_csv(CACHE / "deconfound_mixed_models.csv", index=False)
pd.set_option("display.width", 220)
print(res[["measure", "n_mice", "age_naive_beta", "age_adj_beta", "age_adj_p", "exp_adj_beta", "exp_adj_p"]].round(3).to_string(index=False))


def finish(fig, name):
    path = ps.save(fig, FIG / f"{name}.svg"); plt.close(fig); ps.assert_text_is_text(path); print("saved", path.name); return path


# ---------------------------------------------------------------- S3_13 coefficient plot
r2 = res.dropna(subset=["age_adj_beta"]).copy()
r2["order"] = r2["measure"].map({m: i for i, m in enumerate(MEASURES)})
r2 = r2.sort_values("order", ascending=False).reset_index(drop=True)
fig, axes = plt.subplots(1, 2, figsize=(12.5, 12), sharey=True, gridspec_kw={"wspace": 0.08})
y = np.arange(len(r2))
for ax, tag, title in [(axes[0], "age", "Age effect\n(per 10 weeks, exposure held fixed)"), (axes[1], "exp", "Exposure effect\n(per re-exposure, age held fixed)")]:
    for i, (_, r) in enumerate(r2.iterrows()):
        col = FAM_COLORS[r["family"]]
        if tag == "age":
            ax.plot(r["age_naive_beta"], i + 0.22, marker="o", ms=7, color="white", markeredgecolor=col, markeredgewidth=1.5, ls="none", zorder=3)
        beta, lo, hi, p = r[f"{tag}_adj_beta"], r[f"{tag}_adj_lo"], r[f"{tag}_adj_hi"], r[f"{tag}_adj_p"]
        ax.plot([lo, hi], [i, i], color=col, lw=2.4, alpha=0.8, zorder=2)
        ax.plot(beta, i, marker="o", ms=12, color=col if p < 0.05 else "white", markeredgecolor=col, markeredgewidth=2, ls="none", zorder=4)
    ax.axvline(0, color=ps.DARK, lw=1.2)
    ax.set_title(title, pad=10, fontsize=ps.FS_LABEL)
    ax.set_xlabel("effect size (SD of the measure)")
    ax.grid(axis="x", color="#eeeeee", lw=1)
lim = float(np.nanmax(np.abs(r2[["age_adj_lo", "age_adj_hi", "exp_adj_lo", "exp_adj_hi", "age_naive_beta"]].to_numpy()))) * 1.1
for ax in axes:
    ax.set_xlim(-lim, lim)
axes[0].set_yticks(y); axes[0].set_yticklabels(r2["measure"], fontsize=ps.FS_TICK - 1)
handles = [Line2D([], [], marker="o", ls="none", ms=11, color=c, label=f) for f, c in FAM_COLORS.items()]
handles += [Line2D([], [], marker="o", ls="none", ms=11, color="white", markeredgecolor=ps.DARK, markeredgewidth=2, label="open: p ≥ 0.05"),
            Line2D([], [], marker="o", ls="none", ms=7, color="white", markeredgecolor=ps.DARK, markeredgewidth=1.5, label="small open: naive age-only slope")]
fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.005), handlelength=1.2, columnspacing=1.5)
fig.suptitle(f"Age and task exposure separated: mixed model, {b['Mouse'].nunique()} mice, {len(b)} re-exposure blocks\n"
             f"(random intercept per mouse, sex as covariate; r(age, exposure) across blocks = {r_age_exp:.2f})", y=1.0, fontsize=ps.FS_TITLE - 2)
fig.tight_layout(rect=[0, 0.02, 1, 0.94]); fig.subplots_adjust(bottom=0.19)
p13 = finish(fig, "S3_13_age_vs_exposure_effects")

# ---------------------------------------------------------------- S3_14 matched views
HEAD = ["accuracy", "Bias occupancy (L+R)", "Exploitation occupancy", "sticky-Q κ"]
YL = {"accuracy": "P(high side)", "Bias occupancy (L+R)": "Bias occupancy", "Exploitation occupancy": "Exploitation occ.", "sticky-Q κ": "sticky-Q κ"}
SHORT = {"accuracy": "Accuracy", "Bias occupancy (L+R)": "Side bias", "Exploitation occupancy": "Exploitation", "sticky-Q κ": "Choice stickiness κ"}
first = b[b["retrain"] == 1]
# matched-age band: 30-wk window containing the most exposure levels with >= 6 blocks
best = None
for lo in range(10, 110, 5):
    w = b[(b["age_wk"] >= lo) & (b["age_wk"] < lo + 30)]
    levels = (w.groupby("retrain").size() >= 6).sum()
    score = (levels, len(w))
    if best is None or score > best[0]:
        best = (score, lo, w)
(_, band_lo, band) = best
band_hi = band_lo + 30
print(f"matched-age band: {band_lo}-{band_hi} wk, {len(band)} blocks, exposure levels: {band.groupby('retrain').size().to_dict()}")

fig, axes = plt.subplots(2, 4, figsize=(13, 8.6))
for j, m in enumerate(HEAD):
    ax = axes[0, j]
    d = first.dropna(subset=[m])
    for sx in ["M", "F"]:
        g = d[d.sex == sx]
        ax.scatter(g["age_wk"], g[m], s=48, color=ps.SEX_COLORS[sx], alpha=0.7, linewidths=0, zorder=3)
    if len(d) >= 10:
        k, c0 = np.polyfit(d["age_wk"], d[m], 1); xx = np.linspace(d["age_wk"].min(), d["age_wk"].max(), 50)
        ax.plot(xx, k * xx + c0, color=ps.DARK, lw=ps.LW_LINE, zorder=4)
        rho, p = stats.spearmanr(d["age_wk"], d[m])
        ax.text(0.03, 0.97, f"ρ = {rho:+.2f}{'*' if p < 0.05 else ''}\nn = {len(d)}", transform=ax.transAxes, va="top", fontsize=ps.FS_ANNOT - 2)
    ax.set_title(SHORT[m], fontsize=ps.FS_LABEL - 2, pad=6); ax.set_xlabel("Age (weeks)"); ax.set_ylabel(YL[m], fontsize=ps.FS_TICK)
    ax = axes[1, j]
    d = band.dropna(subset=[m])
    jit = (np.random.default_rng(1).uniform(-0.18, 0.18, len(d)))
    for sx in ["M", "F"]:
        msk = (d.sex == sx).to_numpy()
        ax.scatter(d["retrain"].to_numpy()[msk] + jit[msk], d[m].to_numpy()[msk], s=40, color=ps.SEX_COLORS[sx], alpha=0.55, linewidths=0, zorder=2)
    mean = d.groupby("retrain")[m].agg(["mean", "sem", "size"]); mean = mean[mean["size"] >= 4]
    ax.errorbar(mean.index, mean["mean"], yerr=mean["sem"], color=ps.DARK, lw=ps.LW_LINE, marker="o", ms=9, capsize=4, zorder=4)
    rho, p = stats.spearmanr(d["retrain"], d[m])
    ax.text(0.03, 0.97, f"ρ = {rho:+.2f}{'*' if p < 0.05 else ''}\nn = {len(d)}", transform=ax.transAxes, va="top", fontsize=ps.FS_ANNOT - 2)
    ax.set_xlabel("Re-exposure #"); ax.set_ylabel(YL[m], fontsize=ps.FS_TICK); ax.set_xticks(sorted(d["retrain"].unique()))
fig.text(0.01, 0.975, "Matched exposure: first re-exposure only, one block per mouse", fontsize=ps.FS_LABEL, fontweight="bold", ha="left", va="top")
fig.text(0.01, 0.50, f"Matched age: blocks from mice aged {band_lo}-{band_hi} weeks", fontsize=ps.FS_LABEL, fontweight="bold", ha="left", va="top")
handles = [Line2D([], [], marker="o", ls="none", ms=9, color=ps.SEX_COLORS[s], label=SEX_LABEL[s]) for s in ["M", "F"]]
fig.legend(handles=handles, loc="upper right", ncol=2, bbox_to_anchor=(0.99, 0.995))
fig.tight_layout(h_pad=5.5, w_pad=2.4, rect=[0, 0, 1, 0.94])
p14 = finish(fig, "S3_14_matched_exposure_and_age")

# ---------------------------------------------------------------- manifest
keys = []
for _, r in res.dropna(subset=["age_adj_beta"]).iterrows():
    keys.append(f"{r['measure']}: age {r['age_adj_beta']:+.2f} SD/10wk (p {r['age_adj_p']:.3g}) | exposure {r['exp_adj_beta']:+.2f} SD/re-exposure (p {r['exp_adj_p']:.3g}) | naive age {r['age_naive_beta']:+.2f}")
manifest = {"inputs": [str(CACHE / "individual_block_scores.csv")], "r_age_exposure": r_age_exp, "vif": vif, "age_spread_by_exposure": spread.to_dict(orient="index"),
            "matched_age_band_wk": [band_lo, band_hi], "scripts": [str(HERE / "build_section3_deconfound.py")], "not_built": [], "notes": "age vs exposure deconfounding",
            "figures": [
                {"id": "S3_13", "file": str(p13), "title": "Age and exposure effects separated", "size_in": "12.5 x 11",
                 "description": "Per measure (z-scored across blocks): mixed-model effect of age per 10 weeks with exposure held fixed (left) and of one re-exposure with age held fixed (right), 95 % CI, random intercept per mouse, sex covariate; small open marker = naive age-only slope.",
                 "data_sources": [str(CACHE / "individual_block_scores.csv")], "key_numbers": keys,
                 "caveats": ["Separation relies on between-cohort differences in start age; cohort, sex and schedule covary (KM = males, Female_aging mostly female, PT = young males at retrain 0 only, so PT contributes nothing here).",
                             "Exposure entered linearly over re-exposures 1-6; retrain 0 (acquisition) excluded.", "Individual (within-animal) slopes cannot be deconfounded: age and exposure are collinear within a mouse."]},
                {"id": "S3_14", "file": str(p14), "title": "Matched exposure and matched age", "size_in": "13 x 7.6",
                 "description": f"Top: first re-exposure only (one block per mouse), value vs age with OLS line and Spearman rho. Bottom: blocks from mice aged {band_lo}-{band_hi} weeks, value vs re-exposure number, mean ± SEM per level.",
                 "data_sources": [str(CACHE / "individual_block_scores.csv")], "key_numbers": [f"matched-age band {band_lo}-{band_hi} wk: {len(band)} blocks; exposure levels {band.groupby('retrain').size().to_dict()}", f"first re-exposure blocks: {len(first)} mice"],
                 "caveats": ["Model-free views; sex/cohort still covary with age in the top row."]}]}
(SEC / "manifest_deconfound.json").write_text(json.dumps(manifest, indent=1, default=str))
