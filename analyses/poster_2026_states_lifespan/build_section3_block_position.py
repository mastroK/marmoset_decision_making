"""Section 3, point 5 -- where in the block does aging act?  Reversal dynamics vs steady state at matched exposure.

Per (mouse, retrain) block: P(high side) in block-position bins (trials 1-2, 3-5, 6-10, 11-20, 21+ after a
reversal) and trials-to-criterion per reversal (first position where the running 5-trial accuracy >= 0.8,
capped at 30).  Mixed model per bin: y ~ age10 + exposure + sex, mouse random intercept, y z-scored.
Figure S3_19: (left) age and exposure effects by block position; (right) reversal-aligned accuracy for
young / middle / old blocks at the first two re-exposures (matched exposure), mean +/- SEM across blocks.
"""
from __future__ import annotations
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.formula.api as smf
warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import poster_style as ps
ps.apply()
SEC = HERE / "section3_lifespan"; FIG, CACHE = SEC / "figures", SEC / "cache"
cols = ["Mouse", "Session ID", "age_wk", "sex", "retrain", "Trial", "blockTrial", "Decision", "Target", "Block ID"]
t = pd.read_parquet(CACHE / "trials_classified_marmoset_thresholds.parquet", columns=cols)
t = t[t.retrain >= 1].copy(); t["hit"] = (t.Decision == t.Target).astype(float)
BINS = [(1, 2), (3, 5), (6, 10), (11, 20), (21, 400)]; LAB = ["1-2", "3-5", "6-10", "11-20", "21+"]
t["pos_bin"] = pd.cut(t.blockTrial, [0, 2, 5, 10, 20, 400], labels=LAB)
blk = t.groupby(["Mouse", "retrain"]).agg(age_wk=("age_wk", "mean"), sex=("sex", "first"), n_trials=("Trial", "size")).reset_index()
pos = t.groupby(["Mouse", "retrain", "pos_bin"], observed=True)["hit"].mean().unstack("pos_bin").reset_index()
blk = blk.merge(pos, on=["Mouse", "retrain"])
# trials to criterion per reversal: running 5-trial accuracy >= 0.8 within each (session, Block ID)
t = t.sort_values(["Session ID", "Block ID", "blockTrial"])
g = t.groupby(["Session ID", "Block ID"], sort=False)
run = g["hit"].transform(lambda x: x.rolling(5, min_periods=5).mean())
t["crit"] = (run >= 0.8)
first = t[t.crit].groupby(["Mouse", "retrain", "Session ID", "Block ID"])["blockTrial"].min()
nblk = t.groupby(["Mouse", "retrain", "Session ID", "Block ID"]).size()
ttc = first.reindex(nblk.index).fillna(30).clip(upper=30)  # never reached -> 30 (cap)
ttc = ttc[nblk >= 10]  # blocks long enough to reach criterion
blk = blk.merge(ttc.groupby(["Mouse", "retrain"]).mean().rename("trials to criterion").reset_index(), on=["Mouse", "retrain"], how="left")
blk["age10"] = blk.age_wk / 10; blk["exposure"] = blk.retrain.astype(float)
MEAS = LAB + ["trials to criterion"]
rows = []
for m in MEAS:
    d = blk.dropna(subset=[m]).copy(); d["y"] = (d[m] - d[m].mean()) / d[m].std()
    r = smf.mixedlm("y ~ age10 + exposure + C(sex)", d, groups=d["Mouse"]).fit(reml=True, method=["lbfgs", "powell"]); ci = r.conf_int()
    rows.append({"measure": m, "age": r.params["age10"], "age_lo": ci.loc["age10", 0], "age_hi": ci.loc["age10", 1], "age_p": r.pvalues["age10"],
                 "exp": r.params["exposure"], "exp_lo": ci.loc["exposure", 0], "exp_hi": ci.loc["exposure", 1], "exp_p": r.pvalues["exposure"], "n": len(d), "mean": d[m].mean(), "sd": d[m].std()})
R = pd.DataFrame(rows); R.to_csv(CACHE / "block_position_models.csv", index=False)
pd.set_option("display.width", 200); print(R.round(3).to_string(index=False))

# reversal-aligned curves at matched exposure (retrain 1-2), age terciles
early = t[t.retrain <= 2]
ages = early.groupby(["Mouse", "retrain"])["age_wk"].mean()
q = ages.quantile([1 / 3, 2 / 3]).to_numpy()
def tercile(a): return "young" if a < q[0] else ("middle" if a < q[1] else "old")
ter = ages.map(tercile).rename("tercile").reset_index()
early = early.merge(ter, on=["Mouse", "retrain"])
curve = early[early.blockTrial <= 25].groupby(["tercile", "Mouse", "retrain", "blockTrial"])["hit"].mean().reset_index()
agg = curve.groupby(["tercile", "blockTrial"])["hit"].agg(["mean", "sem", "size"]).reset_index()
rng_ter = ages.groupby(ages.map(tercile)).agg(["min", "max", "size"]).round(0)
print(rng_ter)

fig, (axL, axR) = plt.subplots(1, 2, figsize=(13, 6.2), gridspec_kw={"width_ratios": [1.1, 1], "wspace": 0.4})
x = np.arange(len(MEAS))
for i, (_, r) in enumerate(R.iterrows()):
    axL.plot([i - 0.15, i - 0.15], [r.age_lo, r.age_hi], color=ps.DARK, lw=2.2)
    axL.plot(i - 0.15, r.age, "o", ms=11, color=ps.DARK if r.age_p < 0.05 else "white", markeredgecolor=ps.DARK, markeredgewidth=2, zorder=4)
    axL.plot([i + 0.15, i + 0.15], [r.exp_lo, r.exp_hi], color=ps.SPECIES_COLORS["mouse"], lw=2.2)
    axL.plot(i + 0.15, r.exp, "s", ms=10, color=ps.SPECIES_COLORS["mouse"] if r.exp_p < 0.05 else "white", markeredgecolor=ps.SPECIES_COLORS["mouse"], markeredgewidth=2, zorder=4)
axL.axhline(0, color=ps.LIGHT_GREY, lw=1.2); axL.set_xticks(x); axL.set_xticklabels([f"trials {m}" if m[0].isdigit() else m for m in MEAS], rotation=25, ha="right", fontsize=ps.FS_TICK - 1)
axL.set_ylabel("effect size (SD)"); axL.set_title("Effects by position after a reversal", fontsize=ps.FS_LABEL - 2, pad=8)
axL.legend(handles=[Line2D([], [], marker="o", ls="none", ms=10, color=ps.DARK, label="age (per 10 wk, exposure fixed)"),
                    Line2D([], [], marker="s", ls="none", ms=9, color=ps.SPECIES_COLORS["mouse"], label="one re-exposure (age fixed)")], loc="upper left", fontsize=ps.FS_TICK - 2, handlelength=1.2)
colors = {"young": "#1ABC9C", "middle": "#7F8C8D", "old": "#8E44AD"}
for terc in ["young", "middle", "old"]:
    a = agg[agg.tercile == terc]; lab = f"{terc}: {int(rng_ter.loc[terc, 'min'])}-{int(rng_ter.loc[terc, 'max'])} wk ({int(rng_ter.loc[terc, 'size'])} blocks)"
    axR.plot(a.blockTrial, a["mean"], color=colors[terc], lw=ps.LW_LINE, label=lab); axR.fill_between(a.blockTrial, a["mean"] - a["sem"], a["mean"] + a["sem"], color=colors[terc], alpha=0.2, linewidths=0)
axR.axhline(0.5, color=ps.LIGHT_GREY, lw=1, ls=":"); axR.set_xlabel("Trials after reversal"); axR.set_ylabel("P(high side)")
axR.set_title("Reversal-aligned, re-exposures 1-2", fontsize=ps.FS_LABEL - 2, pad=8); axR.legend(fontsize=ps.FS_TICK - 3, loc="lower right", handlelength=1.4)
fig.tight_layout()
p19 = ps.save(fig, FIG / "S3_19_block_position.svg"); plt.close(fig); ps.assert_text_is_text(p19); print("saved", p19.name)
man = {"scripts": [str(HERE / "build_section3_block_position.py")], "not_built": [], "notes": "where in the block aging acts",
       "figures": [{"id": "S3_19", "file": str(p19), "title": "Aging acts in steady state, not at the reversal", "size_in": "13 x 6.2",
                    "description": "Left: mixed-model age and exposure effects on P(high side) in block-position bins and on trials-to-criterion. Right: reversal-aligned accuracy for age terciles among first- and second-re-exposure blocks.",
                    "data_sources": [str(CACHE / "trials_classified_marmoset_thresholds.parquet")],
                    "key_numbers": [f"{r.measure}: age {r.age:+.2f} SD/10 wk (p {r.age_p:.3g}); exposure {r.exp:+.2f} SD (p {r.exp_p:.3g}); n {r.n}" for _, r in R.iterrows()] + [f"terciles: {rng_ter.to_dict()}"],
                    "caveats": ["Trials-to-criterion = first position with running 5-trial accuracy >= 0.8, capped at 30 for blocks that never reach it (blocks with < 10 trials excluded).",
                                "Right panel is descriptive (not exposure-adjusted beyond restricting to re-exposures 1-2)."]}]}
(SEC / "manifest_position.json").write_text(json.dumps(man, indent=1, default=str))
