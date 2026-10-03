"""Within-session satiety vs time-on-task (S3_23).

The win-stay age gap grows through the session.  Two accounts: motivational (satiety: the more rewards a mouse has
already collected, the less it cares) or strategic / time-on-task (the gap grows with trial count regardless of
rewards).  Older mice are LESS accurate, so at the same trial number they have collected FEWER rewards: a satiety
account predicts a smaller gap late in the session, not a larger one.
  A/B  win-stay by trial number and by rewards collected so far, same mice earliest vs latest block (practice removed)
  C    the age gap within each trial-number bin, for trials with fewer vs more rewards collected so far
  D/E  median ITI and pause rate by trial number (engagement through the session)
  F    mixed model on block x cell means: win-stay ~ age x trial number + age x rewards so far + exposure + sex
Outputs: cache/satiety_*.csv, figures/S3_23_satiety.svg, manifest_satiety.json.
"""
from __future__ import annotations
import json, sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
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
MIN_CELL = 25
blocks = pd.read_csv(CACHE / "individual_block_scores.csv"); b = blocks[blocks["retrain"] >= 1]
cols = ["Mouse", "Session ID", "Date", "age_wk", "sex", "retrain", "Trial", "Decision", "Reward", "Target", "0_ITI"]
t = pd.read_parquet(CACHE / "trials_classified_marmoset_thresholds.parquet", columns=cols)
t = t[t["retrain"] >= 1].merge(b[["Mouse", "retrain"]], on=["Mouse", "retrain"]).sort_values(["Mouse", "retrain", "Date", "Session ID", "Trial"]).reset_index(drop=True)
c = t["Decision"].to_numpy(float); r = t["Reward"].to_numpy(float); sess = t["Session ID"].to_numpy()
def prev(a, lag=1):
    out = np.roll(a, lag).astype(float); out[np.roll(sess, lag) != sess] = np.nan; return out
c1, r1 = prev(c), prev(r); stay = np.where(np.isnan(c1), np.nan, (c == c1).astype(float))
t["win_stay"] = np.where(r1 == 1, stay, np.nan); t["iti"] = t["0_ITI"].where(t["0_ITI"] <= 60); t["pause"] = (t["0_ITI"] > 10).astype(float)
g = t.groupby("Session ID", sort=False); t["k"] = g.cumcount(); t["cumrew"] = g["Reward"].cumsum() - t["Reward"]
TB = [0, 100, 200, 300, 400, 10_000]; TL = ["1-100", "101-200", "201-300", "301-400", "401+"]
RB = [0, 40, 80, 120, 160, 100_000]; RL = ["0-39", "40-79", "80-119", "120-159", "160+"]
t["tbin"] = pd.cut(t["k"], TB, labels=TL, right=False); t["rbin"] = pd.cut(t["cumrew"], RB, labels=RL, right=False)
med = t.groupby("tbin", observed=True)["cumrew"].median(); t["rhalf"] = np.where(t["cumrew"] <= t["tbin"].map(med).astype(float), "fewer rewards so far", "more rewards so far")
log(f"{len(t):,} trials; median rewards-so-far per trial bin: " + ", ".join(f"{k}: {v:.0f}" for k, v in med.items()))

def cells(by, val, fn="mean"):
    agg = t.groupby(["Mouse", "retrain"] + by, observed=True)[val].agg([fn, "count"]).reset_index()
    agg = agg[agg["count"] >= MIN_CELL]; return agg.rename(columns={fn: "y"})
def mixed_raw(d, extra=""):
    d = d.dropna(subset=["y"]).merge(b[["Mouse", "retrain", "age_wk", "sex"]], on=["Mouse", "retrain"]); d["age10"] = d["age_wk"] / 10; d["exposure"] = d["retrain"].astype(float)
    return smf.mixedlm(f"y ~ age10 + exposure + C(sex){extra}", d, groups=d["Mouse"]).fit(reml=True, method=["lbfgs", "powell"]), d
def early_late(df, bins, bincol):
    """Same mice earliest vs latest block; practice effect removed per bin. Returns mean, sem tables (rows: early/late)."""
    out = {}
    for bn in bins:
        res, d = mixed_raw(df[df[bincol] == bn].copy()); d["y_adj"] = d["y"] - res.params["exposure"] * (d["exposure"] - 1); out[bn] = d[["Mouse", "retrain", "age_wk", "y_adj"]]
    rows = []
    for bn, d in out.items():
        cnt = d.groupby("Mouse").size(); d = d[d["Mouse"].isin(cnt[cnt >= 3].index)].sort_values(["Mouse", "age_wk"])
        e, l = d.groupby("Mouse").head(1), d.groupby("Mouse").tail(1)
        rows.append({"bin": bn, "n_mice": len(e), "early_mean": e["y_adj"].mean(), "early_sem": e["y_adj"].sem(), "late_mean": l["y_adj"].mean(), "late_sem": l["y_adj"].sem(),
                     "early_age": e["age_wk"].median(), "late_age": l["age_wk"].median()})
    return pd.DataFrame(rows).set_index("bin")
WS_T = early_late(cells(["tbin"], "win_stay"), TL, "tbin"); WS_R = early_late(cells(["rbin"], "win_stay"), RL, "rbin")
ITI_T = early_late(cells(["tbin"], "iti", "median"), TL, "tbin"); PAUSE_T = early_late(cells(["tbin"], "pause"), TL, "tbin")
# C: gap by trial bin, split by rewards so far (same mice earliest vs latest, raw within-mouse difference)
res_c, c2 = mixed_raw(cells(["tbin", "rhalf"], "win_stay")); c2["y_adj"] = c2["y"] - res_c.params["exposure"] * (c2["exposure"] - 1)
gap_rows = []
for (tb, rh), d in c2.groupby(["tbin", "rhalf"], observed=True):
    cnt = d.groupby("Mouse").size(); d = d[d["Mouse"].isin(cnt[cnt >= 3].index)].sort_values(["Mouse", "age_wk"])
    e = d.groupby("Mouse").head(1).set_index("Mouse")["y_adj"]; l = d.groupby("Mouse").tail(1).set_index("Mouse")["y_adj"]; diff = (l - e).dropna()
    gap_rows.append({"tbin": tb, "rhalf": rh, "n_mice": len(diff), "gap_mean": diff.mean(), "gap_sem": diff.sem()})
GAP = pd.DataFrame(gap_rows)
# F: mixed model with both moderators (block x tbin x rhalf cells)
cell = t.groupby(["Mouse", "retrain", "tbin", "rhalf"], observed=True).agg(y=("win_stay", "mean"), n=("win_stay", "count"), k_mean=("k", "mean"), cum_mean=("cumrew", "mean")).reset_index()
cell = cell[cell["n"] >= MIN_CELL].merge(b[["Mouse", "retrain", "age_wk", "sex"]], on=["Mouse", "retrain"])
cell["age10"] = cell["age_wk"] / 10; cell["exposure"] = cell["retrain"].astype(float)
cell["t100"] = (cell["k_mean"] - cell["k_mean"].mean()) / 100; cell["rew40"] = (cell["cum_mean"] - cell["cum_mean"].mean()) / 40; cell["age10c"] = cell["age10"] - cell["age10"].mean()
mF = smf.mixedlm("y ~ age10c * t100 + age10c * rew40 + exposure + C(sex)", cell, groups=cell["Mouse"]).fit(reml=True, method=["lbfgs", "powell"])
F = pd.DataFrame({"term": mF.params.index, "coef": mF.params.values, "p": mF.pvalues.values, "lo": mF.conf_int()[0].values, "hi": mF.conf_int()[1].values})
for df_, name in [(WS_T, "satiety_winstay_by_trialbin"), (WS_R, "satiety_winstay_by_rewardbin"), (ITI_T, "satiety_iti_by_trialbin"), (PAUSE_T, "satiety_pause_by_trialbin"), (GAP, "satiety_gap_by_trialbin_rewardhalf"), (F, "satiety_mixed_model")]:
    df_.to_csv(CACHE / f"{name}.csv")
pd.set_option("display.width", 220); print(WS_T.round(4)); print(WS_R.round(4)); print(GAP.round(4).to_string(index=False)); print(F.round(4).to_string(index=False))
ia_t = F.set_index("term").loc["age10c:t100"]; ia_r = F.set_index("term").loc["age10c:rew40"]

# ------------------------------------------------------------------ figure
EC, LC = "#2E86C1", "#C0392B"; TFS = ps.FS_LEGEND + 1
fig, axes = plt.subplots(2, 3, figsize=(18, 11.5), gridspec_kw={"wspace": 0.42, "hspace": 0.8}); fig.subplots_adjust(bottom=0.16, top=0.85)
def el(ax, tab, xlabel, ylabel):
    x = np.arange(len(tab))
    ax.errorbar(x, tab["early_mean"], yerr=tab["early_sem"], color=EC, marker="o", ms=ps.MS - 1, lw=ps.LW_LINE, capsize=3)
    ax.errorbar(x, tab["late_mean"], yerr=tab["late_sem"], color=LC, marker="o", ms=ps.MS - 1, lw=ps.LW_LINE, capsize=3)
    ax.set_xticks(x); ax.set_xticklabels(tab.index); ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
el(axes[0, 0], WS_T, "trial number within the session", "P(stay after a win)")
axes[0, 0].set_title("A  Win-stay by trial number:\n    the age gap opens up late\n    in the session", loc="left", fontsize=TFS)
el(axes[0, 1], WS_R, "rewards already collected in the session", "P(stay after a win)")
axes[0, 1].set_title("B  Win-stay by rewards collected\n    so far in the session", loc="left", fontsize=TFS)
ax = axes[0, 2]; x = np.arange(len(TL))
for rh, col, dx in [("fewer rewards so far", "#7FB3D5", -0.08), ("more rewards so far", "#1F618D", 0.08)]:
    gg = GAP[GAP["rhalf"] == rh].set_index("tbin").reindex(TL)
    ax.errorbar(x + dx, gg["gap_mean"], yerr=gg["gap_sem"], color=col, marker="o", ms=ps.MS - 1, lw=ps.LW_LINE, capsize=3, label=rh)
ax.axhline(0, color=ps.DARK, lw=1); ax.set_xticks(x); ax.set_xticklabels(TL); ax.set_xlabel("trial number within the session"); ax.set_ylabel("older minus younger\n(same mice)")
ax.set_title("C  At matched trial number the gap is\n    slightly larger when more rewards\n    have already been collected", loc="left", fontsize=TFS); ax.legend(frameon=False, fontsize=ps.FS_LEGEND - 3, loc="lower left")
el(axes[1, 0], ITI_T, "trial number within the session", "median inter-trial interval (s)")
axes[1, 0].set_title("D  Response timing through\n    the session", loc="left", fontsize=TFS)
el(axes[1, 1], PAUSE_T, "trial number within the session", "P(pause > 10 s)")
axes[1, 1].set_title("E  Pausing through the session:\n    older mice pause more early on", loc="left", fontsize=TFS)
ax = axes[1, 2]; terms = [("age10c:t100", "age x trial number\n(per 100 trials)"), ("age10c:rew40", "age x rewards so far\n(per 40 rewards)"), ("t100", "trial number alone"), ("rew40", "rewards so far alone"), ("age10c", "age alone (per 10 wk)")]
Fi = F.set_index("term"); yy = np.arange(len(terms))[::-1]
for i, (tm, lab) in zip(yy, terms):
    rr = Fi.loc[tm]; ax.plot([rr["lo"], rr["hi"]], [i, i], color=ps.DARK, lw=2.2); ax.plot(rr["coef"], i, "o", color=ps.DARK, ms=ps.MS, mfc=ps.DARK if rr["p"] < 0.05 else "white")
ax.axvline(0, color=ps.GREY, lw=1); ax.set_yticks(yy); ax.yaxis.tick_right(); ax.set_yticklabels([l for _, l in terms]); ax.set_xlabel("effect on P(stay after a win)")
ax.set_title(f"F  Model: the age gap grows with rewards\n    collected (p = {ia_r['p']:.3f}), not with trial\n    count at matched rewards (p = {ia_t['p']:.3f}, opposite sign)", loc="left", fontsize=TFS)
for a in axes.ravel(): ps.despine(a)
e_age, l_age = WS_T["early_age"].median(), WS_T["late_age"].median(); n_m = int(WS_T["n_mice"].max())
fig.legend(handles=[Line2D([], [], color=EC, marker="o", lw=ps.LW_LINE, label=f"{n_m} mice at their earliest re-exposure (median age {e_age:.0f} wk)"),
                    Line2D([], [], color=LC, marker="o", lw=ps.LW_LINE, label=f"the same mice at their latest (median age {l_age:.0f} wk)")],
           loc="upper center", bbox_to_anchor=(0.5, 0.975), ncol=2, frameon=False, fontsize=ps.FS_LEGEND)
fig.text(0.01, 0.003, f"A, B, D, E: practice effect removed per bin; mean ± SEM across mice; cells with >= {MIN_CELL} trials. C: within-mouse difference. F: mixed model on block x cell means "
         f"({len(cell)} cells, {cell['Mouse'].nunique()} mice), random intercept per mouse, filled = p < 0.05.", fontsize=ps.FS_ANNOT - 3, color=ps.GREY, va="bottom")
path = ps.save(fig, FIG / "S3_23_satiety.svg"); plt.close(fig); ps.assert_text_is_text(path); log(f"saved {path.name}")
man = {"scripts": [str(HERE / "build_section3_satiety.py")], "not_built": [], "notes": "within-session satiety vs time-on-task",
       "figures": [{"id": "S3_23", "file": str(path), "title": "Is the late-session win-stay deficit satiety or time on task?", "size_in": "18 x 11.5",
                    "description": "Same mice earliest vs latest block. A: win-stay by trial number. B: by rewards collected so far. C: older-minus-younger gap by trial number for trials with fewer vs more rewards collected. D-E: ITI and pausing through the session. F: mixed model with age x trial number and age x rewards-so-far interactions.",
                    "data_sources": ["cache/trials_classified_marmoset_thresholds.parquet", "cache/individual_block_scores.csv"],
                    "key_numbers": {"interaction_age_x_trialnumber": {"coef": float(ia_t["coef"]), "p": float(ia_t["p"])}, "interaction_age_x_rewards": {"coef": float(ia_r["coef"]), "p": float(ia_r["p"])},
                                    "winstay_by_trialbin": WS_T.round(4).to_dict("index"), "gap_by_trialbin_rewardhalf": GAP.round(4).to_dict("records")}}]}
(SEC / "manifest_satiety.json").write_text(json.dumps(man, indent=1, default=str)); log("manifest written")
