"""Which measure, and which part of a retrain block, best tracks a single animal across its lifespan?

For every (mouse, retrain) block with >= 10 sessions we score three windows -- the FIRST 5 sessions
(re-acquisition), the LAST 5 (stabilised) and ALL sessions -- on a set of behavioural measures, then ask:

  1. Trait-ness   ICC(1): share of variance that is between mice (stable individual differences).
  2. Trajectories per-mouse OLS slope vs age (>= 3 blocks at retrain >= 1): median slope, % positive, Wilcoxon
                  vs 0, split-half reliability of slopes (odd vs even blocks, Spearman across mice) and a
                  permutation test on the spread of slopes (ages shuffled within mouse): are individual
                  trajectories real, or noise around a flat mean?
  3. Re-acquisition cost = first5 - last5 per block, same analyses.

Output: cache/within_animal_tracking_summary.csv (+ printed table).  Reads the Section 3 classified cache.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
RNG = np.random.default_rng(42)
MIN_SESS_BLOCK = 10
WIN = 5
MIN_BLOCKS_SLOPE = 3

cols = ["Mouse", "Session ID", "Date", "age_wk", "sex", "retrain", "Trial", "blockTrial", "Decision", "Reward",
        "Target", "Switch", "0_ITI", "0_trialDuration", "Behavioral_State"]
t = pd.read_parquet(CACHE / "trials_classified_marmoset_thresholds.parquet", columns=cols)
t = t.sort_values(["Mouse", "retrain", "Date", "Session ID", "Trial"]).reset_index(drop=True)

# session rank within (mouse, retrain)
sess = t.drop_duplicates(["Mouse", "retrain", "Session ID"])[["Mouse", "retrain", "Session ID"]].copy()
sess["rank"] = sess.groupby(["Mouse", "retrain"]).cumcount() + 1
sess["n_sess"] = sess.groupby(["Mouse", "retrain"])["rank"].transform("max")
t = t.merge(sess, on=["Mouse", "retrain", "Session ID"], how="left")
t = t[t["n_sess"] >= MIN_SESS_BLOCK].copy()
t["window"] = np.select([t["rank"] <= WIN, t["rank"] > t["n_sess"] - WIN], ["first5", "last5"], default="middle")

# trial-level derived quantities
g = t.groupby("Session ID", sort=False)
prev_dec, prev_rew = g["Decision"].shift(1), g["Reward"].shift(1)
t["stay"] = (t["Decision"] == prev_dec).astype(float)
t.loc[prev_dec.isna(), "stay"] = np.nan
t["win_stay"] = np.where(prev_rew == 1, t["stay"], np.nan)
t["lose_switch"] = np.where(prev_rew == 0, 1 - t["stay"], np.nan)
t["p_high"] = (t["Decision"] == t["Target"]).astype(float)
t["post_rev_acc"] = np.where(t["blockTrial"].between(2, 6), t["p_high"], np.nan)
t["iti"] = t["0_ITI"].where(t["0_ITI"] <= 60)
t["exploit"] = (t["Behavioral_State"] == "Exploitation").astype(float)
t["bias"] = t["Behavioral_State"].isin(["Left Bias", "Right Bias"]).astype(float)
t["directed"] = (t["Behavioral_State"] == "Directed Exploration").astype(float)
t.loc[t["Behavioral_State"] == "Unknown", ["exploit", "bias", "directed"]] = np.nan

MEASURES = {
    "accuracy P(high)": ("p_high", "mean"), "switch rate": ("Switch", "mean"),
    "win-stay": ("win_stay", "mean"), "lose-switch": ("lose_switch", "mean"),
    "post-reversal acc (trials 2-6)": ("post_rev_acc", "mean"),
    "Exploitation occupancy": ("exploit", "mean"), "Bias occupancy": ("bias", "mean"),
    "Directed-explore occupancy": ("directed", "mean"),
    "median ITI (s)": ("iti", "median"), "median trial duration (s)": ("0_trialDuration", "median"),
}


def score(df: pd.DataFrame) -> pd.DataFrame:
    agg = {k: (c, f) for k, (c, f) in MEASURES.items()}
    agg["age_wk"] = ("age_wk", "mean"); agg["sex"] = ("sex", "first"); agg["n_trials"] = ("Trial", "size")
    return df.groupby(["Mouse", "retrain"]).agg(**agg).reset_index()


blocks = {w: score(t[t["window"] == w]) for w in ["first5", "last5"]}
blocks["all"] = score(t)
cost = blocks["first5"].merge(blocks["last5"], on=["Mouse", "retrain"], suffixes=("_f", "_l"))
cost_df = cost[["Mouse", "retrain"]].copy()
for m in MEASURES:
    cost_df[m] = cost[f"{m}_f"] - cost[f"{m}_l"]
cost_df["age_wk"] = cost[["age_wk_f", "age_wk_l"]].mean(axis=1); cost_df["sex"] = cost["sex_f"]
blocks["first5-last5"] = cost_df


def icc1(df: pd.DataFrame, m: str) -> float:
    d = df.dropna(subset=[m])
    grp = d.groupby("Mouse")[m]
    n_i = grp.size(); n_i = n_i[n_i >= 2]
    d = d[d["Mouse"].isin(n_i.index)]
    if d["Mouse"].nunique() < 5:
        return np.nan
    grand = d[m].mean(); means = d.groupby("Mouse")[m].mean(); n_i = d.groupby("Mouse").size()
    ssb = float((n_i * (means - grand) ** 2).sum()); ssw = float(((d[m] - d["Mouse"].map(means)) ** 2).sum())
    k = len(d["Mouse"].unique()); N = len(d)
    msb, msw = ssb / (k - 1), ssw / (N - k)
    k0 = (N - (n_i ** 2).sum() / N) / (k - 1)
    return (msb - msw) / (msb + (k0 - 1) * msw)


def slopes(df: pd.DataFrame, m: str, idx=None) -> pd.Series:
    d = df.dropna(subset=[m, "age_wk"])
    d = d[d["retrain"] >= 1]
    out = {}
    for mouse, gm in d.groupby("Mouse"):
        if idx is not None:
            gm = gm.sort_values("age_wk").iloc[idx]
        if len(gm) < MIN_BLOCKS_SLOPE or gm["age_wk"].nunique() < MIN_BLOCKS_SLOPE:
            continue
        out[mouse] = np.polyfit(gm["age_wk"] / 10.0, gm[m], 1)[0]  # per 10 weeks
    return pd.Series(out, dtype=float)


def trajectory_stats(df: pd.DataFrame, m: str, n_perm: int = 300) -> dict:
    s = slopes(df, m)
    if len(s) < 8:
        return {"n_mice_slopes": len(s)}
    res = {"n_mice_slopes": int(len(s)), "median_slope_per10wk": float(s.median()),
           "pct_positive": float((s > 0).mean() * 100),
           "wilcoxon_p": float(stats.wilcoxon(s).pvalue)}
    # split-half reliability of individual slopes (odd vs even blocks in age order)
    s_odd = slopes(df, m, idx=slice(0, None, 2)); s_even = slopes(df, m, idx=slice(1, None, 2))
    common = s_odd.index.intersection(s_even.index)
    if len(common) >= 8:
        rho, p = stats.spearmanr(s_odd[common], s_even[common])
        res.update({"splithalf_rho": float(rho), "splithalf_p": float(p), "n_splithalf": int(len(common))})
    # permutation: shuffle ages within mouse -> null spread of slopes
    d = df.dropna(subset=[m, "age_wk"]); d = d[d["retrain"] >= 1]
    real_sd = float(s.std())
    null = []
    for _ in range(n_perm):
        dp = d.copy()
        dp["age_wk"] = dp.groupby("Mouse")["age_wk"].transform(lambda x: RNG.permutation(x.to_numpy()))
        null.append(slopes(dp, m).std())
    null = np.array(null)
    res.update({"slope_sd_real": real_sd, "slope_sd_null_median": float(np.median(null)),
                "perm_p_individual_trajectories": float((null >= real_sd).mean())})
    return res


rows = []
for w, df in blocks.items():
    for m in MEASURES:
        r = {"window": w, "measure": m, "n_blocks": int(df[m].notna().sum()), "n_mice": int(df.loc[df[m].notna(), "Mouse"].nunique()),
             "ICC_between_mice": icc1(df[df["retrain"] >= 1], m)}
        r.update(trajectory_stats(df, m))
        rows.append(r)
res = pd.DataFrame(rows)
res.to_csv(CACHE / "within_animal_tracking_summary.csv", index=False)
for w in ["first5", "last5", "all", "first5-last5"]:
    df = blocks[w]
    df.to_csv(CACHE / f"block_scores_{w.replace('-', '_minus_')}.csv", index=False)

pd.set_option("display.width", 220); pd.set_option("display.max_columns", 20)
show = res[["window", "measure", "n_mice", "ICC_between_mice", "n_mice_slopes", "median_slope_per10wk", "pct_positive",
            "wilcoxon_p", "splithalf_rho", "splithalf_p", "perm_p_individual_trajectories"]].copy()
for c in ["ICC_between_mice", "median_slope_per10wk", "splithalf_rho"]:
    show[c] = show[c].round(3)
for c in ["wilcoxon_p", "splithalf_p", "perm_p_individual_trajectories"]:
    show[c] = show[c].round(4)
print(f"blocks with >= {MIN_SESS_BLOCK} sessions: {len(blocks['all'])} ({blocks['all']['Mouse'].nunique()} mice); "
      f"retrain>=1 blocks: {(blocks['all']['retrain'] >= 1).sum()}")
print(show.to_string(index=False))
