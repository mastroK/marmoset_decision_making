"""Section 3 -- each animal ages individually: candidate screen + per-animal trajectory figures.

Unit of analysis = one (mouse, retrain) block scored on ALL its 80-20 sessions (the earlier window check,
explore_within_animal_tracking.py, showed the first-5-session window and the re-acquisition cost are
unreliable at the individual level, while the stabilised / whole-block scores are).

1. Score ~35 candidate measures per block (performance, strategy, states, models, timing/engagement).
2. For each: ICC(1) between mice; per-mouse OLS slope vs age (>= 3 blocks at retrain >= 1); split-half
   reliability of slopes (odd vs even blocks in age order, Spearman across mice); permutation null for the
   spread of slopes (ages shuffled within mouse); group-level median slope / % positive / Wilcoxon.
3. Select measures whose individual trajectories are reliable (split-half p < 0.05, ICC >= 0.3), rank by rho.
4. Figures: S3_09 candidate screen; S3_10 odd-vs-even slope scatter for the top measures; S3_11 trajectory
   fingerprint heatmap (mice x measures, z-scored validated slopes); S3_12 example animals.

Outputs -> section3_lifespan/figures/S3_09..S3_12 (+png), section3_lifespan/cache/individual_*.csv,
section3_lifespan/manifest_individual.json.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import leaves_list, linkage

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import poster_style as ps  # noqa: E402

ps.apply()
SEC = HERE / "section3_lifespan"
FIG, CACHE = SEC / "figures", SEC / "cache"
RNG = np.random.default_rng(7)
MIN_SESS, MIN_BLOCKS, N_PERM = 5, 3, 200
SEX_LABEL = {"M": "Male", "F": "Female"}
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


# ============================================================================ 1. trials
cols = ["Mouse", "Session ID", "Date", "age_wk", "sex", "retrain", "Trial", "blockTrial", "Decision", "Reward",
        "Target", "Switch", "0_ITI", "0_trialDuration", "Block ID", "Behavioral_State"]
t = pd.read_parquet(CACHE / "trials_classified_marmoset_thresholds.parquet", columns=cols)
t = t.sort_values(["Mouse", "retrain", "Date", "Session ID", "Trial"]).reset_index(drop=True)
n_sess = t.groupby(["Mouse", "retrain"])["Session ID"].transform("nunique")
t = t[n_sess >= MIN_SESS].copy()
log(f"trials {len(t):,}; blocks {t.groupby(['Mouse', 'retrain']).ngroups}; mice {t['Mouse'].nunique()}")

g = t.groupby("Session ID", sort=False)
prev_dec, prev_rew = g["Decision"].shift(1), g["Reward"].shift(1)
prev2_dec, prev2_rew = g["Decision"].shift(2), g["Reward"].shift(2)
t["stay"] = np.where(prev_dec.isna(), np.nan, (t["Decision"] == prev_dec).astype(float))
t["win_stay"] = np.where(prev_rew == 1, t["stay"], np.nan)
t["lose_switch"] = np.where(prev_rew == 0, 1 - t["stay"], np.nan)
aa = (prev_rew == 0) & (prev2_rew == 0) & (prev_dec == prev2_dec)
t["switch_aa"] = np.where(aa, 1 - t["stay"], np.nan)
t["p_high"] = (t["Decision"] == t["Target"]).astype(float)
t["post_rev_acc"] = np.where(t["blockTrial"].between(2, 6), t["p_high"], np.nan)
t["late_acc"] = np.where(t["blockTrial"] >= 12, t["p_high"], np.nan)
t["iti"] = t["0_ITI"].where(t["0_ITI"] <= 60)
t["pause"] = (t["0_ITI"] > 10).astype(float)
t["iti_post_err"] = np.where(prev_rew == 0, t["iti"], np.nan)
t["iti_post_rew"] = np.where(prev_rew == 1, t["iti"], np.nan)
st = t["Behavioral_State"]
for name, lab in [("exploit", "Exploitation"), ("directed", "Directed Exploration"), ("random", "Random Exploration"),
                  ("lbias", "Left Bias"), ("rbias", "Right Bias")]:
    t[name] = np.where(st == "Unknown", np.nan, (st == lab).astype(float))
t["bias"] = t["lbias"] + t["rbias"]
t["dev"] = np.where(st == "Unknown", np.nan, np.abs(t["Decision"] - t["Target"]))  # placeholder, replaced below
# choice deviation from the block-expected side: |P(right in window) - expected|; use the cached rolling value
t["dev"] = pd.read_parquet(CACHE / "trials_classified_marmoset_thresholds.parquet", columns=["Choice_Deviation"])\
    .loc[t.index, "Choice_Deviation"].abs()
# state transitions and bouts (within session, known states only)
known = st != "Unknown"
prev_state = g["Behavioral_State"].shift(1)
t["state_change"] = np.where(known & prev_state.notna() & (prev_state != "Unknown"), (st != prev_state).astype(float), np.nan)
# per-session mean bout length of Exploitation / exploration = trials in state / number of bouts entered
t["explore"] = t["directed"].fillna(0) + t["random"].fillna(0)
t["exploit_bout_start"] = ((t["exploit"] == 1) & (prev_state != "Exploitation")).astype(float)
t["explore_bout_start"] = ((t["explore"] == 1) & ~prev_state.isin(["Directed Exploration", "Random Exploration"])).astype(float)
# run length of same-side choices: count run starts
t["run_start"] = np.where(prev_dec.isna(), 1.0, (t["Decision"] != prev_dec).astype(float))


# ============================================================================ 2. per-block scores
def block_scores(df: pd.DataFrame) -> pd.DataFrame:
    key = ["Mouse", "retrain"]
    out = df.groupby(key).agg(
        age_wk=("age_wk", "mean"), sex=("sex", "first"), n_trials=("Trial", "size"), n_sess=("Session ID", "nunique"),
        **{"accuracy": ("p_high", "mean"), "reward rate": ("Reward", "mean"), "late-block accuracy": ("late_acc", "mean"),
           "post-reversal accuracy": ("post_rev_acc", "mean"),
           "switch rate": ("Switch", "mean"), "win-stay": ("win_stay", "mean"), "lose-switch": ("lose_switch", "mean"),
           "switch after 2 same-side losses": ("switch_aa", "mean"),
           "Exploitation occupancy": ("exploit", "mean"), "Directed-explore occupancy": ("directed", "mean"),
           "Random-explore occupancy": ("random", "mean"), "Left-bias occupancy": ("lbias", "mean"),
           "Right-bias occupancy": ("rbias", "mean"), "Bias occupancy (L+R)": ("bias", "mean"),
           "choice deviation |dev|": ("dev", "mean"), "state-transition rate": ("state_change", "mean"),
           "median ITI (s)": ("iti", "median"), "pause rate (ITI > 10 s)": ("pause", "mean"),
           "median trial duration (s)": ("0_trialDuration", "median"),
           "_iti_err": ("iti_post_err", "median"), "_iti_rew": ("iti_post_rew", "median"),
           "_exploit_trials": ("exploit", "sum"), "_exploit_bouts": ("exploit_bout_start", "sum"),
           "_explore_trials": ("explore", "sum"), "_explore_bouts": ("explore_bout_start", "sum"),
           "_runs": ("run_start", "sum")}).reset_index()
    out["post-error slowing (s)"] = out["_iti_err"] - out["_iti_rew"]
    out["Exploitation bout length"] = out["_exploit_trials"] / out["_exploit_bouts"].replace(0, np.nan)
    out["Exploration bout length"] = out["_explore_trials"] / out["_explore_bouts"].replace(0, np.nan)
    out["mean run length"] = out["n_trials"] / out["_runs"]
    out["trials per session"] = out["n_trials"] / out["n_sess"]
    # variability: session-to-session SD of accuracy, within-session drift (2nd half - 1st half accuracy)
    sacc = df.groupby(key + ["Session ID"]).agg(acc=("p_high", "mean"), iti=("iti", "median"), n=("Trial", "size")).reset_index()
    out = out.merge(sacc.groupby(key).agg(**{"session-to-session accuracy SD": ("acc", "std"),
                                           "ITI variability (CV across sessions)": ("iti", lambda x: x.std() / x.mean())}).reset_index(), on=key)
    half = df.assign(h=(df.groupby("Session ID")["Trial"].rank(pct=True) > 0.5)).groupby(key + ["h"])["p_high"].mean().unstack("h")
    out = out.merge((half[True] - half[False]).rename("within-session drift (2nd - 1st half)").reset_index(), on=key)
    return out.drop(columns=[c for c in out.columns if c.startswith("_")])


def fit_history_lr(df: pd.DataFrame, k: int = 5) -> dict:
    """Beron-style history logistic regression per block: logit P(right) = b0 + sum b_k r c + c_k c."""
    import statsmodels.api as sm
    c = df["Decision"].to_numpy(float) * 2 - 1
    r = df["Reward"].to_numpy(float)
    sess = df["Session ID"].to_numpy()
    X, y = [], (df["Decision"].to_numpy(float))
    feats = []
    for lag in range(1, k + 1):
        cl = np.roll(c, lag); rl = np.roll(r, lag); ok = np.roll(sess, lag) == sess
        cl[~ok] = np.nan; rl[~ok] = np.nan
        feats.append(rl * cl); feats.append(cl)
    X = np.column_stack(feats)
    m = ~np.isnan(X).any(axis=1)
    X, y = X[m], y[m]
    if len(y) < 200 or y.mean() in (0.0, 1.0):
        return {}
    try:
        res = sm.Logit(y, sm.add_constant(X)).fit(disp=0, maxiter=200)
    except Exception:
        return {}
    b = res.params
    p = res.predict(sm.add_constant(X))
    ent = float(np.mean(-(p * np.log2(p + 1e-12) + (1 - p) * np.log2(1 - p + 1e-12))))
    return {"LR side bias |b0|": abs(float(b[0])), "LR reward weight lag 1": float(b[1]), "LR choice weight lag 1": float(b[2]),
            "LR reward weights lags 1-5 (sum)": float(sum(b[1::2])), "LR policy entropy (bits)": ent}


log("scoring blocks ...")
blocks = block_scores(t)
lr_rows = []
for (m, r), gdf in t.groupby(["Mouse", "retrain"]):
    d = fit_history_lr(gdf); d.update({"Mouse": m, "retrain": r}); lr_rows.append(d)
blocks = blocks.merge(pd.DataFrame(lr_rows), on=["Mouse", "retrain"], how="left")
sticky = pd.read_csv(CACHE / "sticky_fits_by_block.csv")
scol = {c.lower(): c for c in sticky.columns}
sticky = sticky.rename(columns={scol.get("alpha", "alpha"): "sticky-Q α", scol.get("beta", "beta"): "sticky-Q β", scol.get("kappa", "kappa"): "sticky-Q κ"})
blocks = blocks.merge(sticky[["Mouse", "retrain", "sticky-Q α", "sticky-Q β", "sticky-Q κ"]], on=["Mouse", "retrain"], how="left")
blocks.to_csv(CACHE / "individual_block_scores.csv", index=False)
log(f"blocks scored: {len(blocks)} ({blocks['Mouse'].nunique()} mice)")

FAMILY = {}
for m in ["accuracy", "reward rate", "late-block accuracy", "post-reversal accuracy", "session-to-session accuracy SD", "within-session drift (2nd - 1st half)"]:
    FAMILY[m] = "performance"
for m in ["switch rate", "win-stay", "lose-switch", "switch after 2 same-side losses", "mean run length"]:
    FAMILY[m] = "strategy"
for m in ["Exploitation occupancy", "Directed-explore occupancy", "Random-explore occupancy", "Left-bias occupancy", "Right-bias occupancy",
          "Bias occupancy (L+R)", "choice deviation |dev|", "state-transition rate", "Exploitation bout length", "Exploration bout length"]:
    FAMILY[m] = "states"
for m in ["sticky-Q α", "sticky-Q β", "sticky-Q κ", "LR side bias |b0|", "LR reward weight lag 1", "LR choice weight lag 1",
          "LR reward weights lags 1-5 (sum)", "LR policy entropy (bits)"]:
    FAMILY[m] = "model"
for m in ["median ITI (s)", "ITI variability (CV across sessions)", "pause rate (ITI > 10 s)", "post-error slowing (s)",
          "median trial duration (s)", "trials per session"]:
    FAMILY[m] = "timing / engagement"
MEASURES = list(FAMILY)
FAM_COLORS = {"performance": "#2C3E50", "strategy": "#8E44AD", "states": "#1ABC9C", "model": "#E67E22", "timing / engagement": "#7F8C8D"}


# ============================================================================ 3. battery
def icc1(df, m):
    d = df.dropna(subset=[m]); d = d[d["Mouse"].map(d["Mouse"].value_counts()) >= 2]
    if d["Mouse"].nunique() < 5:
        return np.nan
    grand = d[m].mean(); means = d.groupby("Mouse")[m].mean(); n_i = d.groupby("Mouse").size()
    ssb = float((n_i * (means - grand) ** 2).sum()); ssw = float(((d[m] - d["Mouse"].map(means)) ** 2).sum())
    k, N = len(n_i), len(d); msb, msw = ssb / (k - 1), ssw / (N - k)
    k0 = (N - (n_i ** 2).sum() / N) / (k - 1)
    return (msb - msw) / (msb + (k0 - 1) * msw)


def slopes(df, m, idx=None):
    d = df.dropna(subset=[m, "age_wk"]); d = d[d["retrain"] >= 1]
    out = {}
    for mouse, gm in d.groupby("Mouse"):
        gm = gm.sort_values("age_wk")
        if idx is not None:
            gm = gm.iloc[idx]
        if len(gm) < MIN_BLOCKS or gm["age_wk"].nunique() < MIN_BLOCKS:
            continue
        out[mouse] = np.polyfit(gm["age_wk"] / 10.0, gm[m], 1)[0]
    return pd.Series(out, dtype=float)


def battery(df, m):
    s = slopes(df, m)
    res = {"measure": m, "family": FAMILY[m], "n_blocks": int(df[m].notna().sum()), "ICC": icc1(df[df["retrain"] >= 1], m), "n_mice_slopes": int(len(s))}
    if len(s) < 8:
        return res, s
    res.update({"median_slope_per10wk": float(s.median()), "pct_positive": float((s > 0).mean() * 100), "wilcoxon_p": float(stats.wilcoxon(s).pvalue)})
    so, se = slopes(df, m, slice(0, None, 2)), slopes(df, m, slice(1, None, 2))
    common = so.index.intersection(se.index)
    if len(common) >= 8:
        rho, p = stats.spearmanr(so[common], se[common]); res.update({"splithalf_rho": float(rho), "splithalf_p": float(p), "n_splithalf": int(len(common))})
    d = df.dropna(subset=[m, "age_wk"]); d = d[d["retrain"] >= 1]
    null = []
    for _ in range(N_PERM):
        dp = d.copy(); dp["age_wk"] = dp.groupby("Mouse")["age_wk"].transform(lambda x: RNG.permutation(x.to_numpy()))
        null.append(slopes(dp, m).std())
    res.update({"slope_sd_real": float(s.std()), "slope_sd_null_median": float(np.median(null)), "perm_p": float((np.array(null) >= s.std()).mean())})
    return res, s


log("running battery ...")
rows, slope_table = [], {}
for m in MEASURES:
    r, s = battery(blocks, m); rows.append(r); slope_table[m] = s
screen = pd.DataFrame(rows)
screen["selected"] = (screen["splithalf_p"] < 0.05) & (screen["ICC"] >= 0.3) & (screen["perm_p"] < 0.05)
screen = screen.sort_values("splithalf_rho", ascending=False).reset_index(drop=True)
screen.to_csv(CACHE / "individual_measure_screen.csv", index=False)
slopes_df = pd.DataFrame(slope_table); slopes_df.index.name = "Mouse"
slopes_df["sex"] = blocks.drop_duplicates("Mouse").set_index("Mouse")["sex"].reindex(slopes_df.index)
slopes_df.to_csv(CACHE / "individual_slopes_per_mouse.csv")
selected = screen.loc[screen["selected"], "measure"].tolist()
log(f"selected {len(selected)}: {selected}")
TOP = selected[:6]


# ============================================================================ 4. figures
def finish(fig, name):
    path = ps.save(fig, FIG / f"{name}.svg"); plt.close(fig); ps.assert_text_is_text(path)
    log(f"saved {path.name}"); return path


# ---- S3_09 candidate screen -------------------------------------------------------------
sc = screen.dropna(subset=["splithalf_rho"]).sort_values("splithalf_rho")
fig, (axA, axB) = plt.subplots(1, 2, figsize=(12, 10.5), sharey=True, gridspec_kw={"width_ratios": [2.2, 1]})
y = np.arange(len(sc))
for i, (_, r) in enumerate(sc.iterrows()):
    col = FAM_COLORS[r["family"]]; sig = r["splithalf_p"] < 0.05
    axA.plot([0, r["splithalf_rho"]], [i, i], color=col, lw=2.2, alpha=0.5)
    axA.plot(r["splithalf_rho"], i, "o", ms=12, color=col if sig else "white", markeredgecolor=col, markeredgewidth=2)
    axB.plot([0, r["ICC"]], [i, i], color=col, lw=2.2, alpha=0.5)
    axB.plot(r["ICC"], i, "o", ms=12, color=col if r["selected"] else "white", markeredgecolor=col, markeredgewidth=2)
axA.set_yticks(y); axA.set_yticklabels(sc["measure"], fontsize=ps.FS_TICK - 1)
axA.axvline(0, color=ps.LIGHT_GREY, lw=1.2); axB.axvline(0.3, color=ps.LIGHT_GREY, lw=1.2, ls="--")
axA.set_xlabel("Reliability of each animal's age slope\n(odd vs even blocks, Spearman ρ)")
axB.set_xlabel("Trait-ness\n(ICC)")
axA.set_title("Can we track it in an individual?", pad=10); axB.set_title("Stable trait?", pad=10)
axA.set_xlim(-0.35, 0.8); axB.set_xlim(0, 0.8)
for ax in (axA, axB):
    ax.grid(axis="x", color="#eeeeee", lw=1)
n_sl = int(screen["n_mice_slopes"].max())
handles = [Line2D([], [], marker="o", ls="none", ms=11, color=c, label=f) for f, c in FAM_COLORS.items()]
handles += [Line2D([], [], marker="o", ls="none", ms=11, color="white", markeredgecolor=ps.DARK, markeredgewidth=2, label="open: not significant / not selected")]
fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01), handlelength=1.2, columnspacing=1.6)
fig.suptitle(f"Screening {len(sc)} candidate measures on {n_sl} mice with ≥ {MIN_BLOCKS} re-exposures", y=1.0, fontsize=ps.FS_TITLE)
fig.tight_layout(rect=[0, 0.08, 1, 0.97])
p09 = finish(fig, "S3_09_measure_screen")

# ---- S3_10 odd-vs-even slopes for the top measures ---------------------------------------
ncol = 3; nrow = int(np.ceil(len(TOP) / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(12, 4.2 * nrow))
for ax, m in zip(axes.ravel(), TOP):
    so, se = slopes(blocks, m, slice(0, None, 2)), slopes(blocks, m, slice(1, None, 2))
    common = so.index.intersection(se.index)
    sex = blocks.drop_duplicates("Mouse").set_index("Mouse")["sex"]
    for sx in ["M", "F"]:
        idx = [i for i in common if sex.get(i) == sx]
        ax.scatter(so[idx], se[idx], s=70, color=ps.SEX_COLORS[sx], alpha=0.75, linewidths=0, zorder=3)
    lim = np.nanmax(np.abs(np.r_[so[common], se[common]])) * 1.1
    ax.plot([-lim, lim], [-lim, lim], color=ps.LIGHT_GREY, lw=1.5, zorder=1)
    ax.axhline(0, color=ps.LIGHT_GREY, lw=1, zorder=1); ax.axvline(0, color=ps.LIGHT_GREY, lw=1, zorder=1)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    r = screen.set_index("measure").loc[m]
    ax.set_title(m, pad=6, fontsize=ps.FS_LABEL)
    ax.text(0.04, 0.96, f"ρ = {r['splithalf_rho']:.2f}\nn = {int(r['n_splithalf'])} mice", transform=ax.transAxes, va="top", ha="left", fontsize=ps.FS_ANNOT)
    ax.set_xlabel("odd-block slope (/10 wk)"); ax.set_ylabel("even-block slope")
    ax.set_aspect("equal")
for ax in axes.ravel()[len(TOP):]:
    ax.axis("off")
handles = [Line2D([], [], marker="o", ls="none", ms=10, color=ps.SEX_COLORS[s], label=SEX_LABEL[s]) for s in ["M", "F"]]
fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
fig.suptitle("An animal's own age trajectory is reproducible across its re-exposures", y=1.05, fontsize=ps.FS_TITLE)
fig.tight_layout(rect=[0, 0, 1, 0.96], w_pad=2.5, h_pad=2.5)
p10 = finish(fig, "S3_10_individual_slope_reliability")

# ---- S3_11 trajectory fingerprint heatmap ------------------------------------------------
HEAT = selected[:12]
Z = slopes_df[HEAT].dropna(how="any")
Zs = (Z - Z.mean()) / Z.std()
Zs = Zs.clip(-2.5, 2.5)
order = leaves_list(linkage(Zs.to_numpy(), method="average", metric="euclidean"))
Zs = Zs.iloc[order]
fig, ax = plt.subplots(figsize=(12.5, 10))
im = ax.imshow(Zs.to_numpy(), aspect="auto", cmap="RdBu_r", vmin=-2.5, vmax=2.5)
ax.set_xticks(range(len(HEAT))); ax.set_xticklabels(HEAT, rotation=40, ha="right", fontsize=ps.FS_TICK - 1)
ax.set_yticks([]); ax.set_ylabel(f"{len(Zs)} mice (clustered)")
sexcol = [ps.SEX_COLORS[slopes_df.loc[m, "sex"]] for m in Zs.index]
for i, c in enumerate(sexcol):
    ax.add_patch(plt.Rectangle((-0.9, i - 0.5), 0.35, 1, color=c, clip_on=False))
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.set_label("age slope (z-score across mice)\nred = rises with age, blue = falls")
ax.set_title(f"Each mouse's aging fingerprint ({len(HEAT)} most reliable measures)", pad=12)
ax.text(-1.2, -1.0, "sex", ha="center", va="bottom", fontsize=ps.FS_TICK - 2)
fig.tight_layout()
p11 = finish(fig, "S3_11_trajectory_fingerprints")

# ---- S3_12 example animals: strongest, most reliable individual trajectories -----------
ex_measures = TOP[:3]
# pick animals: top 2 positive and top 2 negative slopes on the first selected measure, with >= 4 blocks
first = TOP[0]
cnt = blocks[blocks["retrain"] >= 1].groupby("Mouse").size()
cand = slopes_df[first].dropna(); cand = cand[cand.index.map(lambda m: cnt.get(m, 0) >= 4)]
ex_mice = list(cand.sort_values().index[:2]) + list(cand.sort_values().index[-2:])
fig, axes = plt.subplots(1, len(ex_measures), figsize=(12, 4.6))
pal = ["#C0392B", "#E67E22", "#2980B9", "#1ABC9C"]
for ax, m in zip(axes, ex_measures):
    bg = blocks[blocks["retrain"] >= 1]
    for mouse, gm in bg.groupby("Mouse"):
        gm = gm.sort_values("age_wk")
        if len(gm) >= MIN_BLOCKS:
            ax.plot(gm["age_wk"], gm[m], color="#dddddd", lw=1, zorder=1)
    for mouse, c in zip(ex_mice, pal):
        gm = bg[bg["Mouse"] == mouse].sort_values("age_wk")
        ax.plot(gm["age_wk"], gm[m], "-o", color=c, lw=ps.LW_LINE, ms=8, zorder=3, label=f"{mouse} ({SEX_LABEL[gm['sex'].iloc[0]][0]})")
    ax.set_xlabel("Age (weeks)"); ax.set_title(m, fontsize=ps.FS_LABEL, pad=6)
h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02), handlelength=1.6)
fig.suptitle(f"Same task, same animals, opposite trajectories (grey: all {int(cnt.ge(MIN_BLOCKS).sum())} mice)", y=1.02, fontsize=ps.FS_TITLE)
fig.tight_layout(rect=[0, 0.08, 1, 1], w_pad=2.5)
p12 = finish(fig, "S3_12_example_trajectories")

# ============================================================================ 5. manifest
sel_tab = screen.loc[screen["selected"], ["measure", "family", "ICC", "splithalf_rho", "splithalf_p", "perm_p", "median_slope_per10wk", "pct_positive", "wilcoxon_p"]]
caveats = [
    "Unit = one (mouse, retrain) block scored on all its 80-20 sessions (>= 5 sessions); slopes need >= 3 blocks at retrain >= 1, so the "
    "trajectory analyses cover the re-exposed subset of mice only.",
    "Age and task exposure (retrain number) are confounded within animal; a within-animal slope is a slope over age-and-practice. "
    "Direction differences BETWEEN animals (the fingerprint) are not explained by shared practice effects.",
    "Split-half reliability uses odd vs even blocks in age order; permutation null shuffles ages within mouse (200 permutations).",
    "Selection rule: split-half p < 0.05 and ICC >= 0.3 and permutation p < 0.05; ranked by split-half rho.",
    "Sticky-Q parameters come from cache/sticky_fits_by_block.csv (3 restarts); LR = 5-lag Beron-style history logistic regression per block.",
    "The first-5-sessions window and the first5 - last5 re-acquisition cost were screened separately (explore_within_animal_tracking.py) and were "
    "not reliable at the individual level, which is why whole-block scores are used here.",
]
manifest = {"data": str(CACHE / "trials_classified_marmoset_thresholds.parquet"), "n_blocks": int(len(blocks)), "n_mice": int(blocks["Mouse"].nunique()),
            "n_mice_with_slopes": n_sl, "selected_measures": sel_tab.to_dict(orient="records"), "screen_csv": str(CACHE / "individual_measure_screen.csv"),
            "figures": [], "not_built": [], "scripts": [str(HERE / "build_section3_individual.py")], "notes": "individual-trajectory analysis"}
desc = {
    "S3_09": ("Candidate screen: which measures track an individual", "Lollipops for every candidate measure: split-half reliability of each mouse's age slope (left) and ICC between mice (right); filled = significant / selected; colour = measure family."),
    "S3_10": ("Individual age slopes are reproducible", "For the top measures, each mouse's slope vs age from its odd-numbered blocks against the slope from its even-numbered blocks; ρ across mice; identity line; sex colour."),
    "S3_11": ("Aging fingerprints", "Heatmap of z-scored age slopes (mice × the 12 most reliable measures), hierarchically clustered; sex bar on the left. Red = measure rises with that mouse's age, blue = falls."),
    "S3_12": ("Example animals", f"Per-block trajectories vs age for the four mice with the most extreme validated slopes on '{first}', shown for the top three measures, over all mice in grey."),
}
for pid, path in zip(["S3_09", "S3_10", "S3_11", "S3_12"], [p09, p10, p11, p12]):
    title, d = desc[pid]
    manifest["figures"].append({"id": pid, "file": str(path), "title": title, "description": d,
                                "data_sources": [manifest["data"], str(CACHE / "sticky_fits_by_block.csv")],
                                "key_numbers": [f"{r['measure']}: ICC {r['ICC']:.2f}, split-half rho {r['splithalf_rho']:.2f} (p {r['splithalf_p']:.3g}), median slope {r['median_slope_per10wk']:+.4f}/10 wk, {r['pct_positive']:.0f}% positive"
                                                for _, r in sel_tab.iterrows()],
                                "caveats": caveats, "size_in": "see svg"})
(SEC / "manifest_individual.json").write_text(json.dumps(manifest, indent=1))
pd.set_option("display.width", 200)
print(screen[["measure", "family", "ICC", "splithalf_rho", "splithalf_p", "perm_p", "median_slope_per10wk", "pct_positive", "selected"]].round(3).to_string(index=False))
