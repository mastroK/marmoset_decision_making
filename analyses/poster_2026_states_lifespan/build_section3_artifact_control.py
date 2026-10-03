"""Section 3, point 1 -- is the aging state signature a relabeling of lower accuracy?

The 5-state classifier builds Exploitation / Bias / Exploration labels from rolling accuracy, switch rate
and side deviation, so a mouse that simply becomes less accurate with age will be relabeled out of
Exploitation and into Bias even if nothing else about its policy changed.  Two controls:

A. Covariate adjustment.  Refit the age + exposure mixed model for every state measure with block accuracy
   (z-scored) as an additional covariate.  An age effect that survives is not explained by the accuracy drop.

B. Frozen-policy replay.  For each mouse with >= 3 re-exposure blocks, fit a 5-lag history logistic
   regression on its FIRST re-exposure block (young policy) and replay that frozen policy, with its own
   simulated history, through the real block schedules (per-session Target sequences, 80-20 rewards) of ALL
   its re-exposure blocks.  Classify the simulated trials with the identical classifier and fit the same
   age + exposure model to the frozen agent's occupancies.  The frozen agent cannot age, so any age effect it
   shows is produced by the environment / schedules alone; the real-minus-frozen difference is the policy change.

Figure S3_15: per state measure, the age effect (SD / 10 wk) as fitted (filled), after adjusting for
accuracy (half-filled) and in the frozen-policy replay (open).  Policy-level measures listed for reference.
Outputs: section3_lifespan/cache/artifact_control_*.csv, manifest_artifact.json.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "section3_lifespan"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import poster_style as ps  # noqa: E402
from build_section3_states import THRESHOLD_SETS, classify_vectorized  # noqa: E402

ps.apply()
SEC = HERE / "section3_lifespan"; FIG, CACHE = SEC / "figures", SEC / "cache"
RNG = np.random.default_rng(11)
N_SEEDS, K_LAGS, WIN, MINP, P_HIGH = 5, 5, 5, 3, 0.8
MIN_BLOCKS = 3
T0 = time.time()
log = lambda m: print(f"[{time.time() - T0:5.0f}s] {m}", flush=True)  # noqa: E731

STATE_MEASURES = ["Exploitation occupancy", "Bias occupancy (L+R)", "Left-bias occupancy", "Right-bias occupancy",
                  "Directed-explore occupancy", "Random-explore occupancy", "state-transition rate",
                  "Exploitation bout length", "Exploration bout length"]
POLICY_MEASURES = ["LR reward weight lag 1", "LR choice weight lag 1", "LR side bias |b0|", "win-stay",
                   "switch after 2 same-side losses", "sticky-Q κ", "median ITI (s)"]

blocks = pd.read_csv(CACHE / "individual_block_scores.csv")
blocks = blocks[blocks["retrain"] >= 1].copy()
blocks["age10"] = blocks["age_wk"] / 10; blocks["exposure"] = blocks["retrain"].astype(float)
blocks["acc_z"] = (blocks["accuracy"] - blocks["accuracy"].mean()) / blocks["accuracy"].std()


def mixed(d, m, extra=""):
    d = d.dropna(subset=[m, "age10", "exposure", "sex"]).copy(); d["y"] = (d[m] - d[m].mean()) / d[m].std()
    r = smf.mixedlm(f"y ~ age10 + exposure + C(sex){extra}", d, groups=d["Mouse"]).fit(reml=True, method=["lbfgs", "powell"])
    ci = r.conf_int()
    return {"age": float(r.params["age10"]), "age_lo": float(ci.loc["age10", 0]), "age_hi": float(ci.loc["age10", 1]), "age_p": float(r.pvalues["age10"]),
            "exp": float(r.params["exposure"]), "exp_p": float(r.pvalues["exposure"]), "n": int(len(d))}


# ----------------------------------------------------------------- A. accuracy as covariate
rowsA = []
for m in STATE_MEASURES + POLICY_MEASURES:
    base = mixed(blocks, m); adj = mixed(blocks, m, " + acc_z") if m != "accuracy" else base
    rowsA.append({"measure": m, "kind": "state" if m in STATE_MEASURES else "policy", **{f"raw_{k}": v for k, v in base.items()}, **{f"adj_{k}": v for k, v in adj.items()}})
A = pd.DataFrame(rowsA); A.to_csv(CACHE / "artifact_control_A_accuracy_adjusted.csv", index=False)
log("A done")
print(A[["measure", "raw_age", "raw_age_p", "adj_age", "adj_age_p"]].round(3).to_string(index=False))

# ----------------------------------------------------------------- B. frozen-policy replay
cols = ["Mouse", "Session ID", "Date", "age_wk", "sex", "retrain", "Trial", "Decision", "Reward", "Target", "Behavioral_State"]
t = pd.read_parquet(CACHE / "trials_classified_marmoset_thresholds.parquet", columns=cols)
t = t[t["retrain"] >= 1].sort_values(["Mouse", "retrain", "Date", "Session ID", "Trial"]).reset_index(drop=True)
cnt = t.groupby("Mouse")["retrain"].nunique()
mice = cnt[cnt >= MIN_BLOCKS].index.tolist()
t = t[t["Mouse"].isin(mice)]
log(f"replay: {len(mice)} mice, {t.groupby(['Mouse', 'retrain']).ngroups} blocks, {len(t):,} trials")


def fit_lr(df):
    c = df["Decision"].to_numpy(float) * 2 - 1; r = df["Reward"].to_numpy(float); sess = df["Session ID"].to_numpy()
    feats = []
    for lag in range(1, K_LAGS + 1):
        cl, rl, ok = np.roll(c, lag), np.roll(r, lag), np.roll(sess, lag) == sess
        cl[~ok] = np.nan; rl[~ok] = np.nan; feats += [rl * cl, cl]
    X = np.column_stack(feats); y = df["Decision"].to_numpy(float); msk = ~np.isnan(X).any(axis=1)
    from sklearn.linear_model import LogisticRegression
    # lightly regularised (C = 100) so blocks with rare histories do not produce a singular Hessian
    lr = LogisticRegression(C=100.0, max_iter=2000).fit(X[msk], y[msk])
    return np.concatenate([lr.intercept_, lr.coef_[0]])  # b0, (b1, c1), (b2, c2), ...


def rolling_mean(a, valid):
    """pandas rolling(5, min_periods=3).mean() along axis 1 for a padded 2-D array (NaN where not valid)."""
    x = np.where(valid, a, 0.0); v = valid.astype(float)
    cs = np.concatenate([np.zeros((a.shape[0], 1)), np.cumsum(x, axis=1)], axis=1)
    cv = np.concatenate([np.zeros((a.shape[0], 1)), np.cumsum(v, axis=1)], axis=1)
    n = a.shape[1]; idx = np.arange(1, n + 1); lo = np.maximum(idx - WIN, 0)
    s = cs[:, idx] - cs[:, lo]; k = cv[:, idx] - cv[:, lo]
    out = np.where(k >= MINP, s / np.maximum(k, 1), np.nan)
    return np.where(valid, out, np.nan)


def simulate_block(theta, targets, lengths, seed):
    """Replay a frozen 5-lag LR policy over a block's sessions (targets: S x L padded; lengths per session)."""
    S, L = targets.shape; rng = np.random.default_rng(seed)
    b0 = theta[0]; b = theta[1::2]; cw = theta[2::2]
    ch = np.zeros((S, L)); rw = np.zeros((S, L))
    hist_c = np.zeros((S, K_LAGS)); hist_r = np.zeros((S, K_LAGS))  # most recent first
    u_c, u_r = rng.random((S, L)), rng.random((S, L))
    for i in range(L):
        logit = b0 + (hist_r * hist_c * b).sum(1) + (hist_c * cw).sum(1)
        p = 1 / (1 + np.exp(-logit)); c = (u_c[:, i] < p).astype(float)
        r = np.where(c == targets[:, i], u_r[:, i] < P_HIGH, u_r[:, i] < 1 - P_HIGH).astype(float)
        ch[:, i], rw[:, i] = c, r
        hist_c = np.concatenate([(c * 2 - 1)[:, None], hist_c[:, :-1]], axis=1)
        hist_r = np.concatenate([r[:, None], hist_r[:, :-1]], axis=1)
    valid = np.arange(L)[None, :] < lengths[:, None]
    sw = np.concatenate([np.zeros((S, 1)), (ch[:, 1:] != ch[:, :-1]).astype(float)], axis=1)
    acc = rolling_mean((ch == targets).astype(float), valid); pr = rolling_mean(ch, valid); swr = rolling_mean(sw, valid)
    dev = np.abs(pr - targets)
    df = pd.DataFrame({"Rolling_Accuracy": acc[valid], "Choice_Deviation": dev[valid], "Rolling_Switch_Rate": swr[valid],
                       "Rolling_PRight": pr[valid], "High_Prob_Is_Right": targets[valid]})
    st = classify_vectorized(df, THRESHOLD_SETS["marmoset"]); known = st != "Unknown"
    return {"Exploitation occupancy": np.mean(st[known] == "Exploitation"),
            "Bias occupancy (L+R)": np.mean(np.isin(st[known], ["Left Bias", "Right Bias"])),
            "Left-bias occupancy": np.mean(st[known] == "Left Bias"), "Right-bias occupancy": np.mean(st[known] == "Right Bias"),
            "Directed-explore occupancy": np.mean(st[known] == "Directed Exploration"),
            "Random-explore occupancy": np.mean(st[known] == "Random Exploration"),
            "accuracy": float((ch == targets)[valid].mean())}


rowsB = []
for mouse, gm in t.groupby("Mouse"):
    first_block = gm["retrain"].min()
    theta = fit_lr(gm[gm["retrain"] == first_block])
    for retrain, gb in gm.groupby("retrain"):
        sess = [s["Target"].to_numpy(float) for _, s in gb.groupby("Session ID", sort=False)]
        lengths = np.array([len(s) for s in sess]); L = lengths.max()
        targets = np.zeros((len(sess), L))
        for i, s in enumerate(sess):
            targets[i, :len(s)] = s
        acc_real = float((gb["Decision"] == gb["Target"]).mean())
        occ = [simulate_block(theta, targets, lengths, seed) for seed in range(N_SEEDS)]
        mean_occ = {k: float(np.mean([o[k] for o in occ])) for k in occ[0]}
        rowsB.append({"Mouse": mouse, "retrain": retrain, "age_wk": float(gb["age_wk"].mean()), "sex": gb["sex"].iloc[0],
                      "fit_block": int(first_block), "real_accuracy": acc_real, **{f"frozen_{k}": v for k, v in mean_occ.items()}})
B = pd.DataFrame(rowsB); B.to_csv(CACHE / "artifact_control_B_frozen_replay_blocks.csv", index=False)
log(f"replay done: {len(B)} blocks")
B["age10"] = B["age_wk"] / 10; B["exposure"] = B["retrain"].astype(float)
rowsB2 = []
for m in [c for c in B.columns if c.startswith("frozen_")]:
    r = mixed(B, m); rowsB2.append({"measure": m.replace("frozen_", ""), **r})
B2 = pd.DataFrame(rowsB2); B2.to_csv(CACHE / "artifact_control_B_frozen_models.csv", index=False)
print(B2.round(3).to_string(index=False))
# calibration of the frozen agent on its own fit block
cal = B[B["retrain"] == B["fit_block"]]
log(f"calibration on fit blocks: real accuracy {cal['real_accuracy'].mean():.3f} vs frozen {cal['frozen_accuracy'].mean():.3f}; "
    f"frozen accuracy on later blocks {B[B['retrain'] > B['fit_block']]['frozen_accuracy'].mean():.3f} vs real {B[B['retrain'] > B['fit_block']]['real_accuracy'].mean():.3f}")

# ----------------------------------------------------------------- figure S3_15
occ_m = [m for m in STATE_MEASURES if m in B2["measure"].tolist()]
rows = occ_m + [m for m in STATE_MEASURES if m not in occ_m]
fig, ax = plt.subplots(figsize=(11.5, 7.2))
y = np.arange(len(rows))[::-1]
Ai = A.set_index("measure"); Bi = B2.set_index("measure")
for yi, m in zip(y, rows):
    col = ps.STATE_COLORS.get(m.split(" ")[0] if m.startswith("Exploitation") else "", "#1ABC9C")
    col = {"Exploitation occupancy": ps.STATE_COLORS["Exploitation"], "Bias occupancy (L+R)": "#8E44AD", "Left-bias occupancy": ps.STATE_COLORS["Left Bias"],
           "Right-bias occupancy": ps.STATE_COLORS["Right Bias"], "Directed-explore occupancy": ps.STATE_COLORS["Directed Exploration"],
           "Random-explore occupancy": ps.STATE_COLORS["Random Exploration"]}.get(m, ps.DARK)
    r = Ai.loc[m]
    ax.plot([r["raw_age_lo"], r["raw_age_hi"]], [yi + 0.18, yi + 0.18], color=col, lw=2.2, alpha=0.8)
    ax.plot(r["raw_age"], yi + 0.18, "o", ms=12, color=col if r["raw_age_p"] < 0.05 else "white", markeredgecolor=col, markeredgewidth=2, zorder=4)
    ax.plot([r["adj_age_lo"], r["adj_age_hi"]], [yi, yi], color=col, lw=2.2, alpha=0.8)
    ax.plot(r["adj_age"], yi, "D", ms=10, color=col if r["adj_age_p"] < 0.05 else "white", markeredgecolor=col, markeredgewidth=2, zorder=4)
    if m in Bi.index:
        f = Bi.loc[m]
        ax.plot([f["age_lo"], f["age_hi"]], [yi - 0.18, yi - 0.18], color=ps.GREY, lw=2.2, alpha=0.8)
        ax.plot(f["age"], yi - 0.18, "s", ms=10, color=ps.GREY if f["age_p"] < 0.05 else "white", markeredgecolor=ps.GREY, markeredgewidth=2, zorder=4)
ax.axvline(0, color=ps.DARK, lw=1.2); ax.set_yticks(y); ax.set_yticklabels(rows)
ax.set_xlabel("age effect (SD per 10 weeks, exposure and sex held fixed)")
ax.grid(axis="x", color="#eeeeee", lw=1)
handles = [Line2D([], [], marker="o", ls="none", ms=11, color=ps.DARK, label="real mice, as fitted"),
           Line2D([], [], marker="D", ls="none", ms=9, color=ps.DARK, label="real mice, accuracy held fixed"),
           Line2D([], [], marker="s", ls="none", ms=9, color=ps.GREY, label="frozen young policy replayed on the same schedules"),
           Line2D([], [], marker="o", ls="none", ms=11, color="white", markeredgecolor=ps.DARK, markeredgewidth=2, label="open: p ≥ 0.05")]
ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, -0.42), ncol=2, handlelength=1.2, columnspacing=1.5, frameon=False)
ax.set_title("Is the aging state signature just lower accuracy relabeled?", pad=12)
fig.tight_layout(rect=[0, 0.0, 1, 1])
p15 = ps.save(fig, FIG / "S3_15_artifact_control.svg"); plt.close(fig); ps.assert_text_is_text(p15); log(f"saved {p15.name}")

keys = [f"{m}: raw age {Ai.loc[m, 'raw_age']:+.2f} (p {Ai.loc[m, 'raw_age_p']:.3g}) | accuracy-adjusted {Ai.loc[m, 'adj_age']:+.2f} (p {Ai.loc[m, 'adj_age_p']:.3g})"
        + (f" | frozen replay {Bi.loc[m, 'age']:+.2f} (p {Bi.loc[m, 'age_p']:.3g})" if m in Bi.index else "") for m in STATE_MEASURES + POLICY_MEASURES]
manifest = {"scripts": [str(HERE / "build_section3_artifact_control.py")], "not_built": [], "notes": "classifier-artifact control for the aging signature",
            "figures": [{"id": "S3_15", "file": str(p15), "title": "Is the aging state signature lower accuracy relabeled?", "size_in": "11.5 x 7.2",
                         "description": "Age effect per state measure: as fitted; with block accuracy as a covariate; and for a frozen young policy (5-lag history LR fit on each mouse's first re-exposure) replayed with its own history through the real schedules of all its blocks and classified identically (5 seeds).",
                         "data_sources": [str(CACHE / "individual_block_scores.csv"), str(CACHE / "trials_classified_marmoset_thresholds.parquet")], "key_numbers": keys,
                         "caveats": [f"Replay: {len(mice)} mice with >= {MIN_BLOCKS} re-exposure blocks; policy fit on the first re-exposure block only; rewards 80-20 Bernoulli on the real per-session Target sequences.",
                                     "Accuracy adjustment removes any age effect that is a linear function of accuracy; residual age effects on state measures are not relabeling of performance.",
                                     "Frozen agent cannot age: its age coefficient measures what schedules/environment alone produce."]}]}
(SEC / "manifest_artifact.json").write_text(json.dumps(manifest, indent=1, default=str))
