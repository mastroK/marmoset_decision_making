"""Reward cost of aging in rewards per session (S3_25), from the fitted-policy replay.

Each block's fitted 5-lag policy (from build_section3_policy_deep.py) is replayed on one common set of 30 real
80-20 schedules, so every block is scored on identical trials.  Rewards are expressed per 100 trials and per
typical session.  Views: age terciles across all blocks (practice removed), the same mice earliest vs latest block,
the per-mouse change, and the per-year cost from a mixed model in reward units.
Outputs: cache/reward_cost_*.csv, figures/S3_25_reward_cost.svg, manifest_reward_cost.json.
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
K, P_HIGH, N_SCHED, N_SEEDS = 5, 0.8, 30, 3
T0 = time.time()
def log(m): print(f"[{time.time() - T0:6.1f}s] {m}", flush=True)
feat = pd.read_csv(CACHE / "policy_deep_block_features.csv")
KERNEL = [f"reward weight lag {k}" for k in range(1, K + 1)] + [f"choice weight lag {k}" for k in range(1, K + 1)]
def theta_of(row):
    th = [row["intercept"]]
    for k in range(1, K + 1):
        th += [row[f"reward weight lag {k}"], row[f"choice weight lag {k}"]]
    return np.array(th)
cols = ["Mouse", "Session ID", "Date", "retrain", "Trial", "Decision", "Reward", "Target"]
t = pd.read_parquet(CACHE / "trials_classified_marmoset_thresholds.parquet", columns=cols)
t = t[t["retrain"] >= 1].merge(feat[["Mouse", "retrain"]], on=["Mouse", "retrain"]).sort_values(["Mouse", "retrain", "Date", "Session ID", "Trial"]).reset_index(drop=True)
rng = np.random.default_rng(0); pool = t.drop_duplicates("Session ID")["Session ID"].to_numpy(); pick = rng.choice(pool, N_SCHED, replace=False)
sched = [grp["Target"].to_numpy(float) for sid, grp in t[t["Session ID"].isin(pick)].groupby("Session ID", sort=False)]
lengths = np.array([len(s) for s in sched]); L = lengths.max(); targets = np.zeros((N_SCHED, L))
for i, s in enumerate(sched): targets[i, :len(s)] = s
valid = np.arange(L)[None, :] < lengths[:, None]; LBAR = lengths.mean()
log(f"common schedule: {N_SCHED} sessions, mean length {LBAR:.0f} trials")
def replay_rewards(theta, seed):
    S = targets.shape[0]; rg = np.random.default_rng(seed); b0, bw, cw = theta[0], theta[1::2], theta[2::2]
    hc = np.zeros((S, K)); hr = np.zeros((S, K)); uc, ur = rg.random((S, L)), rg.random((S, L)); rew = np.zeros((S, L))
    for i in range(L):
        p = 1 / (1 + np.exp(-(b0 + (hr * hc * bw).sum(1) + (hc * cw).sum(1)))); ch = (uc[:, i] < p).astype(float)
        rw = np.where(ch == targets[:, i], ur[:, i] < P_HIGH, ur[:, i] < 1 - P_HIGH).astype(float); rew[:, i] = rw
        hc = np.concatenate([(ch * 2 - 1)[:, None], hc[:, :-1]], 1); hr = np.concatenate([rw[:, None], hr[:, :-1]], 1)
    per_sess = (rew * valid).sum(1); return per_sess.mean(), 100 * per_sess.sum() / lengths.sum()
out = np.array([np.mean([replay_rewards(theta_of(r), s) for s in range(N_SEEDS)], axis=0) for _, r in feat.iterrows()])
feat["replay rewards per session"], feat["replay rewards per 100 trials"] = out[:, 0], out[:, 1]
real_sess = t.groupby(["Mouse", "retrain", "Session ID"])["Reward"].agg(["sum", "size"]).groupby(["Mouse", "retrain"]).mean().rename(columns={"sum": "real rewards per session", "size": "real trials per session"}).reset_index()
feat = feat.merge(real_sess, on=["Mouse", "retrain"]); feat["real rewards per 100 trials"] = 100 * feat["reward rate"]
log("replay done")
Q = ["replay rewards per 100 trials", "real rewards per 100 trials", "replay rewards per session", "real rewards per session"]
MOD = {}
for q in Q:
    d = feat.dropna(subset=[q, "sex"]).copy(); d["y"] = d[q]
    res = smf.mixedlm("y ~ age10 + exposure + C(sex)", d, groups=d["Mouse"]).fit(reml=True, method=["lbfgs", "powell"]); ci = res.conf_int()
    MOD[q] = {"age_per10wk": float(res.params["age10"]), "age_lo": float(ci.loc["age10", 0]), "age_hi": float(ci.loc["age10", 1]), "age_p": float(res.pvalues["age10"]),
              "per_reexposure": float(res.params["exposure"]), "exp_p": float(res.pvalues["exposure"]), "intercept": float(res.params["Intercept"])}
    feat[f"{q} (adj)"] = feat[q] - MOD[q]["per_reexposure"] * (feat["exposure"] - 1)
M = pd.DataFrame(MOD).T; M.to_csv(CACHE / "reward_cost_models.csv"); feat.to_csv(CACHE / "reward_cost_blocks.csv", index=False)
edges = feat["age_wk"].quantile([0, 1 / 3, 2 / 3, 1]).to_numpy(); GROUPS = ["young", "middle", "old"]
feat["age_group"] = pd.cut(feat["age_wk"], bins=edges, labels=GROUPS, include_lowest=True)
TER = feat.groupby("age_group", observed=True)[[f"{q} (adj)" for q in Q]].agg(["mean", "sem", "count"]); TER.to_csv(CACHE / "reward_cost_by_age_tercile.csv")
cnt = feat.groupby("Mouse").size(); ff = feat[feat["Mouse"].isin(cnt[cnt >= 3].index)].sort_values(["Mouse", "age_wk"])
early = ff.groupby("Mouse").head(1).set_index("Mouse"); late = ff.groupby("Mouse").tail(1).set_index("Mouse")
q_s = "replay rewards per session (adj)"; change = (late[q_s] - early[q_s]); pct = 100 * change / early[q_s]
q_r = "replay rewards per session"; change_raw = (late[q_r] - early[q_r]); pct_raw = 100 * change_raw / early[q_r]
pd.DataFrame({"early_age": early["age_wk"], "late_age": late["age_wk"], "early": early[q_s], "late": late[q_s], "change": change, "pct": pct, "early_raw": early[q_r], "late_raw": late[q_r], "change_raw": change_raw, "pct_raw": pct_raw}).to_csv(CACHE / "reward_cost_same_mice.csv")
mq = MOD["replay rewards per 100 trials"]; per_year = mq["age_per10wk"] * 5.2; per_year_sess = MOD["replay rewards per session"]["age_per10wk"] * 5.2
print(M.round(3)); print(TER.round(2))
print(f"same mice ({len(early)}): earliest {early[q_s].mean():.1f} vs latest {late[q_s].mean():.1f} rewards/session; median change {change.median():+.1f} ({pct.median():+.1f}%)")
print(f"per year of age: {per_year:+.2f} rewards per 100 trials, {per_year_sess:+.1f} per {LBAR:.0f}-trial session; per re-exposure: {mq['per_reexposure']:+.2f} per 100 trials")

# ------------------------------------------------------------------ figure
GC = {"young": "#2E86C1", "middle": "#7F8C8D", "old": "#C0392B"}; EC, LC = "#2E86C1", "#C0392B"; TFS = ps.FS_LEGEND + 1
fig, axes = plt.subplots(2, 2, figsize=(16, 12.5), gridspec_kw={"wspace": 0.4, "hspace": 0.7}); fig.subplots_adjust(bottom=0.13, top=0.9)
ax = axes[0, 0]; x = np.arange(3); w = 0.38
for j, (q, hatch, alpha, labl) in enumerate([("real rewards per 100 trials", None, 1.0, "real mice"), ("replay rewards per 100 trials", "//", 0.45, "fitted strategy replayed\non identical schedules")]):
    m_ = TER[(f"{q} (adj)", "mean")]; s_ = TER[(f"{q} (adj)", "sem")]
    ax.bar(x + (j - 0.5) * w, m_.values, w, yerr=s_.values, color=[GC[g] for g in GROUPS], alpha=alpha, hatch=hatch, edgecolor="white", capsize=3, label=labl)
ax.axhline(100 * P_HIGH, color=ps.DARK, ls=":", lw=1.5); ax.text(2.45, 100 * P_HIGH + 0.6, "always the better side", fontsize=ps.FS_ANNOT - 3, ha="right", color=ps.DARK)
ax.axhline(50, color=ps.GREY, ls=":", lw=1.5); ax.text(2.45, 50.6, "coin flip", fontsize=ps.FS_ANNOT - 3, ha="right", color=ps.GREY)
ax.set_xticks(x); ax.set_xticklabels([f"{g}\n{edges[i]:.0f}-{edges[i + 1]:.0f} wk" for i, g in enumerate(GROUPS)]); ax.set_ylabel("rewards per 100 trials"); ax.set_ylim(45, 84)
ax.set_title("A  Rewards earned per 100 trials, by age\n    (practice removed): real mice and their\n    fitted strategies on identical schedules", loc="left", fontsize=TFS)
ax.legend(frameon=False, fontsize=ps.FS_LEGEND - 3, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
ax = axes[0, 1]
for mo in early.index:
    ax.plot([0, 1], [early.loc[mo, q_s], late.loc[mo, q_s]], color=ps.LIGHT_GREY, lw=1, alpha=0.8)
ax.errorbar([0, 1], [early[q_s].mean(), late[q_s].mean()], yerr=[early[q_s].sem(), late[q_s].sem()], color=ps.DARK, marker="o", ms=ps.MS + 2, lw=3.5, capsize=4, zorder=5)
ax.set_xticks([0, 1]); ax.set_xticklabels([f"earliest re-exposure\n(median age {early['age_wk'].median():.0f} wk)", f"latest re-exposure\n(median age {late['age_wk'].median():.0f} wk)"]); ax.set_xlim(-0.3, 1.3)
ax.set_ylabel(f"rewards per {LBAR:.0f}-trial session\n(strategy replayed)")
ax.set_title(f"B  Same {len(early)} mice: practice removed, their\n    strategies earn {early[q_s].mean():.0f} vs {late[q_s].mean():.0f} per session;\n    raw (with practice) {early[q_r].mean():.0f} vs {late[q_r].mean():.0f}", loc="left", fontsize=TFS)
ax = axes[1, 0]; bins = np.linspace(min(change.min(), change_raw.min()), max(change.max(), change_raw.max()), 20)
ax.hist(change_raw, bins=bins, color="#BDC3C7", alpha=0.9, edgecolor="white", label="raw (age and practice together)"); ax.hist(change, bins=bins, color="#8E44AD", alpha=0.6, edgecolor="white", label="practice removed (counterfactual)")
ax.axvline(0, color=ps.DARK, lw=1.2); ax.axvline(change.median(), color="#8E44AD", lw=2.5, ls="--"); ax.axvline(change_raw.median(), color="#7F8C8D", lw=2.5, ls="--"); ax.legend(frameon=False, fontsize=ps.FS_LEGEND - 4, loc="upper left")
ax.set_xlabel(f"change in rewards per {LBAR:.0f}-trial session\n(latest minus earliest)"); ax.set_ylabel("mice")
ax.set_title(f"C  Per mouse: raw change {change_raw.median():+.0f} rewards per session\n    ({(change_raw < 0).mean() * 100:.0f}% lose); with practice removed {change.median():+.0f}\n    ({(change < 0).mean() * 100:.0f}% lose). The cost is relative to practising", loc="left", fontsize=TFS)
ax = axes[1, 1]; qa = "replay rewards per 100 trials (adj)"
ax.scatter(feat["age_wk"], feat[qa], color="#8E44AD", s=22, alpha=0.5)
ages = np.linspace(feat["age_wk"].min(), feat["age_wk"].max(), 20); pm = (feat["sex"] == "M").mean()
d0 = feat.dropna(subset=[qa, "sex"]).copy(); d0["y"] = d0[qa]
res0 = smf.mixedlm("y ~ age10 + C(sex)", d0, groups=d0["Mouse"]).fit(reml=True, method=["lbfgs", "powell"])
ax.plot(ages, res0.params["Intercept"] + res0.params["age10"] * ages / 10 + res0.params.get("C(sex)[T.M]", 0.0) * pm, color=ps.DARK, lw=3)
ax.set_xlabel("age (weeks)"); ax.set_ylabel("rewards per 100 trials\n(strategy replayed)")
ax.set_title(f"D  Cost of a year of age: {per_year:+.1f} rewards per 100 trials\n    ({per_year_sess:+.0f} per session); one more re-exposure\n    gives {mq['per_reexposure']:+.1f} per 100 trials", loc="left", fontsize=TFS)
for a in axes.ravel(): ps.despine(a)
fig.text(0.01, 0.01, f"Fitted 5-lag history policies per block ({len(feat)} blocks, {feat['Mouse'].nunique()} mice), replayed on the same {N_SCHED} real 80-20 schedules ({N_SEEDS} seeds). "
         "Practice removed = the population re-exposure effect subtracted. D: mixed model, random intercept per mouse.", fontsize=ps.FS_ANNOT - 3, color=ps.GREY)
path = ps.save(fig, FIG / "S3_25_reward_cost.svg"); plt.close(fig); ps.assert_text_is_text(path); log(f"saved {path.name}")
man = {"scripts": [str(HERE / "build_section3_reward_cost.py")], "not_built": [], "notes": "reward cost of aging in reward units",
       "figures": [{"id": "S3_25", "file": str(path), "title": "What aging costs in rewards", "size_in": "16 x 12.5",
                    "description": "A: rewards per 100 trials by age tercile, real vs replayed fitted strategies, practice removed. B: same mice earliest vs latest block, rewards per typical session. C: per-mouse change. D: replayed rewards per 100 trials vs age with the mixed-model cost per year.",
                    "data_sources": ["cache/policy_deep_block_features.csv", "cache/trials_classified_marmoset_thresholds.parquet"],
                    "key_numbers": {"models": M.round(4).to_dict("index"), "per_year_rewards_per_100_trials": round(per_year, 3), "per_year_rewards_per_session": round(per_year_sess, 2),
                                    "same_mice": {"n": int(len(early)), "early_mean": round(float(early[q_s].mean()), 2), "late_mean": round(float(late[q_s].mean()), 2), "median_change": round(float(change.median()), 2), "median_pct": round(float(pct.median()), 2), "early_raw": round(float(early[q_r].mean()), 2), "late_raw": round(float(late[q_r].mean()), 2), "median_change_raw": round(float(change_raw.median()), 2), "pct_lose_raw": round(float((change_raw < 0).mean() * 100), 1)},
                                    "mean_session_length": round(float(LBAR), 1)}}]}
(SEC / "manifest_reward_cost.json").write_text(json.dumps(man, indent=1)); log("manifest written")
