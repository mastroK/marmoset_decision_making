"""Section 3 -- anatomy of the policy-level aging effect (S3_20).

Mixed models throughout:  y ~ age/10wk + exposure + sex, random intercept per mouse, blocks with retrain >= 1,
y z-scored unless stated.  Six views of WHICH part of the policy ages:
  A. the full 5-lag history kernel (reward weights b1..b5, choice/perseveration weights c1..c5) per block;
  B. commitment: P(stay | k consecutive rewarded same-side trials) and P(switch | k same-side losses), k = 1..3;
  C. within-session position: age effect on accuracy and win-stay in the first / middle / last third of sessions;
  D. timing mediation: age coefficients with block median ITI and trial duration as covariates;
  E. reward cost: each block's fitted policy replayed on one common set of real 80-20 schedules -> policy-implied
     P(high); mixed model in raw units gives the cost of age and the gain from practice in percentage points;
  F. sticky-Q parameters (alpha, beta, kappa).
Outputs: cache/policy_deep_*.csv, figures/S3_20_policy_anatomy.svg/.png, manifest_policy_deep.json.
"""
from __future__ import annotations
import json, sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import matplotlib; matplotlib.use("Agg")  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import poster_style as ps  # noqa: E402
ps.apply()
SEC = HERE / "section3_lifespan"; FIG, CACHE = SEC / "figures", SEC / "cache"
K, P_HIGH, N_SCHED, N_SEEDS = 5, 0.8, 30, 2
T0 = time.time()
def log(m): print(f"[{time.time() - T0:6.1f}s] {m}", flush=True)

blocks = pd.read_csv(CACHE / "individual_block_scores.csv")
blocks = blocks[blocks["retrain"] >= 1].copy()
blocks["age10"] = blocks["age_wk"] / 10.0; blocks["exposure"] = blocks["retrain"].astype(float)
for c, z in [("median ITI (s)", "iti_z"), ("median trial duration (s)", "dur_z")]:
    blocks[z] = (blocks[c] - blocks[c].mean()) / blocks[c].std()

cols = ["Mouse", "Session ID", "Date", "age_wk", "retrain", "Trial", "Decision", "Reward", "Target"]
t = pd.read_parquet(CACHE / "trials_classified_marmoset_thresholds.parquet", columns=cols)
t = t[t["retrain"] >= 1].merge(blocks[["Mouse", "retrain"]], on=["Mouse", "retrain"])
t = t.sort_values(["Mouse", "retrain", "Date", "Session ID", "Trial"]).reset_index(drop=True)
log(f"trials {len(t):,} in {t.groupby(['Mouse', 'retrain']).ngroups} blocks")

c = t["Decision"].to_numpy(float); r = t["Reward"].to_numpy(float); sess = t["Session ID"].to_numpy()
def prev(a, lag):
    out = np.roll(a, lag).astype(float); out[np.roll(sess, lag) != sess] = np.nan; return out
c1 = prev(c, 1); stay = np.where(np.isnan(c1), np.nan, (c == c1).astype(float))
t["acc"] = (c == t["Target"].to_numpy(float)).astype(float)
t["win_stay"] = np.where(prev(r, 1) == 1, stay, np.nan)
win_ok = np.ones(len(t), bool); loss_ok = np.ones(len(t), bool)
for k in range(1, 4):
    ck, rk = prev(c, k), prev(r, k); same = (ck == c1) & ~np.isnan(ck)
    win_ok &= same & (rk == 1); loss_ok &= same & (rk == 0)
    t[f"stay after {k} rewarded"] = np.where(win_ok, stay, np.nan)
    t[f"switch after {k} losses"] = np.where(loss_ok, 1 - stay, np.nan)
g = t.groupby("Session ID", sort=False)
t["third"] = (3 * g.cumcount() // g["Trial"].transform("size") + 1).clip(1, 3)

COMMIT = [f"stay after {k} rewarded" for k in range(1, 4)] + [f"switch after {k} losses" for k in range(1, 4)]
bc = t.groupby(["Mouse", "retrain"])[COMMIT].mean().reset_index()
bt = t.groupby(["Mouse", "retrain", "third"])[["acc", "win_stay"]].mean().unstack("third")
bt.columns = [f"{'accuracy' if a == 'acc' else 'win-stay'} third {b}" for a, b in bt.columns]; bt = bt.reset_index()
THIRDS = list(bt.columns[2:])

def fit_lr(df):
    cc = df["Decision"].to_numpy(float) * 2 - 1; rr = df["Reward"].to_numpy(float); ss = df["Session ID"].to_numpy()
    feats = []
    for lag in range(1, K + 1):
        cl, rl, ok = np.roll(cc, lag), np.roll(rr, lag), np.roll(ss, lag) == ss
        cl[~ok] = np.nan; rl[~ok] = np.nan; feats += [rl * cl, cl]
    X = np.column_stack(feats); y = df["Decision"].to_numpy(float); m = ~np.isnan(X).any(axis=1)
    lr = LogisticRegression(C=100.0, max_iter=2000).fit(X[m], y[m])
    return np.concatenate([lr.intercept_, lr.coef_[0]])
KERNEL = [f"reward weight lag {k}" for k in range(1, K + 1)] + [f"choice weight lag {k}" for k in range(1, K + 1)]
rows, thetas = [], {}
for key, gdf in t.groupby(["Mouse", "retrain"]):
    th = fit_lr(gdf); thetas[key] = th
    rows.append({"Mouse": key[0], "retrain": key[1], "intercept": th[0], **dict(zip(KERNEL[:K], th[1::2])), **dict(zip(KERNEL[K:], th[2::2]))})
bk = pd.DataFrame(rows); log("kernels fit")

# E. common schedule: N_SCHED real sessions, each block's policy replayed on all of them
rng = np.random.default_rng(0)
pool = t.drop_duplicates("Session ID")["Session ID"].to_numpy(); pick = rng.choice(pool, N_SCHED, replace=False)
sched = [grp["Target"].to_numpy(float) for sid, grp in t[t["Session ID"].isin(pick)].groupby("Session ID", sort=False)]
lengths = np.array([len(s) for s in sched]); L = lengths.max(); targets = np.zeros((N_SCHED, L))
for i, s in enumerate(sched): targets[i, :len(s)] = s
valid = np.arange(L)[None, :] < lengths[:, None]
def policy_accuracy(theta, seed):
    S = targets.shape[0]; rg = np.random.default_rng(seed); b0, b, cw = theta[0], theta[1::2], theta[2::2]
    hc = np.zeros((S, K)); hr = np.zeros((S, K)); uc, ur = rg.random((S, L)), rg.random((S, L)); hit = np.zeros((S, L))
    for i in range(L):
        p = 1 / (1 + np.exp(-(b0 + (hr * hc * b).sum(1) + (hc * cw).sum(1)))); ch = (uc[:, i] < p).astype(float)
        rw = np.where(ch == targets[:, i], ur[:, i] < P_HIGH, ur[:, i] < 1 - P_HIGH).astype(float)
        hit[:, i] = ch == targets[:, i]
        hc = np.concatenate([(ch * 2 - 1)[:, None], hc[:, :-1]], 1); hr = np.concatenate([rw[:, None], hr[:, :-1]], 1)
    return float(hit[valid].mean())
bk["policy-implied P(high)"] = [np.mean([policy_accuracy(thetas[(m, rt)], s) for s in range(N_SEEDS)]) for m, rt in zip(bk["Mouse"], bk["retrain"])]
log("replay done")

d = blocks.merge(bc, on=["Mouse", "retrain"]).merge(bt, on=["Mouse", "retrain"]).merge(bk, on=["Mouse", "retrain"])
d.to_csv(CACHE / "policy_deep_block_features.csv", index=False)

def mixed(df, m, extra="", z=True):
    dd = df.dropna(subset=[m, "age10", "exposure", "sex"]).copy()
    dd["y"] = (dd[m] - dd[m].mean()) / dd[m].std() if z else dd[m]
    res = smf.mixedlm(f"y ~ age10 + exposure + C(sex){extra}", dd, groups=dd["Mouse"]).fit(reml=True, method=["lbfgs", "powell"])
    ci = res.conf_int(); out = {"measure": m, "n_blocks": int(len(dd)), "n_mice": int(dd["Mouse"].nunique())}
    for tag, term in [("age", "age10"), ("exp", "exposure")]:
        out.update({tag: float(res.params[term]), f"{tag}_lo": float(ci.loc[term, 0]), f"{tag}_hi": float(ci.loc[term, 1]), f"{tag}_p": float(res.pvalues[term])})
    out["_res"] = res; return out
def table(ms, **kw):
    return pd.DataFrame([{k: v for k, v in mixed(d, m, **kw).items() if k != "_res"} for m in ms])

kern = table(KERNEL + ["intercept", "sticky-Q α", "sticky-Q β", "sticky-Q κ", "LR policy entropy (bits)"]); kern.to_csv(CACHE / "policy_deep_A_kernel_models.csv", index=False)
comm = table(COMMIT); comm.to_csv(CACHE / "policy_deep_B_commitment_models.csv", index=False)
thr = table(THIRDS); thr.to_csv(CACHE / "policy_deep_C_session_thirds_models.csv", index=False)
TIM = ["accuracy", "win-stay", "LR reward weight lag 1", "Exploitation occupancy", "Bias occupancy (L+R)"]
tim = table(TIM).merge(table(TIM, extra=" + iti_z + dur_z").add_prefix("adj_").rename(columns={"adj_measure": "measure"}), on="measure")
tim.to_csv(CACHE / "policy_deep_D_timing_adjusted.csv", index=False)
pol_z = mixed(d, "policy-implied P(high)"); pol_raw = mixed(d, "policy-implied P(high)", z=False)
real_raw = mixed(d, "accuracy", z=False)
pd.DataFrame([{k: v for k, v in x.items() if k != "_res"} | {"units": u} for x, u in [(pol_z, "SD"), (pol_raw, "P(high)"), (real_raw, "P(high) real")]]).to_csv(CACHE / "policy_deep_E_policy_implied_accuracy.csv", index=False)
pd.set_option("display.width", 220)
for name, tb in [("kernel", kern), ("commitment", comm), ("thirds", thr)]:
    print(f"--- {name}"); print(tb[["measure", "age", "age_p", "exp", "exp_p"]].round(3).to_string(index=False))
print("--- timing"); print(tim[["measure", "age", "age_p", "adj_age", "adj_age_p"]].round(3).to_string(index=False))
print(f"--- policy-implied P(high): age {pol_raw['age']*100:+.2f} pp / 10 wk (p={pol_raw['age_p']:.2g}), exposure {pol_raw['exp']*100:+.2f} pp (p={pol_raw['exp_p']:.2g}); "
      f"real accuracy: age {real_raw['age']*100:+.2f} pp, exposure {real_raw['exp']*100:+.2f} pp; r(policy-implied, real) = {d[['policy-implied P(high)', 'accuracy']].corr().iloc[0, 1]:.2f}")

# ------------------------------------------------------------------ figure: the same mice, younger vs older, practice removed, real units
FEATS = KERNEL[:K] + COMMIT + THIRDS + ["accuracy", "policy-implied P(high)"]
BETA = {c: mixed(d, c, z=False)["exp"] for c in FEATS}
dd = d.copy()
for c in FEATS:
    dd[c] = dd[c] - BETA[c] * (dd["exposure"] - 1)          # remove the population practice effect
cnt = dd.groupby("Mouse").size(); dd = dd[dd["Mouse"].isin(cnt[cnt >= 3].index)].sort_values(["Mouse", "age_wk"])
early = dd.groupby("Mouse").head(1).set_index("Mouse"); late = dd.groupby("Mouse").tail(1).set_index("Mouse")
n_m, age_e, age_l = len(early), early["age_wk"].median(), late["age_wk"].median()
EC, LC = "#2E86C1", "#C0392B"
LABE, LABL = f"{n_m} mice at their earliest re-exposure (median age {age_e:.0f} wk)", f"the same mice at their latest (median age {age_l:.0f} wk)"
def pair_lines(ax, cols, xt, xlabel, ylabel):
    x = np.arange(len(cols))
    for df_, col, lab in [(early, EC, LABE), (late, LC, LABL)]:
        ax.errorbar(x, df_[cols].mean(), yerr=df_[cols].sem(), color=col, marker="o", ms=ps.MS - 1, lw=ps.LW_LINE, capsize=3, label=lab)
    ax.set_xticks(x); ax.set_xticklabels(xt); ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
TFS = ps.FS_LEGEND + 1
fig, axes = plt.subplots(2, 3, figsize=(18, 11.5), gridspec_kw={"wspace": 0.45, "hspace": 0.8}); fig.subplots_adjust(bottom=0.17, top=0.84)
ax = axes[0, 0]; pair_lines(ax, KERNEL[:K], [str(k) for k in range(1, K + 1)], "how many trials back the reward was", "pull of that reward\n(log-odds weight)")
ax.set_title("A  How much does a past reward\n    pull the next choice? When older,\n    only the most recent one pulls less", loc="left", fontsize=TFS)
ax = axes[0, 1]; pair_lines(ax, [f"stay after {k} rewarded" for k in range(1, 4)], ["1", "2", "3"], "rewards in a row on the same side", "P(stay on that side)")
ax.set_title("B  Do they stick with a side that is\n    paying off? Less after one reward;\n    the gap closes by three", loc="left", fontsize=TFS)
ax = axes[0, 2]; pair_lines(ax, [f"switch after {k} losses" for k in range(1, 4)], ["1", "2", "3"], "losses in a row on the same side", "P(switch to the other side)")
ax.set_title("C  Do they leave a side that stops\n    paying? Less, and the gap widens\n    with repeated losses", loc="left", fontsize=TFS)
ax = axes[1, 0]; pair_lines(ax, [f"accuracy third {i}" for i in (1, 2, 3)], ["first", "middle", "last"], "part of the session", "P(chose the better side)")
ax.set_title("D  Accuracy through a session:\n    lower when older from the first\n    third on, so this is not fatigue", loc="left", fontsize=TFS)
ax = axes[1, 1]; pair_lines(ax, [f"win-stay third {i}" for i in (1, 2, 3)], ["first", "middle", "last"], "part of the session", "P(stay after a win)")
ax.set_title("E  Win-stay through a session:\n    the age gap is small at the start\n    and grows toward the end", loc="left", fontsize=TFS)
ax = axes[1, 2]; x = np.arange(2); w = 0.38
for jj, (col, hatch, alpha, labl) in enumerate([("accuracy", None, 1.0, "real mice"), ("policy-implied P(high)", "//", 0.45, "each mouse's fitted strategy replayed\non the same 30 schedules")]):
    ax.bar(x + (jj - 0.5) * w, [early[col].mean(), late[col].mean()], w, yerr=[early[col].sem(), late[col].sem()], color=[EC, LC], alpha=alpha, hatch=hatch, edgecolor="white", capsize=3, label=labl)
ax.set_xticks(x); ax.set_xticklabels(["younger", "older"]); ax.set_ylabel("P(chose the better side)"); ax.set_ylim(0.5, 0.72)
ax.set_title("F  Is it the strategy? Replaying each\n    mouse's fitted strategy on identical\n    schedules reproduces the age gap", loc="left", fontsize=TFS)
ax.legend(frameon=False, fontsize=ps.FS_LEGEND - 3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
for a in axes.ravel(): ps.despine(a)
fig.legend(handles=[Line2D([], [], color=EC, marker="o", lw=ps.LW_LINE, label=LABE), Line2D([], [], color=LC, marker="o", lw=ps.LW_LINE, label=LABL)],
           loc="upper center", bbox_to_anchor=(0.5, 0.975), ncol=2, frameon=False, fontsize=ps.FS_LEGEND)
fig.text(0.01, 0.003, f"Each mouse's earliest vs latest re-exposure block (mice with >= 3 blocks), practice effect subtracted so the gap is age alone; mean ± SEM across mice.\n"
         f"The p-values in the text come from mixed models on all {len(d)} blocks with age and exposure as separate terms.", fontsize=ps.FS_ANNOT - 3, color=ps.GREY, va="bottom")
path = ps.save(fig, FIG / "S3_20_policy_anatomy.svg"); plt.close(fig); ps.assert_text_is_text(path); log(f"saved {path.name}")

rw, cw = kern.iloc[:K], kern.iloc[K:2 * K]
qp = kern[kern["measure"].isin(["sticky-Q α", "sticky-Q β", "sticky-Q κ", "LR policy entropy (bits)", "intercept"])].reset_index(drop=True)
man = {"scripts": [str(HERE / "build_section3_policy_deep.py")], "not_built": [], "notes": "anatomy of the policy-level aging effect",
       "figures": [{"id": "S3_20", "file": str(path), "title": "Which part of the policy ages", "size_in": "18 x 11",
                    "description": "Same-animal comparison: each mouse's earliest vs latest re-exposure block with the population practice effect removed, real units, mean ± SEM across mice. A: weight given to a reward k trials back. B: P(stay) after 1-3 rewards in a row. C: P(switch) after 1-3 losses in a row. D-E: accuracy and win-stay by session third. F: real accuracy vs each mouse's fitted policy replayed on identical schedules. Mixed-model statistics are in cache/policy_deep_*.csv.",
                    "data_sources": ["cache/individual_block_scores.csv", "cache/trials_classified_marmoset_thresholds.parquet"],
                    "key_numbers": {"reward_weight_age_effects_lag1_5": [round(float(x), 3) for x in rw["age"]], "choice_weight_age_effects_lag1_5": [round(float(x), 3) for x in cw["age"]],
                                    "stay_after_3_rewarded_age": round(float(comm.iloc[2]["age"]), 3), "stay_after_3_rewarded_p": float(comm.iloc[2]["age_p"]),
                                    "accuracy_age_by_third": [round(float(x), 3) for x in thr.iloc[:3]["age"]], "winstay_age_by_third": [round(float(x), 3) for x in thr.iloc[3:]["age"]],
                                    "timing_adjusted": {m: [round(a, 3), round(b, 3)] for m, a, b in zip(tim["measure"], tim["age"], tim["adj_age"])},
                                    "policy_implied_age_pp_per_10wk": round(pol_raw["age"] * 100, 2), "policy_implied_exposure_pp": round(pol_raw["exp"] * 100, 2),
                                    "sticky_Q": {m: [round(a, 3), float(p)] for m, a, p in zip(qp["measure"], qp["age"], qp["age_p"])}}}]}
(SEC / "manifest_policy_deep.json").write_text(json.dumps(man, indent=1)); log("manifest written")
