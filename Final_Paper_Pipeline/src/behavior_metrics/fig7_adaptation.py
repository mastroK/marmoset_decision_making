"""Figure 7 (rebuilt 2026-11-04): one value-guided choice process. Adaptation
after reversals (fast vs slow blocks) and the value dependence of exploration,
on unsupervised K-means states, compared with a single-process (mode-free) agent.

No rule-based state labels are used anywhere in this module. States come from
`kmeans_states` (one model fitted on all 80-20 trials, applied unchanged to
real and simulated data). Two labels per trial:

  KMeans_State       canonical label (rolling window ends on the current trial)
  KMeans_State_prev  previous-window label (window ends on trial t-1), used
                     whenever a state is related to the choice made on trial t

Fast / slow adaptation is a BLOCK-level label (state_classifier.
label_block_adaptation_speed: mean reward over the first `adaptation_window`
trials after a genuine reversal >= threshold -> fast). Every post-reversal
quantity compared between fast and slow blocks is measured only on trials
whose own rolling window lies entirely after that classification window
(Trials_Since_Transition >= adaptation_window + rolling_window - 1), so it
cannot be definitionally tied to the split.

Single-process (mode-free) agents, simulated on each animal's real sessions
and block sequence (p = 0.8 / 0.2), features recomputed exactly as for the
animals, labelled with the SAME K-means model:

  "history" (main, from 2026-11-04): history_agent.py, a 5-lag choice /
            reward-history logistic regression fitted on each animal's own
            80-20 data (fig8_kmeans.fit_history_checked), history reset every
            session. It reproduces each animal's state occupancy.
  "sticky"  (sensitivity): the fitted Q-learning + choice-kernel model
            (alpha, beta, kappa; values and kernel reset every session).

For BOTH agents, Q-values on the simulated data are computed exactly as for
the animal: the animal's own fitted choice-kernel Q-learning model (50-start
fit on its real data, values reset per session) is run over the simulated
choices and outcomes (Q_right - Q_left depends only on that animal's alpha).
Agent and animal data then go through identical analysis.
"""

import math
import numpy as np
import pandas as pd
from scipy import stats

from . import kmeans_states as kms
from . import kernel_models as km
from . import history_agent
from . import q_following_model as qmodel
from . import random_exploration_null as ren
from . import state_classifier
from . import state_taxonomy_v7 as sx7

STATES_4 = kms.STATES_4
EXPLORATION, EXPLOITATION = "Exploration", "Exploitation"


# ---------------------------------------------------------------- model fit
def fit_animal_job(args):
    """(animal, df_animal, x0, bounds, n_starts, seed) -> one-row DataFrame
    from q_following_model.fit_sticky_qlearning (per-session reset)."""
    animal, d, x0, bounds, n_starts, seed = args
    return qmodel.fit_sticky_qlearning(d, x0, bounds, n_starts=n_starts, seed=seed, reset_per_session=True)


def add_qdiff_by_animal(df, params_by_animal):
    """Q_right - Q_left before each choice from each animal's own parameters
    (Q reset to 0.5 every session; only alpha shapes the values)."""
    parts = []
    for animal, g in df.groupby("Animal_Name", sort=True):
        g = g.sort_values(["Session_ID", "Trial"])
        parts.append(ren.add_qdiff(g, params_by_animal[animal][0]))
    return pd.concat(parts).sort_values(["Animal_Name", "Session_ID", "Trial"]).reset_index(drop=True)


# ---------------------------------------------------------------- labelling
def label_trials(df, model, rolling_window, adaptation_window, fast_threshold):
    """Canonical and previous-window K-means labels, the previous-window
    reward rate (the feature used to bin Exploration in panel d), choice
    switches, and the block-level fast/slow label. Returns (df, block_labels)."""
    d = df.sort_values(["Animal_Name", "Session_ID", "Trial"]).reset_index(drop=True)
    d = kms.assign_states(d, model)
    d = kms.assign_states_prev_window(d, model, rolling_window)
    prev = sx7.rebuild_rolling_features_excluding_current_trial(d, rolling_window)
    # rolling sums carry float error (0.6 can come out as 0.59999...): round before binning
    d["Prev_Rolling_Accuracy"] = prev["Rolling_Accuracy"].round(6).values
    d["Switch"] = d.groupby("Session_ID")["Choice_Binary"].diff().abs()
    blocks = state_classifier.label_block_adaptation_speed(d, adaptation_window, fast_threshold)
    speed = {(r.Session_ID, r.BlockCount): r.adaptation_speed for r in blocks.itertuples()}
    d["Adaptation_Speed"] = [speed.get(k) for k in zip(d["Session_ID"], d["BlockCount"])]
    return d, blocks


def post_window(d, start):
    """Trials of fast/slow-labelled blocks from `start` trials after the reversal on."""
    return d[d["Adaptation_Speed"].notna() & (d["Trials_Since_Transition"] >= start)]


# ---------------------------------------------------------------- panel a
def reversal_aligned_accuracy(d, blocks, before, after, acc_col="High_Prob"):
    """One row per (block, position): P(choice of the high-probability option
    of the block in force at that trial) from `before` trials before to `after`
    trials after each labelled reversal (position 0 = first trial of the new
    block), within session."""
    rows = []
    idx_first = d.groupby(["Session_ID", "BlockCount"], sort=False).head(1)
    first = {(s, b): i for s, b, i in zip(idx_first["Session_ID"], idx_first["BlockCount"], idx_first.index)}
    sess = d["Session_ID"].to_numpy(); acc = d[acc_col].to_numpy(float)
    for r in blocks.itertuples():
        i0 = first[(r.Session_ID, r.BlockCount)]
        for pos in range(-before, after + 1):
            j = i0 + pos
            if 0 <= j < len(d) and sess[j] == r.Session_ID:
                rows.append((r.Animal_Name, r.Session_ID, r.BlockCount, r.adaptation_speed, pos, acc[j]))
    return pd.DataFrame(rows, columns=["Animal_Name", "Session_ID", "BlockCount", "speed", "position", "accuracy"])


def aligned_animal_means(aligned):
    a = aligned.groupby(["Animal_Name", "speed", "position"])["accuracy"].agg(["mean", "count"]).reset_index()
    a = a.rename(columns={"mean": "accuracy", "count": "n_blocks"})
    g = a.groupby(["speed", "position"])["accuracy"].agg(mean="mean", sem="sem", n_animals="count").reset_index()
    return a, g


# ---------------------------------------------------------------- panels b, c
def composition_by_speed(d_post, state_col="KMeans_State"):
    """Per animal x speed: fraction of post-window trials in each of the 4 states."""
    x = d_post.dropna(subset=[state_col])
    c = x.groupby(["Animal_Name", "Adaptation_Speed"])[state_col].value_counts(normalize=True).rename("fraction")
    c = c.reset_index().pivot_table(index=["Animal_Name", "Adaptation_Speed"], columns=state_col,
                                    values="fraction", fill_value=0.0)
    for s in STATES_4:
        if s not in c:
            c[s] = 0.0
    n = x.groupby(["Animal_Name", "Adaptation_Speed"]).size().rename("n_trials")
    return c[STATES_4].join(n).reset_index()


def wsls_q_by_speed(d_post):
    """Per animal x speed, pooled over that animal's post-window trials:
    win-stay = P(no switch | trial t-1 rewarded), lose-switch = P(switch |
    t-1 unrewarded), Q-adherence = P(choice of the higher-Q option; exact Q
    ties excluded). Trial t-1 is always inside the session (Switch is NaN on
    a session's first trial)."""
    x = d_post.dropna(subset=["Switch"]).copy()
    x["Prev_Outcome"] = x["_prev_outcome"]
    rows = []
    for (a, s), g in x.groupby(["Animal_Name", "Adaptation_Speed"]):
        w, l = g[g["Prev_Outcome"] == 1], g[g["Prev_Outcome"] == 0]
        q = g[g["Q_diff"] != 0]
        hq = ((q["Choice_Binary"] == 1) == (q["Q_diff"] > 0)).mean()
        rows.append({"Animal_Name": a, "Adaptation_Speed": s, "win_stay": float((w["Switch"] == 0).mean()),
                     "lose_switch": float((l["Switch"] == 1).mean()), "q_adherence": float(hq),
                     "n_win": int(len(w)), "n_lose": int(len(l)), "n_q": int(len(q))})
    return pd.DataFrame(rows)


def add_prev_outcome(d):
    d = d.copy()
    d["_prev_outcome"] = d.groupby("Session_ID")["Outcome_Binary"].shift(1)
    return d


def paired_t(wide, a, b):
    """Paired t-test across animals of column a vs column b (rows = animals)."""
    w = wide[[a, b]].dropna()
    t, p = stats.ttest_rel(w[a], w[b])
    diff = w[a] - w[b]
    return {"mean_" + a: float(w[a].mean()), "sem_" + a: float(w[a].sem()), "mean_" + b: float(w[b].mean()),
            "sem_" + b: float(w[b].sem()), "mean_diff": float(diff.mean()), "sem_diff": float(diff.sem()),
            "t": float(t), "df": int(len(w) - 1), "p": float(p), "n_animals": int(len(w))}


def one_sample_t(x, popmean=0.0):
    x = pd.Series(x).dropna()
    t, p = stats.ttest_1samp(x, popmean)
    return {"mean": float(x.mean()), "sem": float(x.sem()), "t": float(t), "df": int(len(x) - 1), "p": float(p),
            "n_animals": int(len(x))}


# ---------------------------------------------------------------- panel d
def bin_reward_rate(values, edges):
    """Bin index 0..len(edges)-2, left-closed bins with the last bin closed
    on both sides ([0, .2), [.2, .4), ..., [.8, 1.0]). NaN -> -1."""
    v = np.asarray(values, float)
    out = np.digitize(v, edges[1:-1], right=False)
    out[np.isnan(v)] = -1
    return out


def bin_labels(edges):
    return [f"[{edges[i]:.1f}, {edges[i + 1]:.1f}{']' if i == len(edges) - 2 else ')'}" for i in range(len(edges) - 1)]


def _logit_slope(x, y, max_iter=50):
    """Logistic regression y ~ b0 + b1 x by Newton-Raphson; returns (b1, se)
    or (nan, nan) if it fails to converge or the data are separable."""
    X = np.column_stack([np.ones_like(x), x])
    b = np.zeros(2)
    for _ in range(max_iter):
        eta = np.clip(X @ b, -30, 30)
        p = 1.0 / (1.0 + np.exp(-eta))
        W = p * (1 - p)
        H = X.T @ (X * W[:, None])
        try:
            step = np.linalg.solve(H, X.T @ (y - p))
        except np.linalg.LinAlgError:
            return float("nan"), float("nan")
        b = b + step
        if np.max(np.abs(step)) < 1e-8:
            break
    else:
        return float("nan"), float("nan")
    if not np.all(np.isfinite(b)) or abs(b[1]) > 100:
        return float("nan"), float("nan")
    eta = np.clip(X @ b, -30, 30); p = 1.0 / (1.0 + np.exp(-eta))
    cov = np.linalg.inv(X.T @ (X * (p * (1 - p))[:, None]))
    return float(b[1]), float(math.sqrt(cov[1, 1]))


def exploration_slopes_by_bin(d, edges, min_trials, state_col="KMeans_State_prev",
                              rate_col="Prev_Rolling_Accuracy"):
    """Per animal x reward-rate bin, within `state_col` == Exploration trials
    (exact Q ties excluded): logistic slope of choosing right on Q_diff.
    Bins with < min_trials trials, or one choice only, get slope NaN."""
    x = d[(d[state_col] == EXPLORATION) & (d["Q_diff"] != 0)]
    b = bin_reward_rate(x[rate_col].to_numpy(), np.asarray(edges, float))
    rows = []
    for animal in sorted(x["Animal_Name"].unique()):
        am = (x["Animal_Name"] == animal).to_numpy()
        for j in range(len(edges) - 1):
            m = am & (b == j)
            n = int(m.sum())
            y = x["Choice_Binary"].to_numpy(float)[m]
            q = x["Q_diff"].to_numpy(float)[m]
            slope, se = (float("nan"), float("nan"))
            if n >= min_trials and 0 < y.sum() < n:
                slope, se = _logit_slope(q, y)
            rows.append({"Animal_Name": animal, "bin": j, "n_trials": n, "slope": slope, "se": se,
                         "mean_abs_qdiff": float(np.abs(q).mean()) if n else float("nan")})
    return pd.DataFrame(rows)


def interaction_by_animal(d, state_col="KMeans_State_prev", rate_col="Prev_Rolling_Accuracy"):
    """Robustness for the gradient: within Exploration, per animal,
    logit P(right) = b0 + b1 Q_diff + b2 r + b3 Q_diff * r (r = previous-window
    reward rate, centred within animal). b3 > 0 = value-dependence grows with
    reward rate. Returns per-animal b3."""
    x = d[(d[state_col] == EXPLORATION) & (d["Q_diff"] != 0)].dropna(subset=[rate_col])
    rows = []
    for animal, g in x.groupby("Animal_Name"):
        q = g["Q_diff"].to_numpy(float); r = g[rate_col].to_numpy(float); r = r - r.mean()
        y = g["Choice_Binary"].to_numpy(float)
        X = np.column_stack([np.ones_like(q), q, r, q * r]); b = np.zeros(4); ok = False
        for _ in range(50):
            p = 1.0 / (1.0 + np.exp(-np.clip(X @ b, -30, 30)))
            H = X.T @ (X * (p * (1 - p))[:, None])
            step = np.linalg.solve(H, X.T @ (y - p)); b = b + step
            if np.max(np.abs(step)) < 1e-8:
                ok = True; break
        rows.append({"Animal_Name": animal, "interaction": float(b[3]) if ok else float("nan"),
                     "slope_at_mean_rate": float(b[1]) if ok else float("nan"), "n_trials": int(len(g))})
    return pd.DataFrame(rows)


def exploration_occupancy(d, edges, state_col="KMeans_State_prev", rate_col="Prev_Rolling_Accuracy"):
    """Per animal: fraction of all labelled trials in Exploration, and the
    fraction of all labelled trials that are Exploration in each reward-rate bin."""
    rows = []
    for animal, g in d.dropna(subset=[state_col]).groupby("Animal_Name"):
        e = g[g[state_col] == EXPLORATION]
        b = bin_reward_rate(e[rate_col].to_numpy(), np.asarray(edges, float))
        row = {"Animal_Name": animal, "occupancy": float(len(e) / len(g))}
        for j in range(len(edges) - 1):
            row[f"occ_bin{j}"] = float((b == j).sum() / len(g))
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- all metrics for one data set
def calibration_occupancy(d, post_rev_window, state_col="KMeans_State"):
    """Per animal: fraction of labelled trials in Exploitation, Exploration and
    Bias (Left + Right), excluding the first `post_rev_window` trials of every
    reversal block (the post-reversal window), as fig8_kmeans.agent_calibration."""
    x = d[d[state_col].notna() & ~(d["Adaptation_Speed"].notna() & (d["Trials_Since_Transition"] < post_rev_window))]
    rows = []
    for a, g in x.groupby("Animal_Name"):
        vc = g[state_col].value_counts(normalize=True)
        rows.append({"Animal_Name": a, EXPLOITATION: float(vc.get(EXPLOITATION, 0.0)),
                     EXPLORATION: float(vc.get(EXPLORATION, 0.0)),
                     "Bias": float(vc.get("Left Bias", 0.0) + vc.get("Right Bias", 0.0)), "n_trials": int(len(g))})
    return pd.DataFrame(rows)


def dataset_metrics(d, post_start, edges, min_trials, low_bin, high_bin, pre_n=10, post_rev_window=5):
    """Every per-animal statistic compared between animals and agent.
    Returns a dict of tidy DataFrames keyed by panel. `pre_n`: number of
    trials before the reversal averaged for the pre-reversal accuracy;
    `post_rev_window`: trials excluded after each reversal for the
    calibration occupancy."""
    dp = add_prev_outcome(d)
    blk = (d.dropna(subset=["Adaptation_Speed"]).groupby(["Session_ID", "BlockCount"], sort=False)
           [["Animal_Name", "Adaptation_Speed"]].first().reset_index().rename(columns={"Adaptation_Speed": "adaptation_speed"}))
    pre = reversal_aligned_accuracy(d, blk, pre_n, -1)
    pre = (pre.groupby(["Animal_Name", "speed"])["accuracy"].mean().rename("pre_accuracy").reset_index()
           .rename(columns={"speed": "Adaptation_Speed"}))
    post = post_window(dp, post_start)
    comp = composition_by_speed(post, "KMeans_State")
    wq = wsls_q_by_speed(post)
    acc = post.groupby(["Animal_Name", "Adaptation_Speed"])["High_Prob"].mean().rename("post_accuracy").reset_index()
    blocks = d.dropna(subset=["Adaptation_Speed"]).groupby(["Animal_Name", "Session_ID", "BlockCount"])["Adaptation_Speed"].first()
    frac_fast = (blocks == "fast").groupby(level=0).mean().rename("frac_fast").reset_index()
    sl = exploration_slopes_by_bin(d, edges, min_trials)
    w = sl.pivot(index="Animal_Name", columns="bin", values="slope")
    grad = (w.get(high_bin) - w.get(low_bin)).rename("gradient").reset_index()
    inter = interaction_by_animal(d)
    occ = exploration_occupancy(d, edges)
    occ_canon = d.dropna(subset=["KMeans_State"]).groupby("Animal_Name")["KMeans_State"].apply(
        lambda s: (s == EXPLORATION).mean()).rename("occupancy_canonical").reset_index()
    # fast - slow differences per animal (for the agent comparison of panels a-c)
    m = (comp.merge(wq, on=["Animal_Name", "Adaptation_Speed"]).merge(acc, on=["Animal_Name", "Adaptation_Speed"])
         .merge(pre, on=["Animal_Name", "Adaptation_Speed"]))
    cols = ["pre_accuracy", "post_accuracy", EXPLOITATION, EXPLORATION, "Left Bias", "Right Bias", "win_stay", "lose_switch", "q_adherence"]
    piv = m.set_index(["Animal_Name", "Adaptation_Speed"])[cols].unstack("Adaptation_Speed")
    fs = pd.DataFrame({c: piv[(c, "fast")] - piv[(c, "slow")] for c in cols}).reset_index()
    return {"composition": comp, "wsls_q": wq, "post_accuracy": acc, "pre_accuracy": pre, "frac_fast": frac_fast, "slopes": sl,
            "gradient": grad, "interaction": inter, "occupancy": occ, "occupancy_canonical": occ_canon,
            "fast_minus_slow": fs, "calibration_occupancy": calibration_occupancy(d, post_rev_window)}


# ---------------------------------------------------------------- one simulated data set
def simulate_history_feature_df(df_animal, theta, seed, rolling_window, p_high=0.8):
    """Replace one animal's choices and outcomes with the history agent's (same
    sessions, trial counts and block sequence; history reset per session) and
    recompute every feature column exactly as for the animals."""
    d = df_animal.sort_values(["Session_ID", "Trial"]).reset_index(drop=True).copy()
    sess = d["Session_ID"].to_numpy()
    start = np.r_[True, sess[1:] != sess[:-1]]
    ch, rw = history_agent.simulate(theta, d["High_Prob_Is_Right"].to_numpy(bool), start, p_high,
                                    np.random.default_rng(seed))
    d["Choice_Binary"], d["Outcome_Binary"] = ch, rw
    return ren._recompute_features(d, rolling_window)


def simulate_and_label(df, params_by_animal, model, rolling_window, adaptation_window, fast_threshold, seed, sim_i,
                       agent="sticky", theta_by_animal=None):
    """One simulated data set (all animals). `params_by_animal` = each animal's
    fitted choice-kernel parameters [alpha, beta, kappa]: the generating model
    for agent='sticky', and in every case the model whose Q-values are run over
    the simulated choices (Q_diff). agent='history' simulates from
    `theta_by_animal` (history_agent coefficients)."""
    parts = []
    for k, (animal, g) in enumerate(df.groupby("Animal_Name", sort=True)):
        if agent == "sticky":
            sim = ren.simulate_feature_df(g, params_by_animal[animal], "single", seed + 1000 * k + sim_i, rolling_window)
        elif agent == "history":
            sim = simulate_history_feature_df(g, theta_by_animal[animal], seed + 1000 * k + sim_i, rolling_window)
        else:
            raise ValueError(agent)
        parts.append(ren.add_qdiff(sim, params_by_animal[animal][0]))
    d = pd.concat(parts, ignore_index=True)
    d, _ = label_trials(d, model, rolling_window, adaptation_window, fast_threshold)
    return d


def agent_job(args):
    """(sim index, df, params, kmeans model, rolling_window, adaptation_window,
    fast_threshold, seed, post_start, edges, min_trials, low_bin, high_bin, pre_n,
    agent, theta_by_animal) -> dataset_metrics dict for one simulated data set
    (all animals), each frame tagged with the sim index."""
    (i, df, params, model, W, aw, thr, seed, post_start, edges, min_trials, low_bin, high_bin, pre_n,
     agent, theta) = args
    d = simulate_and_label(df, params, model, W, aw, thr, seed, i, agent=agent, theta_by_animal=theta)
    out = dataset_metrics(d, post_start, edges, min_trials, low_bin, high_bin, pre_n, post_rev_window=aw)
    for v in out.values():
        v.insert(0, "sim", i)
    return out


def stack_agent(results):
    keys = results[0].keys()
    return {k: pd.concat([r[k] for r in results], ignore_index=True) for k in keys}


def compare_to_agent(real_by_animal, agent_long, value_col, one_sided="greater"):
    """Per animal: real value, agent mean / 2.5-97.5 percentiles over sims,
    empirical p. one_sided='greater': p = (1 + #{agent >= real}) / (1 + n);
    'two': two-sided version. Plus the across-animal mean vs the
    distribution of the agent's across-animal mean (each sim covers all
    animals), and a paired t-test across animals of real minus agent mean."""
    rows = []
    for animal, real in real_by_animal.items():
        v = agent_long.loc[agent_long["Animal_Name"] == animal, value_col].dropna().to_numpy()
        rows.append(_cmp_row(animal, real, v, one_sided))
    per = pd.DataFrame(rows)
    agent_mean_by_sim = agent_long.groupby("sim")[value_col].mean().dropna().to_numpy()
    grp = _cmp_row("mean_across_animals", float(np.nanmean(list(real_by_animal.values()))), agent_mean_by_sim, one_sided)
    ok = per.dropna(subset=["real", "agent_mean"])
    t, p = stats.ttest_rel(ok["real"], ok["agent_mean"])
    grp_t = {"mean_real_minus_agent": float((ok["real"] - ok["agent_mean"]).mean()),
             "sem": float((ok["real"] - ok["agent_mean"]).sem()), "t": float(t), "df": int(len(ok) - 1), "p": float(p)}
    return per, grp, grp_t


def _cmp_row(name, real, v, one_sided):
    n = len(v)
    if n == 0 or not np.isfinite(real):
        return {"Animal_Name": name, "real": real, "agent_mean": float("nan"), "agent_lo95": float("nan"),
                "agent_hi95": float("nan"), "n_sims_valid": n, "p_empirical": float("nan")}
    lo, hi = np.percentile(v, [2.5, 97.5])
    if one_sided == "greater":
        p = (1 + (v >= real).sum()) / (1 + n)
    elif one_sided == "less":
        p = (1 + (v <= real).sum()) / (1 + n)
    else:
        p = min(1.0, 2 * min((1 + (v >= real).sum()) / (1 + n), (1 + (v <= real).sum()) / (1 + n)))
    return {"Animal_Name": name, "real": float(real), "agent_mean": float(v.mean()), "agent_lo95": float(lo),
            "agent_hi95": float(hi), "n_sims_valid": int(n), "p_empirical": float(p)}
