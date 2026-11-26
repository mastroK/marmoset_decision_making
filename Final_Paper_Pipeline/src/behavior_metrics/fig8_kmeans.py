"""Figure 8 (three reward schedules: 80-20, 90-10, 100-0) with the unsupervised
K-means states (adopted 2026-11-04; replaces the rule-based classify_state_v7).

One K-means model (`kmeans_states.fit_kmeans_states`, fitted once on every trial
of the main 80-20 data set, exactly as in Figures 6-7) labels all three schedules
unchanged. This module holds the Figure 8 analyses that sit on top of those labels:

* `rebuild_condition_features` -- the per-trial features of each schedule rebuilt
  with `state_features.build_state_features_df`, i.e. with the SAME code that built
  the model's 80-20 training features (see the function docstring for why the
  three-condition loader's own feature columns are not used as they are).
* occupancy, state-conditioned win-stay / lose-switch and switch-after-k-losses,
  each returned one row per animal;
* `rm_stats` -- repeated-measures statistics across schedules (one value per animal
  and schedule): one-way RM ANOVA (with Greenhouse-Geisser correction), Friedman
  test, and paired post-hoc t-tests with Holm correction;
* a fixed-policy null: each animal's own 80-20 sticky Q-learning policy is replayed
  on the real trial-by-trial schedule of every condition, the synthetic choices are
  turned into the same features and labelled with the same K-means model, and the
  real across-schedule changes are compared with the changes this unchanging policy
  produces.

Definitions used throughout (trials are ordered by Session_ID, Trial; nothing is
carried across sessions):

* Reversal: the first trial of a block whose high-probability side differs from the
  previous block's (BlockCount increments that do not flip the side are not
  reversals). Post-reversal window: the first `window` trials of such a block.
* Win-stay / lose-switch "within state S": decisions at trial t whose preceding
  trial t-1 (the trial whose outcome is being responded to) is labelled S. The
  label of t-1 is built from trials t-5..t-1, so it never contains the choice at t.
* Switch after k losses "within Exploitation": the decision at t follows exactly k
  consecutive unrewarded trials on the same option (t-k..t-1), and the trial just
  before that run (t-k-1, the last trial before the losses began) is labelled
  Exploitation. Anchoring the state before the losses keeps the losses themselves
  out of the label (with a 5-trial window, two losses already move Rolling_Accuracy
  out of the Exploitation range, so a label at t-1 leaves almost no trials at k>=2).
  The last bin pools k >= `max_streak`.
"""

import numpy as np
import pandas as pd
from scipy import stats

from . import kmeans_states as kms
from . import history_agent
from ..features import state_features

RULE_BASED_COLS = ["Behavioral_State"]


# --------------------------------------------------------------------------- data
def rebuild_condition_features(dfs_loader, conditions, task_type, rolling_window):
    """Rebuild every schedule's trial features with `state_features.build_state_
    features_df` (the code that built the model's 80-20 training set).

    The three-condition loader (`cross_condition_3way.load_and_classify_3way`, via
    cross_species_comparison/run_pipeline_marmoset.py) computes the same quantities
    with the same 5-trial window and min_periods=3, but (i) it maps both options of
    a vertically arranged session (TopLeft/BottomLeft or TopRight/BottomRight) to
    the same side, so Choice_Binary, Rolling_PRight, Expected_PRight and
    Choice_Deviation are wrong in those sessions; (ii) it has no Signed_Deviation,
    which splits Bias into Left/Right; (iii) its PhysicalSwitch is the raw column,
    NaN on each session's first trial (state_features uses the choice difference
    with the first trial set to 0), so Rolling_Switch_Rate starts one trial later.
    Exact duplicate (Session_ID, Trial) rows (one 90-10 session in the merged file
    is present twice) are dropped first. The rule-based labels the loader adds are
    removed. Returns ({condition: df}, qc) where qc lists what was changed."""
    out, qc = {}, {}
    for c in conditions:
        d = dfs_loader[c].drop(columns=[x for x in RULE_BASED_COLS if x in dfs_loader[c].columns])
        n0 = len(d)
        dup = d.duplicated(["Session_ID", "Trial"], keep="first")
        dup_sessions = sorted(d.loc[dup, "Session_ID"].unique().tolist())
        d = d.loc[~dup]
        sides = d.groupby("Session_ID")["PhysicalChoice"].agg(
            lambda x: x.str.contains("Left").any() and x.str.contains("Right").any())
        vertical = sorted(sides.index[~sides].tolist())
        rebuilt = state_features.build_state_features_df(d, task_type, c, rolling_window)
        old = dfs_loader[c].drop_duplicates(["Session_ID", "Trial"]).set_index(["Session_ID", "Trial"])
        new = rebuilt.set_index(["Session_ID", "Trial"])
        agree = {}
        for col in ["Choice_Binary", "Rolling_Accuracy", "Rolling_Switch_Rate", "Choice_Deviation",
                    "Expected_PRight", "Trials_Since_Transition"]:
            a = old[col].reindex(new.index).astype(float)
            b = new[col].astype(float)
            both = a.notna() & b.notna()
            agree[col] = {"frac_equal_where_both_defined": float(np.isclose(a[both], b[both]).mean()),
                          "n_defined_in_only_one": int((a.isna() != b.isna()).sum())}
        qc[c] = {"n_rows_loader": int(n0), "n_duplicate_rows_dropped": int(dup.sum()),
                 "duplicate_sessions": dup_sessions, "n_vertical_sessions_recoded": len(vertical),
                 "vertical_sessions": vertical, "n_trials_after": int(len(rebuilt)),
                 "high_prob_value": float(rebuilt["ProbReward"].max()),
                 "low_prob_value": float(rebuilt["ProbReward"].min()),
                 "loader_vs_rebuilt_agreement": agree}
        out[c] = rebuilt
    return out, qc


def compare_features_on_shared_trials(df_ref, df_new, features, key=("Session_ID", "Trial")):
    """Fraction of trials (present in both frames) whose features are identical."""
    m = df_ref.merge(df_new, on=list(key), suffixes=("_ref", ""))
    res = {"n_shared_trials": int(len(m)), "n_shared_sessions": int(m["Session_ID"].nunique())}
    for f in features:
        a, b = m[f + "_ref"].astype(float), m[f].astype(float)
        both = a.notna() & b.notna()
        res[f] = {"frac_equal": float(np.isclose(a[both], b[both]).mean()),
                  "n_defined_in_only_one": int((a.isna() != b.isna()).sum())}
    return res


def add_reversal_columns(df, window):
    """Add `Is_Reversal_Block` (block entered by a side flip), `Post_Reversal`
    (first `window` trials of such a block) and `Session_Index` (trial index within
    the session). Requires High_Prob_Is_Right to be constant within a block."""
    d = df.sort_values(["Session_ID", "Trial"]).reset_index(drop=True)
    blk = (d.groupby(["Session_ID", "BlockCount"], sort=False)
           .agg(side=("High_Prob_Is_Right", "first"), first=("Block_Transition", "first")).reset_index())
    blk["prev_side"] = blk.groupby("Session_ID")["side"].shift(1)
    blk["Is_Reversal_Block"] = blk["prev_side"].notna() & (blk["side"] != blk["prev_side"])
    d = d.merge(blk[["Session_ID", "BlockCount", "Is_Reversal_Block"]], on=["Session_ID", "BlockCount"], how="left")
    d["Post_Reversal"] = d["Is_Reversal_Block"] & (d["Trials_Since_Transition"] < window)
    d["Session_Index"] = d.groupby("Session_ID").cumcount()
    return d


def reversal_table(df):
    """One row per reversal (Session_ID, BlockCount, Animal_Name) plus a count of
    block-count increments that did not flip the side."""
    blk = (df.groupby(["Session_ID", "BlockCount"], sort=False)
           .agg(Animal_Name=("Animal_Name", "first"), rev=("Is_Reversal_Block", "first"),
                bt=("Block_Transition", "first")).reset_index())
    rev = blk[blk["rev"]][["Session_ID", "BlockCount", "Animal_Name"]].reset_index(drop=True)
    n_nonflip = int(((blk["bt"] == 1) & (~blk["rev"])).sum())
    return rev, n_nonflip


def dataset_counts(df, state_col="KMeans_State"):
    return {"n_trials": int(len(df)), "n_trials_labelled": int(df[state_col].notna().sum()),
            "n_sessions": int(df["Session_ID"].nunique()), "n_animals": int(df["Animal_Name"].nunique()),
            "n_trials_by_animal": {a: int(n) for a, n in df["Animal_Name"].value_counts().sort_index().items()},
            "n_sessions_by_animal": {a: int(n) for a, n in df.groupby("Animal_Name")["Session_ID"].nunique().items()},
            "n_trials_post_reversal": int(df["Post_Reversal"].sum()),
            "frac_trials_post_reversal": float(df["Post_Reversal"].mean())}


def state_profiles(df, features, state_col="KMeans_State3", extra=("Signed_Deviation",)):
    """Mean feature values per state (and trial counts) in one data set."""
    cols = list(features) + [e for e in extra if e in df.columns]
    g = df.dropna(subset=[state_col]).groupby(state_col)
    prof = g[cols].mean()
    return {s: {**{f: float(prof.loc[s, f]) for f in cols}, "n_trials": int(g.size()[s])} for s in prof.index}


# --------------------------------------------------------------------------- per-animal measures
def occupancy_by_animal(df, states, exclude_post_reversal, state_col="KMeans_State"):
    """Fraction of each animal's labelled trials in each state; long format."""
    d = df[df[state_col].notna()]
    if exclude_post_reversal:
        d = d[~d["Post_Reversal"]]
    rows = []
    for a, g in d.groupby("Animal_Name"):
        vc = g[state_col].value_counts()
        for s in states:
            rows.append({"Animal_Name": a, "state": s, "occupancy": float(vc.get(s, 0) / len(g)),
                         "n_state_trials": int(vc.get(s, 0)), "n_trials": int(len(g))})
    return pd.DataFrame(rows)


def _session_arrays(df, state_col):
    d = df.sort_values(["Session_ID", "Trial"])
    sess = d["Session_ID"].to_numpy()
    start = np.r_[True, sess[1:] != sess[:-1]]
    return (d, d["Choice_Binary"].to_numpy(int), d["Outcome_Binary"].to_numpy(int),
            d[state_col].to_numpy(object), start)


def decision_table(df, state_col="KMeans_State"):
    """One row per decision t (every trial except a session's first), with the
    state and outcome of t-1, whether t is a switch, the length k of the run of
    consecutive unrewarded trials on the same option ending at t-1, and the state
    of the trial just before that run (t-k-1; None if the run reaches the session
    start)."""
    d, c, o, s, start = _session_arrays(df, state_col)
    n = len(c)
    idx = np.arange(n)
    # L[t]: same-option loss run ending at t (inclusive)
    cont = np.zeros(n, bool)
    cont[1:] = (o[1:] == 0) & (o[:-1] == 0) & (c[1:] == c[:-1]) & ~start[1:]
    grp = np.cumsum(~cont)
    L = (pd.Series(1, index=idx).groupby(grp).cumsum().to_numpy()) * (o == 0)
    sess_start_idx = np.maximum.accumulate(np.where(start, idx, 0))
    t = idx[~start]
    k = L[t - 1]
    onset = t - 1 - k
    onset_ok = onset >= sess_start_idx[t]
    onset_state = np.where(onset_ok, s[np.clip(onset, 0, None)], None)
    return pd.DataFrame({
        "Animal_Name": d["Animal_Name"].to_numpy()[t], "Session_ID": d["Session_ID"].to_numpy()[t],
        "prev_state": s[t - 1], "prev_outcome": o[t - 1], "switch": (c[t] != c[t - 1]).astype(int),
        "loss_run": k, "onset_state": onset_state,
        "prev_post_reversal": d["Post_Reversal"].to_numpy()[t - 1] if "Post_Reversal" in d else False,
    })


def wsls_by_prev_state(dec, states, min_trials, unit="session", min_per_session=None):
    """Per animal and state: win-stay = P(stay | t-1 rewarded and labelled S),
    lose-switch = P(switch | t-1 unrewarded and labelled S). Values from fewer than
    `min_trials` decisions are NaN.

    unit="session" (default since 26 Nov 2026): computed per session and averaged
    over the animal's sessions (a session contributes with at least
    wsls.MIN_TRIALS_PER_SESSION_STATE decisions after a win / after a loss);
    `min_trials` then applies to the decisions in the contributing sessions.
    unit="pooled" is the previous computation."""
    x = dec[dec["prev_state"].isin(states)]
    if unit == "session":
        from .wsls import session_averaged_wsls, MIN_TRIALS_PER_SESSION_STATE
        out = session_averaged_wsls(x, ["Animal_Name", "prev_state"], "Session_ID", "prev_outcome", "switch",
                                    MIN_TRIALS_PER_SESSION_STATE if min_per_session is None else min_per_session)
        out = out.rename(columns={"prev_state": "state"})
        out.loc[out["n_win"] < min_trials, "win_stay"] = np.nan
        out.loc[out["n_lose"] < min_trials, "lose_switch"] = np.nan
        return out
    rows = []
    for (a, s), g in x.groupby(["Animal_Name", "prev_state"]):
        w, l = g[g["prev_outcome"] == 1], g[g["prev_outcome"] == 0]
        rows.append({"Animal_Name": a, "state": s,
                     "win_stay": float(1 - w["switch"].mean()) if len(w) >= min_trials else np.nan,
                     "lose_switch": float(l["switch"].mean()) if len(l) >= min_trials else np.nan,
                     "n_win": int(len(w)), "n_lose": int(len(l))})
    return pd.DataFrame(rows)


def switch_by_loss_run(dec, onset_state, max_streak, min_trials):
    """Per animal and k (1..max_streak-1, then >= max_streak): P(switch) after k
    consecutive same-option losses that began from `onset_state`."""
    g = dec[(dec["loss_run"] >= 1) & (dec["onset_state"] == onset_state)].copy()
    g["k"] = g["loss_run"].clip(upper=max_streak)
    rows = []
    for (a, k), gg in g.groupby(["Animal_Name", "k"]):
        rows.append({"Animal_Name": a, "k": int(k), "k_label": f">={k}" if k == max_streak else str(k),
                     "p_switch": float(gg["switch"].mean()) if len(gg) >= min_trials else np.nan,
                     "n_decisions": int(len(gg))})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- statistics
def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def rm_stats(wide, conditions):
    """Repeated-measures statistics across `conditions` (columns of `wide`, one row
    per animal; animals missing any condition are dropped).

    Returns n, the animals used, per-condition mean/SEM, one-way RM ANOVA (F, df,
    p, Greenhouse-Geisser epsilon and corrected p, partial eta squared), Friedman
    (chi2, df, p) and paired t-tests between every pair of conditions with Holm
    correction across the pairs."""
    w = wide[list(conditions)].astype(float).dropna()
    n, k = w.shape
    res = {"n_animals": int(n), "animals": list(w.index),
           "mean": {c: float(w[c].mean()) for c in conditions},
           "sem": {c: float(w[c].std(ddof=1) / np.sqrt(n)) if n > 1 else None for c in conditions}}
    if n < 3:
        res.update({"rm_anova": None, "friedman": None, "posthoc": None})
        return res
    Y = w.to_numpy()
    gm = Y.mean()
    ss_cond = n * ((Y.mean(0) - gm) ** 2).sum()
    ss_subj = k * ((Y.mean(1) - gm) ** 2).sum()
    ss_err = ((Y - gm) ** 2).sum() - ss_cond - ss_subj
    df1, df2 = k - 1, (k - 1) * (n - 1)
    F = (ss_cond / df1) / (ss_err / df2) if ss_err > 0 else np.inf
    p = float(stats.f.sf(F, df1, df2))
    # Greenhouse-Geisser epsilon from the double-centred covariance matrix
    S = np.cov(Y, rowvar=False)
    C = np.eye(k) - 1.0 / k
    Sc = C @ S @ C
    eps = float(np.trace(Sc) ** 2 / ((k - 1) * np.sum(Sc ** 2))) if np.sum(Sc ** 2) > 0 else 1.0
    eps = min(1.0, max(eps, 1.0 / (k - 1)))
    p_gg = float(stats.f.sf(F, df1 * eps, df2 * eps))
    res["rm_anova"] = {"F": float(F), "df_num": int(df1), "df_den": int(df2), "p": p,
                       "gg_epsilon": eps, "df_num_gg": float(df1 * eps), "df_den_gg": float(df2 * eps),
                       "p_gg": p_gg, "partial_eta_sq": float(ss_cond / (ss_cond + ss_err)) if ss_cond + ss_err > 0 else None}
    chi2, pf = stats.friedmanchisquare(*[w[c].to_numpy() for c in conditions])
    res["friedman"] = {"chi2": float(chi2), "df": int(k - 1), "p": float(pf)}
    pairs, raw = [], []
    for i in range(k):
        for j in range(i + 1, k):
            a, b = conditions[i], conditions[j]
            diff = w[b] - w[a]
            t, pt = stats.ttest_rel(w[b], w[a])
            pairs.append({"pair": f"{b} vs {a}", "mean_diff": float(diff.mean()),
                          "sem_diff": float(diff.std(ddof=1) / np.sqrt(n)),
                          "t": float(t), "df": int(n - 1), "p_uncorrected": float(pt),
                          "n_animals_increase": int((diff > 0).sum())})
            raw.append(pt)
    for pr, ph in zip(pairs, holm(raw)):
        pr["p_holm"] = float(ph)
    res["posthoc"] = pairs
    return res


def wide_from_long(long_df, value_col, conditions, animals, filters=None):
    d = long_df
    for k_, v in (filters or {}).items():
        d = d[d[k_] == v]
    w = d.pivot_table(index="Animal_Name", columns="condition", values=value_col, aggfunc="first")
    return w.reindex(index=animals, columns=conditions)


# --------------------------------------------------------------------------- fits
def fit_sticky_by_animal_condition(dfs, animals, conditions, x0, bounds, n_starts=50, seed=42, n_jobs=-1):
    """`q_following_model.fit_sticky_qlearning` (n_starts, seed, reset_per_session=True)
    run separately for every (animal, condition), in parallel. The random starting
    points depend only on `seed`, so each fit is identical to the one a single
    all-animal call would give."""
    from joblib import Parallel, delayed
    from .q_following_model import fit_sticky_qlearning

    def _one(c, a):
        d = dfs[c][dfs[c]["Animal_Name"] == a]
        r = fit_sticky_qlearning(d, x0, bounds, n_starts=n_starts, seed=seed, reset_per_session=True)
        return r.assign(condition=c)

    jobs = [(c, a) for c in conditions for a in animals if (dfs[c]["Animal_Name"] == a).any()]
    res = Parallel(n_jobs=n_jobs)(delayed(_one)(c, a) for c, a in jobs)
    out = pd.concat(res, ignore_index=True).rename(columns={"animal": "Animal_Name"})
    return out[["condition", "Animal_Name", "alpha", "beta", "kappa", "nll", "n_trials", "n_starts", "n_starts_at_best"]]


# --------------------------------------------------------------------------- fixed-policy null
def _rolling_mean_by_session(x, start, window, min_periods=3):
    """Trailing rolling mean within sessions (pandas rolling(window, min_periods))."""
    x = np.asarray(x, float)
    n = len(x)
    idx = np.arange(n)
    s0 = np.maximum.accumulate(np.where(start, idx, 0))
    cs = np.r_[0.0, np.cumsum(x)]
    lo = np.maximum(idx - window + 1, s0)
    cnt = idx - lo + 1
    out = (cs[idx + 1] - cs[lo]) / cnt
    out[cnt < min_periods] = np.nan
    return out


def simulate_sticky_on_schedule(alpha, beta, kappa, hp_is_right, start, p_high, rng):
    """Sticky Q-learning agent (the generative model of `fit_sticky_qlearning`)
    on a real schedule. Q-values (0.5) and the choice kernel are reset at every
    session start, as in the fit (reset_per_session=True). Reward probability is
    p_high for the high-probability side and 1 - p_high otherwise."""
    n = len(hp_is_right)
    u1, u2 = rng.random(n), rng.random(n)
    hp = np.asarray(hp_is_right, bool).tolist()
    st = np.asarray(start, bool).tolist()
    p_low = 1.0 - p_high
    ch = [0] * n
    rw = [0] * n
    q0 = q1 = 0.5
    prev = -1
    import math
    for t in range(n):
        if st[t]:
            q0 = q1 = 0.5
            prev = -1
        z = beta * (q1 - q0)
        if prev >= 0:
            z += kappa if prev == 1 else -kappa
        z = 50.0 if z > 50.0 else (-50.0 if z < -50.0 else z)
        c = 1 if u1[t] < 1.0 / (1.0 + math.exp(-z)) else 0
        r = 1 if u2[t] < (p_high if (c == 1) == hp[t] else p_low) else 0
        ch[t], rw[t] = c, r
        if c == 1:
            q1 += alpha * (r - q1)
        else:
            q0 += alpha * (r - q0)
        prev = c
    return np.array(ch, int), np.array(rw, int)


def features_from_choices(choice, outcome, start, hp_is_right, p_high, window):
    """The four state features of `state_features.build_state_features_df` from a
    choice/outcome sequence (PhysicalSwitch 0 on each session's first trial)."""
    sw = np.zeros(len(choice))
    sw[1:] = (choice[1:] != choice[:-1]).astype(float)
    sw[np.asarray(start, bool)] = 0.0
    racc = _rolling_mean_by_session(outcome, start, window)
    rpr = _rolling_mean_by_session(choice, start, window)
    rsw = _rolling_mean_by_session(sw, start, window)
    exp_pr = np.where(np.asarray(hp_is_right, bool), p_high, 1.0 - p_high)
    signed = rpr - exp_pr
    return pd.DataFrame({"Choice_Deviation": np.abs(signed), "Rolling_Accuracy": racc,
                         "Rolling_Switch_Rate": rsw, "Signed_Deviation": signed})


def _null_one(df_cond_animal, condition, params, model, window, p_high, n_sims, seed, states,
              onset_state, max_streak, agent="sticky"):
    d = df_cond_animal.sort_values(["Session_ID", "Trial"]).reset_index(drop=True)
    sess = d["Session_ID"].to_numpy()
    start = np.r_[True, sess[1:] != sess[:-1]]
    hp = d["High_Prob_Is_Right"].to_numpy(bool)
    post = d["Post_Reversal"].to_numpy(bool)
    animal = d["Animal_Name"].iloc[0]
    rows = []
    for sim in range(n_sims):
        rng = np.random.default_rng([seed, sim])
        if agent == "history":
            ch, rw = history_agent.simulate(params["theta"], hp, start, p_high, rng)
        else:
            ch, rw = simulate_sticky_on_schedule(params["alpha"], params["beta"], params["kappa"], hp, start, p_high, rng)
        f = features_from_choices(ch, rw, start, hp, p_high, window)
        lab = kms.assign_states(f, model)["KMeans_State"].to_numpy(object)
        sim_df = pd.DataFrame({"Animal_Name": animal, "Session_ID": sess, "Trial": d["Trial"].to_numpy(),
                               "Choice_Binary": ch, "Outcome_Binary": rw, "KMeans_State": lab,
                               "Post_Reversal": post})
        ok = pd.notna(lab)
        row = {"Animal_Name": animal, "condition": condition, "sim": sim}
        for excl, tag in ((True, "excl"), (False, "all")):
            m = ok & ~post if excl else ok
            tot = m.sum()
            for s in states:
                row[f"occ_{tag}|{s}"] = float(np.sum(m & (lab == s)) / tot) if tot else np.nan
        dec = decision_table(sim_df)
        sr = dec[(dec["loss_run"] >= 1) & (dec["onset_state"] == onset_state)]
        kk = sr["loss_run"].clip(upper=max_streak)
        for k in range(1, max_streak + 1):
            sel = sr["switch"][kk == k]
            row[f"p_switch_k{k}"] = float(sel.mean()) if len(sel) else np.nan
            row[f"n_k{k}"] = int(len(sel))
        rows.append(row)
    return rows


def simulate_fixed_policy_null(dfs, params_by_animal, model, conditions, p_high_by_condition, window,
                               n_sims, seed, states, onset_state, max_streak, n_jobs=-1, agent="sticky"):
    """For every animal and condition: replay the animal's fixed (80-20) policy on
    that condition's real schedule (block sides, block lengths and session breaks)
    `n_sims` times, label with the fixed K-means model and compute occupancy (with
    and without the post-reversal window) and P(switch) after k losses begun in
    `onset_state`. Seeds are (seed, sim), so the same sim index uses the same
    random stream in every condition. One row per (animal, condition, sim).

    agent: "sticky" (default; params {alpha, beta, kappa}, `simulate_sticky_on_schedule`)
    or "history" (params {"theta": ...} from `fit_history_by_animal`,
    `history_agent.simulate`: 5-lag choice/reward-history logistic regression, history
    reset every session)."""
    from joblib import Parallel, delayed
    jobs = []
    for c in conditions:
        for a, p in params_by_animal.items():
            d = dfs[c][dfs[c]["Animal_Name"] == a]
            if len(d):
                jobs.append((d, c, p))
    res = Parallel(n_jobs=n_jobs)(
        delayed(_null_one)(d, c, p, model, window, p_high_by_condition[c], n_sims, seed, states, onset_state, max_streak,
                           agent)
        for d, c, p in jobs)
    return pd.DataFrame([r for rows in res for r in rows])


def _emp_p_two_sided(null, obs):
    null = np.asarray(null, float)
    null = null[~np.isnan(null)]
    if not len(null) or obs is None or np.isnan(obs):
        return np.nan
    lo = (np.sum(null <= obs) + 1) / (len(null) + 1)
    hi = (np.sum(null >= obs) + 1) / (len(null) + 1)
    return float(min(1.0, 2 * min(lo, hi)))


def compare_to_null(real_wide, null_df, metric_col, conditions, base, animals):
    """Real values (`real_wide`: animals x conditions) against the fixed-policy null.

    For each condition: the absolute value, and for each non-base condition the
    change from `base` (computed within each simulation, so the two conditions of
    one simulation share a random seed). Group level: mean over animals of the real
    value vs the distribution over simulations of the mean over animals. Animal
    level: the animal's real value vs its own simulations. Empirical two-sided p =
    2 * min(P(null <= obs), P(null >= obs)) with the (count + 1) / (n + 1)
    correction (minimum 2 / (n_sims + 1))."""
    piv = null_df.pivot_table(index=["Animal_Name", "sim"], columns="condition", values=metric_col).reset_index()
    out = {}
    targets = [("value", c, None) for c in conditions] + [("change", c, base) for c in conditions if c != base]
    for kind, c, b in targets:
        key = f"{c}" if kind == "value" else f"{c} minus {b}"
        real = real_wide[c] - (real_wide[b] if b else 0)
        real = real.reindex(animals)
        nul = piv.assign(v=piv[c] - (piv[b] if b else 0))
        used = [a for a in animals if pd.notna(real.get(a))]
        grp_null = nul[nul["Animal_Name"].isin(used)].groupby("sim")["v"].mean().to_numpy()
        obs = float(real[used].mean()) if used else np.nan
        per_animal = {}
        for a in used:
            na = nul.loc[nul["Animal_Name"] == a, "v"].to_numpy()
            per_animal[a] = {"real": float(real[a]), "null_mean": float(np.nanmean(na)),
                             "null_ci95": [float(np.nanpercentile(na, 2.5)), float(np.nanpercentile(na, 97.5))],
                             "real_minus_null_mean": float(real[a] - np.nanmean(na)),
                             "p_two_sided": _emp_p_two_sided(na, real[a])}
        out[key] = {"kind": kind, "n_animals": len(used), "n_sims": int(len(grp_null)),
                    "real_group_mean": obs,
                    "real_group_sem": float(real[used].std(ddof=1) / np.sqrt(len(used))) if len(used) > 1 else None,
                    "null_group_mean": float(np.nanmean(grp_null)) if len(grp_null) else None,
                    "null_group_ci95": [float(np.nanpercentile(grp_null, 2.5)), float(np.nanpercentile(grp_null, 97.5))]
                    if len(grp_null) else None,
                    "real_minus_null_group": float(obs - np.nanmean(grp_null)) if len(grp_null) else None,
                    "p_two_sided_group": _emp_p_two_sided(grp_null, obs),
                    "n_animals_outside_own_null_ci95": int(sum(
                        not (v["null_ci95"][0] <= v["real"] <= v["null_ci95"][1]) for v in per_animal.values())),
                    "n_animals_real_above_null_mean": int(sum(v["real_minus_null_mean"] > 0 for v in per_animal.values())),
                    "per_animal": per_animal,
                    "_null_group_distribution": grp_null}
    return out


# --------------------------------------------------------------------------- history-agent null (added 2026-11-04)
def fit_history_checked(df_animal, theta_abs_max=15.0):
    """`history_agent.fit` on one animal's trials (ordered by Session_ID, Trial;
    history reset each session) with a failure check: any exception, a statsmodels
    convergence or perfect-separation warning, a non-finite coefficient, or a
    coefficient larger than `theta_abs_max` in absolute value (quasi-separation)
    marks the fit as failed. Returns (theta or None, status dict)."""
    import warnings
    d = df_animal.sort_values(["Session_ID", "Trial"])
    sess = d["Session_ID"].to_numpy()
    start = np.r_[True, sess[1:] != sess[:-1]]
    ch, rw = d["Choice_Binary"].to_numpy(int), d["Outcome_Binary"].to_numpy(int)
    status = {"n_trials": int(len(d)), "n_sessions": int(len(np.unique(sess)))}
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            theta = history_agent.fit(ch, rw, start)
        except Exception as e:  # noqa: BLE001 -- any failure is a failed fit
            return None, {**status, "ok": False, "reason": f"exception: {type(e).__name__}: {e}"}
    msgs = [f"{type(x.message).__name__}: {x.message}" for x in w
            if "Convergence" in type(x.message).__name__ or "Separation" in type(x.message).__name__]
    status.update({"theta": [float(v) for v in theta], "max_abs_theta": float(np.max(np.abs(theta))), "warnings": msgs})
    if msgs:
        return None, {**status, "ok": False, "reason": "; ".join(msgs)}
    if not np.all(np.isfinite(theta)) or np.max(np.abs(theta)) > theta_abs_max:
        return None, {**status, "ok": False, "reason": f"coefficient magnitude > {theta_abs_max} or non-finite"}
    return theta, {**status, "ok": True, "reason": None}


def fit_history_by_animal(dfs, animals, conditions_most_to_least, n_jobs=-1):
    """For each animal, the history agent fitted at the first schedule in
    `conditions_most_to_least` whose fit succeeds (`fit_history_checked`); earlier
    failures are recorded. Returns ({animal: {"theta": array}}, {animal: {schedule,
    attempts}})."""
    from joblib import Parallel, delayed
    jobs = [(a, c) for a in animals for c in conditions_most_to_least if (dfs[c]["Animal_Name"] == a).any()]
    res = Parallel(n_jobs=n_jobs)(delayed(fit_history_checked)(dfs[c][dfs[c]["Animal_Name"] == a]) for a, c in jobs)
    by = {(a, c): r for (a, c), r in zip(jobs, res)}
    params, source = {}, {}
    for a in animals:
        attempts = []
        for c in conditions_most_to_least:
            if (a, c) not in by:
                continue
            theta, st = by[(a, c)]
            attempts.append({"schedule": c, **st})
            if theta is not None:
                params[a] = {"theta": np.asarray(theta, float)}
                source[a] = {"schedule": c, "attempts": attempts}
                break
        else:
            source[a] = {"schedule": None, "attempts": attempts}
    return params, source


def agent_calibration(df, params_by_animal, model, condition, p_high, window, n_sims, seed, agent="history",
                      states=("Exploitation", "Exploration", "Left Bias", "Right Bias")):
    """Real vs agent occupancy per animal on its own sessions of `condition` (the
    schedule the agent was fitted on), post-reversal window excluded and over all
    trials. Agent value = mean over `n_sims` replays. Bias = Left + Right Bias.
    One row per animal."""
    sims = simulate_fixed_policy_null({condition: df}, params_by_animal, model, [condition], {condition: p_high}, window,
                                      n_sims, seed, list(states), "Exploitation", 4, agent=agent)
    rows = []
    for tag, excl in (("excl", True), ("all", False)):
        real = occupancy_by_animal(df[df["Animal_Name"].isin(params_by_animal)], list(states), excl).pivot(
            index="Animal_Name", columns="state", values="occupancy")
        simm = sims.groupby("Animal_Name")[[f"occ_{tag}|{s}" for s in states]].mean()
        simm.columns = list(states)
        for a in real.index:
            row = {"Animal_Name": a, "schedule": condition, "window": "excluding_post_reversal" if excl else "all_trials"}
            for s in ("Exploitation", "Exploration"):
                row[f"real|{s}"], row[f"agent|{s}"] = float(real.loc[a, s]), float(simm.loc[a, s])
            row["real|Bias"] = float(real.loc[a, "Left Bias"] + real.loc[a, "Right Bias"])
            row["agent|Bias"] = float(simm.loc[a, "Left Bias"] + simm.loc[a, "Right Bias"])
            for s in ("Exploitation", "Exploration", "Bias"):
                row[f"agent_minus_real|{s}"] = row[f"agent|{s}"] - row[f"real|{s}"]
            rows.append(row)
    return pd.DataFrame(rows)


def calibration_summary(cal):
    """Mean and max |agent - real| over animals per state, post-reversal window excluded."""
    c = cal[cal["window"] == "excluding_post_reversal"]
    return {s: {"mean_agent_minus_real": float(c[f"agent_minus_real|{s}"].mean()),
                "max_abs_agent_minus_real": float(c[f"agent_minus_real|{s}"].abs().max()),
                "real_mean": float(c[f"real|{s}"].mean()), "agent_mean": float(c[f"agent|{s}"].mean())}
            for s in ("Exploitation", "Exploration", "Bias")}
