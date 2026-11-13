"""RA10 (added 2026-11-12): circularity controls for the K-means / HMM states.

Two concerns, both raised against the state framework (Fig 6):

1. Persistence. The states are clustered from 5-trial rolling features, so a
   label sequence is autocorrelated even when the behaviour that produced it
   has no persistent modes. Dwell times are therefore compared with the same
   pipeline applied to
     - "shuffle": each session's trials (choice, outcome, block side) permuted
       within the session -- no sequential structure at all; any persistence
       left is what the rolling window alone produces;
     - "history": the frozen choice-history agent (history_agent.py, fitted on
       each animal's own 80-20 trials; the null of Figs 7-9);
     - "sticky": the Q-learning + choice-kernel agent with fixed parameters
       (each animal's 50-start fit).
   Agents are run on each animal's real sessions and block sequence; features
   are recomputed and labelled with the SAME K-means model, and the HMM is
   either the real fit (decode) or refitted on the simulated data (refit).
   Two persistence measures:
     - dwell = 1 / (1 - P(same state on t+1 | state on t)) (the Fig 6e formula);
     - lag-W return = P(state s on t+W | s on t) - occupancy(s), W = the rolling
       window, so the two windows share no trial: persistence that the window
       overlap cannot produce.

2. Validation. Win-stay / lose-switch partly re-measure the clustering inputs.
   The model-derived check is the psychometric slope of choice on Q_right -
   Q_left (each animal's fitted choice-kernel Q-learning model) within each
   state, using the previous-window label (window ends on t-1, so the choice
   on t cannot shape its own label). The same slopes are computed on agent
   data, with Q-values from the animal's own model run over the simulated
   choices (as in Fig 7).
"""
import numpy as np
import pandas as pd

from . import fig6_kmeans as f6
from . import fig7_adaptation as f7
from . import random_exploration_null as ren

STATES_3 = ["Exploitation", "Exploration", "Bias"]
STATES_4 = ["Exploitation", "Exploration", "Left Bias", "Right Bias"]


# ---------------------------------------------------------------- null data sets
def shuffle_and_label(df, params_by_animal, model, rolling_window, adaptation_window, fast_threshold, seed, sim_i):
    """Within-session shuffle: permute each session's trials (choice, outcome,
    high-probability side and its expected P(right) move together), recompute
    every feature, add Q_diff from the animal's own alpha and label."""
    rng = np.random.default_rng([seed, sim_i])
    parts = []
    cols = ["Choice_Binary", "Outcome_Binary", "High_Prob_Is_Right", "Expected_PRight"]
    for animal, g in df.groupby("Animal_Name", sort=True):
        g = g.sort_values(["Session_ID", "Trial"]).reset_index(drop=True).copy()
        vals = g[cols].to_numpy(object)
        for _, idx in g.groupby("Session_ID", sort=False).indices.items():
            vals[idx] = vals[rng.permutation(idx)]
        g[cols] = vals
        g["Choice_Binary"] = g["Choice_Binary"].astype(int); g["Outcome_Binary"] = g["Outcome_Binary"].astype(int)
        g["High_Prob_Is_Right"] = g["High_Prob_Is_Right"].astype(bool); g["Expected_PRight"] = g["Expected_PRight"].astype(float)
        g = ren._recompute_features(g, rolling_window)
        parts.append(ren.add_qdiff(g, params_by_animal[animal][0]))
    d = pd.concat(parts, ignore_index=True)
    d, _ = f7.label_trials(d, model, rolling_window, adaptation_window, fast_threshold)
    return d


def null_dataset(kind, df, params, theta, model, rolling_window, adaptation_window, fast_threshold, seed, sim_i):
    if kind == "shuffle":
        return shuffle_and_label(df, params, model, rolling_window, adaptation_window, fast_threshold, seed, sim_i)
    return f7.simulate_and_label(df, params, model, rolling_window, adaptation_window, fast_threshold, seed, sim_i,
                                 agent=kind, theta_by_animal=theta)


# ---------------------------------------------------------------- metrics on one labelled data set
def occupancy_with_successor(d, state_col, states, animal_col="Animal_Name", session_col="Session_ID"):
    """Per animal: occupancy of each state over the trials that enter the
    self-transition count (labelled, with a labelled successor in the session)."""
    d = d.sort_values([session_col, "Trial"])
    nxt = d.groupby(session_col)[state_col].shift(-1)
    x = d.assign(_n=nxt).dropna(subset=[state_col, "_n"])
    occ = x.groupby(animal_col)[state_col].value_counts(normalize=True).rename("occupancy").reset_index()
    occ = occ.rename(columns={state_col: "state"})
    full = pd.MultiIndex.from_product([sorted(x[animal_col].unique()), states], names=[animal_col, "state"])
    return occ.set_index([animal_col, "state"]).reindex(full, fill_value=0.0).reset_index()


def lag_return(d, state_col, lag, states, animal_col="Animal_Name", session_col="Session_ID"):
    """Per animal and state: P(state s on t+lag | s on t) (both trials in the
    same session and labelled), the animal's occupancy of s over the same
    trials, and their difference (excess return)."""
    d = d.sort_values([session_col, "Trial"])
    fut = d.groupby(session_col)[state_col].shift(-lag)
    x = d.assign(_fut=fut).dropna(subset=[state_col, "_fut"])
    rows = []
    for a, g in x.groupby(animal_col):
        for s in states:
            occ = float((g["_fut"] == s).mean())
            gs = g[g[state_col] == s]
            p = float((gs["_fut"] == s).mean()) if len(gs) else np.nan
            rows.append({"Animal_Name": a, "state": s, "p_return": p, "occupancy": occ, "excess_return": p - occ,
                         "n": int(len(gs))})
    return pd.DataFrame(rows)


def psychometric_by_state(d, state_col, states, min_trials, animal_col="Animal_Name"):
    """Per animal and state (exact Q ties excluded): logistic slope of choosing
    right on Q_diff, with an intercept (`fig7_adaptation._logit_slope`). Cells
    with < min_trials trials or one choice only get NaN."""
    x = d[(d["Q_diff"] != 0) & d[state_col].isin(states)]
    rows = []
    for (a, s), g in x.groupby([animal_col, state_col]):
        y, q = g["Choice_Binary"].to_numpy(float), g["Q_diff"].to_numpy(float)
        n = len(g); slope = se = np.nan
        if n >= min_trials and 0 < y.sum() < n:
            slope, se = f7._logit_slope(q, y)
        rows.append({"Animal_Name": a, "state": s, "slope": slope, "se": se, "n_trials": int(n),
                     "mean_abs_qdiff": float(np.abs(q).mean())})
    return pd.DataFrame(rows)


def psychometric_curve(d, state_col, states, edges, animal_col="Animal_Name"):
    """Per animal, state and Q_diff bin: P(right) (for drawing)."""
    x = d[(d["Q_diff"] != 0) & d[state_col].isin(states)].copy()
    x["qbin"] = pd.cut(x["Q_diff"], edges, include_lowest=True, labels=False)
    g = x.groupby([animal_col, state_col, "qbin"]).agg(p_right=("Choice_Binary", "mean"), n=("Choice_Binary", "size"),
                                                       q_mean=("Q_diff", "mean")).reset_index()
    return g.rename(columns={state_col: "state"})


def dataset_metrics(d, rolling_window, min_trials, hmm_fit=None):
    """Everything RA10 compares, for one labelled data set (real or null).
    Long frames with columns Animal_Name, state, value columns."""
    dw = f6.empirical_dwell_by_animal(d, "KMeans_State3", STATES_3).rename(columns={"animal": "Animal_Name"})
    dw = dw.merge(occupancy_with_successor(d, "KMeans_State3", STATES_3), on=["Animal_Name", "state"])
    # dwell relative to independent labels at the same occupancy: (1 - occ) / (1 - p_self); 1 = no persistence
    dw["dwell_vs_independent"] = (1 - dw["occupancy"]) / np.maximum(1 - dw["p_self"], 1e-9)
    out = {"dwell_kmeans": dw[["Animal_Name", "state", "p_self", "dwell_trials", "occupancy", "dwell_vs_independent"]],
           "lag_kmeans": lag_return(d, "KMeans_State3", rolling_window, STATES_3),
           "slopes": psychometric_by_state(d, "KMeans_State_prev", STATES_4, min_trials),
           "slopes_canonical": psychometric_by_state(d, "KMeans_State", STATES_4, min_trials),
           # reference: the same slope over all trials, no state split (the frozen agent is fitted to match this)
           "slopes_all": psychometric_by_state(d.assign(_all="all trials"), "_all", ["all trials"], min_trials),
           "wsls_prev": f6.wsls_by_state_animal(d, "KMeans_State_prev", STATES_4).rename(columns={"animal": "Animal_Name"})}
    s = out["slopes"].pivot(index="Animal_Name", columns="state", values="slope")
    out["slope_gap"] = pd.DataFrame({"Animal_Name": s.index,
                                     "gap": (s["Exploitation"] - s["Exploration"]).to_numpy()})
    if hmm_fit is not None:
        dec = f6.decode_hmm(hmm_fit, d)
        dh = f6.empirical_dwell_by_animal(dec, "HMM_State3", STATES_3).rename(columns={"animal": "Animal_Name"})
        out["dwell_hmm_decode"] = dh[["Animal_Name", "state", "p_self", "dwell_trials"]]
        out["lag_hmm_decode"] = lag_return(dec, "HMM_State3", rolling_window, STATES_3)
    return out


def null_job(args):
    """(kind, sim, df, params, theta, model, W, AW, thr, seed, min_trials, hmm_fit) -> metrics, tagged with sim."""
    kind, i, df, params, theta, model, W, AW, thr, seed, min_trials, hmm_fit = args
    d = null_dataset(kind, df, params, theta, model, W, AW, thr, seed, i)
    out = dataset_metrics(d, W, min_trials, hmm_fit)
    for v in out.values():
        v.insert(0, "sim", i)
    return out


def hmm_refit_job(args):
    """(kind, sim, df, params, theta, model, W, AW, thr, seed, hmm_cfg, levels) -> fitted
    self-transition probabilities and expected dwell of an HMM refitted on one
    null data set (same features, lattice, warm-up drop, prior and K-means
    initialisation as the real fit)."""
    kind, i, df, params, theta, model, W, AW, thr, seed, hc, levels = args
    d = null_dataset(kind, df, params, theta, model, W, AW, thr, seed, i)
    fit = f6.fit_categorical_hmm(d, model["features"], hc["n_states"], hc["n_trials_drop"], hc["n_restarts"], seed + i,
                                 hc["emission_prior"], init_label_col="KMeans_State3", levels=levels)
    return [{"sim": i, "state": s, "p_self": fit["transition_matrix"][s][s], "dwell_trials": fit["expected_dwell_trials"][s],
             "train_loglik": fit["train_loglik"]} for s in STATES_3]


def stack(results):
    return {k: pd.concat([r[k] for r in results], ignore_index=True) for k in results[0]}


# ---------------------------------------------------------------- comparisons
def compare_state_metric(real_long, null_long, value_col, states, one_sided="two"):
    """For each state: per-animal real vs null distribution and the across-animal
    mean vs the distribution of the null's across-animal mean (fig7_adaptation.
    compare_to_agent). Returns {state: {per_animal, mean_across_animals, paired_t}}
    and a summary frame (state, real, null mean, 95% range, p, n animals outside)."""
    out, rows = {}, []
    for s in states:
        r = real_long[real_long["state"] == s].set_index("Animal_Name")[value_col].dropna().to_dict()
        n = null_long[null_long["state"] == s]
        if not r or n[value_col].notna().sum() == 0:
            continue
        per, grp, tt = f7.compare_to_agent(r, n, value_col, one_sided=one_sided)
        outside = int(sum(not (row.agent_lo95 <= row.real <= row.agent_hi95) for row in per.itertuples()))
        out[s] = {"per_animal": per.to_dict("records"), "mean_across_animals": grp, "paired_t_real_vs_null_mean": tt,
                  "n_animals_outside_null_95": outside, "n_animals_real_above_null_mean": int((per["real"] > per["agent_mean"]).sum())}
        rows.append({"state": s, "real": grp["real"], "null_mean": grp["agent_mean"], "null_lo95": grp["agent_lo95"],
                     "null_hi95": grp["agent_hi95"], "p": grp["p_empirical"], "n_outside": outside})
    return out, pd.DataFrame(rows)
