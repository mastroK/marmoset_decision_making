"""Is Random Exploration a behavioural state, or an artefact of labelling? (RA9)

Three tests, each comparing the real data with data from SINGLE-PROCESS
agents -- fitted Q-learning + choice-kernel models with no modes at all --
simulated on each animal's real sessions and labelled by the unchanged
seven-state classifier:

  1. Occupancy and value-dependence. If a mode-free agent is labelled
     Random Exploration as often as the animals, and its "Random" trials show
     the same flat choice-on-dQ slope relative to its "Directed" trials, the
     state and its signature come from the labelling, not the animals.
  2. Prospective labels. Each trial is labelled from the window ending on the
     PREVIOUS trial (its own choice and outcome excluded), so the choice being
     analysed cannot shape its own label.
  3. Clustering. Overlapping windows make labels persist mechanically;
     run lengths and P(Random at t | Random at t-1) are compared with the
     mode-free agents rather than with zero.

Agents: "single" = the fitted choice-kernel model (Fig 4 / Supp Fig 3
parameters); "split" = the same alpha and beta with separate post-win and
post-loss kernel weights (RA8's constrained fit), a single-process agent that
reproduces the animals' stronger lose-switching. Values reset every session.
"""

import functools
import math
import numpy as np
import pandas as pd

from . import kernel_models as km
from . import state_classifier
from . import state_taxonomy_v7 as sx7

RANDOM, DIRECTED = "Random Exploration", "Directed Exploration"


# ---------------------------------------------------------------- simulation
def simulate_feature_df(df_animal, params, model, seed, rolling_window):
    """Replace one animal's choices and outcomes with a simulated agent's
    (same sessions, same trial counts, same block sequence, p = 0.8 / 0.2),
    then recompute every column the classifier reads, exactly as
    state_features.build_state_features_df does."""
    d = df_animal.sort_values(["Session_ID", "Trial"]).reset_index(drop=True).copy()
    sessions = km.sessions_from_df(d, d["Animal_Name"].iloc[0])
    sim = km.simulate(params, sessions, model, np.random.default_rng(seed))
    d["Choice_Binary"] = np.concatenate([np.asarray(c, int) for c, _, _ in sim])
    d["Outcome_Binary"] = np.concatenate([np.asarray(r, int) for _, r, _ in sim])
    d["High_Prob"] = (d["Choice_Binary"] == d["High_Prob_Is_Right"].astype(int)).astype(int)
    d["PhysicalSwitch"] = d.groupby("Session_ID")["Choice_Binary"].diff().fillna(0).abs().astype(int)
    roll = lambda col: d.groupby("Session_ID")[col].transform(
        lambda x: x.rolling(window=rolling_window, min_periods=3).mean())
    d["Rolling_Accuracy"] = roll("Outcome_Binary")
    d["Rolling_Accuracy_High_Prob"] = roll("High_Prob")
    d["Rolling_PRight"] = roll("Choice_Binary")
    d["Rolling_Switch_Rate"] = roll("PhysicalSwitch")
    d["Signed_Deviation"] = d["Rolling_PRight"] - d["Expected_PRight"]
    d["Choice_Deviation"] = d["Signed_Deviation"].abs()
    d["Abs_Deviation"] = d["Choice_Deviation"]
    return d


# ---------------------------------------------------------------- labelling
def label_states(d, st_cfg, rolling_window):
    """Canonical labels (window includes the current trial) and prospective
    labels (window ends on the previous trial), with the same block-level
    adaptation labels for both, as RA1's leakage control does."""
    block_labels = state_classifier.label_block_adaptation_speed(
        d, st_cfg["adaptation_window"], st_cfg["adaptation_fast_accuracy_threshold"])
    adaptation = state_classifier.compute_adaptation_labels(
        d, st_cfg["adaptation_window"], st_cfg["adaptation_fast_accuracy_threshold"], block_labels=block_labels)
    classify = functools.partial(state_classifier.classify_state_v7, adaptation_labels=adaptation,
                                 config=st_cfg["classify_updated"])
    d = d.copy()
    d["State"] = d.apply(classify, axis=1)
    prev = sx7.rebuild_rolling_features_excluding_current_trial(d, rolling_window)
    d["State_prev_window"] = prev.apply(classify, axis=1).values
    return d


def add_qdiff(d, alpha):
    """Q_right - Q_left before each choice; Q reset to 0.5 every session.
    Only alpha matters for the values themselves."""
    out = np.empty(len(d))
    i = 0
    for _, g in d.groupby("Session_ID", sort=False):
        q0 = q1 = 0.5
        for c, r in zip(g["Choice_Binary"].tolist(), g["Outcome_Binary"].tolist()):
            out[i] = q1 - q0; i += 1
            if c == 1:
                q1 += alpha * (r - q1)
            else:
                q0 += alpha * (r - q0)
    d = d.copy(); d["Q_diff"] = out
    return d


# ---------------------------------------------------------------- metrics
def _runs(d, col, state):
    lengths = []
    for _, g in d.groupby("Session_ID", sort=False):
        s = (g[col] == state).to_numpy()
        n = 0
        for v in s:
            if v:
                n += 1
            elif n:
                lengths.append(n); n = 0
        if n:
            lengths.append(n)
    return np.asarray(lengths)


def _persistence(d, col, state):
    """P(state at t | state at t-1) within session, and the base rate."""
    same, prev_n = 0, 0
    for _, g in d.groupby("Session_ID", sort=False):
        s = (g[col] == state).to_numpy()
        prev_n += int(s[:-1].sum()); same += int((s[:-1] & s[1:]).sum())
    base = float((d[col] == state).mean())
    return (same / prev_n if prev_n else float("nan")), base


def _slopes(d, col, min_trials):
    d = d[d["Q_diff"] != 0]  # exact Q ties carry no value information (as in RA1 / add_chose_higher_q)
    animal, _ = sx7.psychometric_slope_by_state(d, [RANDOM, DIRECTED], min_trials=min_trials, state_col=col)
    w = animal.pivot(index="Animal_Name", columns=col, values="slope")
    return w


def metrics(d, min_trials=20):
    """Every statistic the three tests compare, for one labelled data set
    (all animals). Slopes are per animal, summarised as means across animals."""
    out = {}
    for col, tag in [("State", "canonical"), ("State_prev_window", "prev_window")]:
        occ = d.groupby("Animal_Name")[col].apply(lambda s: (s == RANDOM).mean())
        out[f"{tag}_random_occupancy"] = float(occ.mean())
        out[f"{tag}_directed_occupancy"] = float(d.groupby("Animal_Name")[col].apply(lambda s: (s == DIRECTED).mean()).mean())
        w = _slopes(d, col, min_trials)
        if RANDOM in w and DIRECTED in w:
            both = w.dropna(subset=[RANDOM, DIRECTED])
            out[f"{tag}_random_slope"] = float(both[RANDOM].mean())
            out[f"{tag}_directed_slope"] = float(both[DIRECTED].mean())
            out[f"{tag}_slope_gap"] = float((both[DIRECTED] - both[RANDOM]).mean())
            out[f"{tag}_n_animals_slope"] = int(len(both))
        runs = _runs(d, col, RANDOM)
        out[f"{tag}_random_n_episodes"] = int(len(runs))
        out[f"{tag}_random_median_run"] = float(np.median(runs)) if len(runs) else float("nan")
        out[f"{tag}_random_mean_run"] = float(runs.mean()) if len(runs) else float("nan")
        out[f"{tag}_random_frac_single"] = float((runs == 1).mean()) if len(runs) else float("nan")
        p_stay, base = _persistence(d, col, RANDOM)
        out[f"{tag}_random_p_stay"] = p_stay
        out[f"{tag}_random_base_rate"] = base
        druns = _runs(d, col, DIRECTED)
        out[f"{tag}_directed_mean_run"] = float(druns.mean()) if len(druns) else float("nan")
    return out


# ---------------------------------------------------------------- one simulated data set
def one_null(args):
    """(sim index, model, df, params_by_animal, st_cfg, rolling_window, seed, min_trials)
    -> metrics dict for one simulated data set covering all animals."""
    i, model, df, params_by_animal, st_cfg, rolling_window, seed, min_trials = args
    parts = []
    for k, (animal, g) in enumerate(df.groupby("Animal_Name", sort=True)):
        p = params_by_animal[animal]
        sim = simulate_feature_df(g, p, model, seed + 1000 * k + i, rolling_window)
        sim = label_states(sim, st_cfg, rolling_window)
        parts.append(add_qdiff(sim, p[0]))
    m = metrics(pd.concat(parts, ignore_index=True), min_trials)
    m.update({"sim": i, "model": model})
    return m


def compare(real, null_df, keys):
    """Observed value, null mean, null 2.5/97.5 percentiles and the two-sided
    empirical p value for each key."""
    rows = []
    for k in keys:
        v = null_df[k].dropna()
        if not len(v):
            continue
        obs = real[k]
        lo, hi = np.percentile(v, [2.5, 97.5])
        p = 2 * min((v >= obs).mean(), (v <= obs).mean())
        rows.append({"metric": k, "observed": obs, "null_mean": float(v.mean()), "null_lo95": float(lo),
                     "null_hi95": float(hi), "p_two_sided": float(min(1.0, p)), "n_sims": int(len(v)),
                     "observed_inside_null_95": bool(lo <= obs <= hi)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- agents with value-blind trials
def simulate_blind(params, sessions, blind, rng, p_high=0.8):
    """Choice-kernel agent (alpha, beta, kappa; values reset per session) in
    which some trials are value-blind 50/50 choices. Q-values still update.

    blind = {"type": "iid", "rate": r}: each trial is blind independently
            with probability r (scattered single-trial events).
    blind = {"type": "markov", "rate": r, "stay": s}: a two-state mode;
            once blind, the agent stays blind with probability s (mean run
            1 / (1 - s)); the entry probability is set so that a fraction r
            of trials is blind at stationarity.
    """
    alpha, beta, kappa = params
    if blind["type"] == "markov":
        s = blind["stay"]; entry = blind["rate"] * (1 - s) / (1 - blind["rate"])
    out = []
    for _, _, hir in sessions:
        q0 = q1 = 0.5; prev = -1; in_mode = False
        sc, sr = [], []
        for h in hir:
            if blind["type"] == "iid":
                is_blind = rng.random() < blind["rate"]
            else:
                in_mode = (rng.random() < s) if in_mode else (rng.random() < entry)
                is_blind = in_mode
            if is_blind:
                p1 = 0.5
            else:
                z = beta * (q1 - q0)
                if prev >= 0:
                    z += kappa if prev == 1 else -kappa
                p1 = 1.0 / (1.0 + math.exp(-max(min(z, 50.0), -50.0)))
            c = 1 if rng.random() < p1 else 0
            r = 1 if rng.random() < (p_high if (c == 1) == (h == 1) else 1.0 - p_high) else 0
            if c == 1:
                q1 += alpha * (r - q1)
            else:
                q0 += alpha * (r - q0)
            sc.append(c); sr.append(r); prev = c
        out.append((sc, sr, hir))
    return out


def one_null_blind(args):
    """Same as one_null, for the value-blind agents. model is a label;
    blind the spec passed to simulate_blind."""
    i, model, blind, df, params_by_animal, st_cfg, rolling_window, seed, min_trials = args
    parts = []
    for k, (animal, g) in enumerate(df.groupby("Animal_Name", sort=True)):
        p = params_by_animal[animal]
        d = g.sort_values(["Session_ID", "Trial"]).reset_index(drop=True).copy()
        sessions = km.sessions_from_df(d, animal)
        sim = simulate_blind(p, sessions, blind, np.random.default_rng(seed + 1000 * k + i))
        # reuse the feature recomputation by passing the simulated arrays through simulate_feature_df's tail
        d["Choice_Binary"] = np.concatenate([np.asarray(c, int) for c, _, _ in sim])
        d["Outcome_Binary"] = np.concatenate([np.asarray(r, int) for _, r, _ in sim])
        d = _recompute_features(d, rolling_window)
        d = label_states(d, st_cfg, rolling_window)
        parts.append(add_qdiff(d, p[0]))
    m = metrics(pd.concat(parts, ignore_index=True), min_trials)
    m.update({"sim": i, "model": model})
    return m


def _recompute_features(d, rolling_window):
    d["High_Prob"] = (d["Choice_Binary"] == d["High_Prob_Is_Right"].astype(int)).astype(int)
    d["PhysicalSwitch"] = d.groupby("Session_ID")["Choice_Binary"].diff().fillna(0).abs().astype(int)
    roll = lambda col: d.groupby("Session_ID")[col].transform(
        lambda x: x.rolling(window=rolling_window, min_periods=3).mean())
    d["Rolling_Accuracy"] = roll("Outcome_Binary")
    d["Rolling_Accuracy_High_Prob"] = roll("High_Prob")
    d["Rolling_PRight"] = roll("Choice_Binary")
    d["Rolling_Switch_Rate"] = roll("PhysicalSwitch")
    d["Signed_Deviation"] = d["Rolling_PRight"] - d["Expected_PRight"]
    d["Choice_Deviation"] = d["Signed_Deviation"].abs()
    d["Abs_Deviation"] = d["Choice_Deviation"]
    return d
