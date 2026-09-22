"""H1 vs H2 cross-species comparison (marmoset vs. Celia Beron mouse data),
90-10 -> 80-20 step. Self-contained: imports the classifier/model
FUNCTIONS from cross_species_comparison/run_pipeline.py and
run_pipeline_marmoset.py (both already validated for exactly this
cross-species comparison) but reads/writes nothing there -- every output
of this analysis lives under analyses/RA6_9010_vs_8020/.

WHY THIS classifier/model, not Final_Paper_Pipeline's v7 taxonomy:
`cross_species_comparison/run_pipeline.py` + `run_pipeline_marmoset.py`
are the only classifier+sticky-Q-learning code in this repo already
applied to BOTH species through the literal same functions (not
independently reimplemented equivalents) -- run_pipeline_marmoset.py
imports classify_state_updated_noAdapting/fit_sticky_model/
compute_win_stay_lose_switch directly from run_pipeline.py. That
classifier variant has 5 states (Exploitation, Directed Exploration,
Random Exploration, Left Bias, Right Bias) and NO Adapting fast/slow --
its own docstring says Adapting was dropped from the classifier "per
direction from the author." Final_Paper_Pipeline's Fig 7 still shows a
7-state taxonomy WITH Adapting fast/slow; that discrepancy is disclosed
in the manifest rather than silently resolved either way, but for this
analysis specifically, the noAdapting classifier is the only one ever
validated on mouse data, so there is no "Adapting fast/slow window"
handling question here -- there are no such trials in this classifier's
output at all.

THRESHOLD SET: "marmoset" (verbatim marmoset-derived cutoffs, applied
UNCHANGED to mouse data) is used as the primary/headline comparison --
this is the literal "identical classifier" reading of the user's own
framing, and is exactly what run_pipeline.py's own docstring calls "the
'replicate current form exactly' pass." mouse_calibrated /
mouse_calibrated_gmm (mouse-specific cutoffs, same classifier logic) are
also run as a disclosed sensitivity check, since the sticky-model fit
does not depend on the threshold set at all (it fits on raw
Choice_Binary/Outcome_Binary sequences), only occupancy does.

MARMOSET DATA: run_pipeline_marmoset.py's own load_and_prepare() is used
(NOT any Final_Paper_Pipeline/RA6 snapshot) because it has a critical fix
RA6's snapshot lacks: cued-transition sessions (44% of Reversal sessions
in the raw merge) are dropped entirely, matching every other snapshot
this project's own figures use. Restricted to the 5-animal cohort this
analysis is about (Fiona, Zazu, Sunflower, Sonic, Knuckles) -- the raw
merge also contains Raven/Tuna, older/sparse animals outside this cohort
(Raven: 1-2k trials in 100-0/90-10 only, no 80-20; Tuna: 332 trials,
100-0 only) -- excluded explicitly, not silently.
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = "/Users/kevinmastro/Documents/Github/marmoset_decision_making"
CROSS_SPECIES_DIR = os.path.join(REPO_ROOT, "cross_species_comparison")
FINAL_PIPELINE_DIR = os.path.join(REPO_ROOT, "Final_Paper_Pipeline")

for p in (CROSS_SPECIES_DIR, FINAL_PIPELINE_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import run_pipeline as rp  # noqa: E402
import run_pipeline_marmoset as rpm  # noqa: E402
from src.behavior_metrics import state_taxonomy_v7 as sx7  # noqa: E402

MARMOSET_ANIMALS = ["Fiona", "Zazu", "Sunflower", "Sonic", "Knuckles"]
MOUSE_IDS = ["m1", "m2", "m3", "m4", "m5", "m6"]

MIN_SESSIONS_STABLE = 5  # below this, per-animal/per-mouse occupancy or RL estimates are flagged unstable
BOOTSTRAP_N = 2000
SEED = 42

STATES_5 = ["Exploitation", "Directed Exploration", "Random Exploration", "Left Bias", "Right Bias"]
BIAS_STATES = ["Left Bias", "Right Bias"]

QLEARN_BOUNDS = dict(alpha=(1e-4, 1 - 1e-4), beta=(1e-3, 50.0), kappa=(-10.0, 10.0))
BOUND_TOL = 1e-3  # a fitted param within this of its bound edge is flagged


# ---------------------------------------------------------------------------
# Data loading (marmoset + mouse), classified with a given threshold set
# ---------------------------------------------------------------------------

def load_marmoset_classified(threshold_set="marmoset"):
    thresholds = rp.THRESHOLD_SETS[threshold_set]
    classify_fn = rp.make_classify_state_updated_noAdapting(thresholds)
    df = rpm.load_and_prepare()
    df = rpm.add_rolling_features(df)
    df["Behavioral_State"] = df.apply(classify_fn, axis=1)
    out_of_cohort = sorted(set(df["Animal_Name"].unique()) - set(MARMOSET_ANIMALS))
    df = df[df["Animal_Name"].isin(MARMOSET_ANIMALS)].copy()
    df["Behavioral_State"] = df["Behavioral_State"].replace({"Exploit": "Exploitation"})
    return df, out_of_cohort


def load_mouse_classified(threshold_set="marmoset"):
    thresholds = rp.THRESHOLD_SETS[threshold_set]
    classify_fn = rp.make_classify_state_updated_noAdapting(thresholds)
    df = rp.load_and_prepare()
    df = rp.add_rolling_features(df)
    df["Behavioral_State"] = df.apply(classify_fn, axis=1)
    missing = sorted(set(MOUSE_IDS) - set(df["Mouse"].unique()))
    return df, missing


# ---------------------------------------------------------------------------
# Block length: one row per ACTUAL block (not per trial -- a naive
# per-trial mean of the native length column over-weights long blocks,
# since they contribute more trial-rows; a block that lasted 400 trials
# would count 400x more than a 5-trial block). Uses each species' own
# native block-length column (BlockLength for marmoset, blockLength for
# mouse), not a re-derived measure -- both are official fields already
# present in their respective raw datasets.
# ---------------------------------------------------------------------------

def marmoset_block_lengths(df, session_col="Session_ID", block_col="BlockCount", length_col="BlockLength",
                           animal_col="Animal_Name", cond_col="prob_Condition"):
    return df.groupby([session_col, block_col], observed=True).agg(
        block_length=(length_col, "first"), **{animal_col: (animal_col, "first"), cond_col: (cond_col, "first")}
    ).reset_index()


def mouse_block_lengths(df, id_col="Mouse", session_col="Session", block_col="block_id", length_col="blockLength",
                        cond_col="Condition"):
    return df.groupby([id_col, session_col, block_col], observed=True).agg(
        block_length=(length_col, "first"), **{cond_col: (cond_col, "first")}
    ).reset_index()


# ---------------------------------------------------------------------------
# Accuracy as a function of trial position within the block: tests
# whether mice's higher raw accuracy is explained by longer blocks (more
# time to settle into exploiting the better option) or holds regardless
# of block length.
# ---------------------------------------------------------------------------

MARMOSET_BLOCKCOUNT_GLITCH_MAX_SIZE = 50  # one session's BlockCount field gets stuck (see docstring below)


def marmoset_position_in_block(df, session_col="Session_ID", block_col="BlockCount"):
    """0-indexed trial position within block. NOT `Trials_Since_Transition`
    (pre-existing column) -- that is derived from the same `BlockCount`
    field this uses, and both inherit a real data bug: BlockCount gets
    stuck at a single value for 352 consecutive trials in exactly one
    session (`2022-03-28_20220328_Fiona_Reversal1.1`, BlockCount=2),
    while `ProbReward` shows the contingency actually kept reversing
    every ~20 trials as normal throughout (confirmed by inspection) --
    i.e. BlockCount silently stopped incrementing there, it is not a
    genuine 352-trial block. Native `BlockLength` stays correctly labeled
    20 for every trial in that stretch, so groups implausibly larger than
    any real block (`BlockLength` maxes out at 35) are dropped and
    reported, not silently kept.
    """
    d = df.copy()
    d["_group_size"] = d.groupby([session_col, block_col], observed=True)[block_col].transform("size")
    n_dropped = int((d["_group_size"] > MARMOSET_BLOCKCOUNT_GLITCH_MAX_SIZE).sum())
    d = d[d["_group_size"] <= MARMOSET_BLOCKCOUNT_GLITCH_MAX_SIZE].copy()
    d["Position_In_Block"] = d.groupby([session_col, block_col], observed=True).cumcount()
    return d.drop(columns=["_group_size"]), n_dropped


def accuracy_by_block_position(df, position_col, block_id_cols, bin_width=5, max_position=200, min_blocks=20,
                               accuracy_col="High_Prob"):
    """Mean accuracy per equal-width bin of trial-position-within-block,
    plus the number of DISTINCT blocks contributing to each bin (not
    trials -- a bin near the end of the range is only reached by long
    blocks, so its trial count can look large while very few blocks
    actually inform it). Bins with fewer than `min_blocks` contributing
    blocks are dropped (reported via the returned n_blocks column, not
    silently smoothed over)."""
    d = df[df[position_col] <= max_position].copy()
    d["_bin"] = (d[position_col] // bin_width) * bin_width
    block_key = d[block_id_cols].astype(str).agg("_".join, axis=1)
    d["_block_key"] = block_key
    g = d.groupby("_bin")
    out = g.agg(
        accuracy=(accuracy_col, "mean"), sem=(accuracy_col, lambda x: x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan),
        n_trials=(accuracy_col, "size"),
    ).reset_index().rename(columns={"_bin": "position"})
    n_blocks = d.groupby("_bin")["_block_key"].nunique().reset_index().rename(columns={"_bin": "position", "_block_key": "n_blocks"})
    out = out.merge(n_blocks, on="position")
    return out[out["n_blocks"] >= min_blocks].sort_values("position").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Item 1: session/trial counts per animal x condition
# ---------------------------------------------------------------------------

def session_trial_counts(df, id_col, cond_col, session_col):
    counts = df.groupby([id_col, cond_col], observed=True).agg(
        n_sessions=(session_col, "nunique"), n_trials=(session_col, "size"),
    ).reset_index()
    counts["unstable"] = counts["n_sessions"] < MIN_SESSIONS_STABLE
    return counts


# ---------------------------------------------------------------------------
# Raw task performance (not occupancy): trial-level accuracy and reward
# rate, per id x condition -- the same denominator convention as
# occupancy (all trials, not restricted to any Behavioral_State subset).
# ---------------------------------------------------------------------------

def performance_by_id_condition(df, id_col, cond_col):
    perf = df.groupby([id_col, cond_col], observed=True).agg(
        Accuracy=("High_Prob", "mean"), Reward_Rate=("Outcome_Binary", "mean"),
    ).reset_index()
    return perf


# ---------------------------------------------------------------------------
# Item 2/3: state occupancy per id x condition (+ pooled Bias)
# ---------------------------------------------------------------------------

def occupancy_by_id_condition(df, id_col, cond_col):
    d = df[df["Behavioral_State"].isin(STATES_5)]
    counts = d.groupby([id_col, cond_col, "Behavioral_State"], observed=True).size().unstack(
        "Behavioral_State", fill_value=0
    ).reindex(columns=STATES_5, fill_value=0)
    prop = counts.div(counts.sum(axis=1), axis=0)
    prop["Bias_Total"] = prop[BIAS_STATES].sum(axis=1)
    return prop.reset_index()


def paired_step(occ_df, id_col, cond_col, from_cond, to_cond, state_cols):
    """Per-id delta (to - from) for each state, plus paired t-test and
    Wilcoxon signed-rank across ids (n = number of ids with BOTH
    conditions present). Raw per-id differences are the primary output --
    at n=5 (marmoset) or n=6 (mouse), sign consistency matters more than
    the p-value."""
    piv = occ_df.set_index([id_col, cond_col])
    ids_from = set(occ_df.loc[occ_df[cond_col] == from_cond, id_col])
    ids_to = set(occ_df.loc[occ_df[cond_col] == to_cond, id_col])
    ids = sorted(ids_from & ids_to)
    delta_rows = []
    for i in ids:
        row = {id_col: i}
        for s in state_cols:
            row[s] = piv.loc[(i, to_cond), s] - piv.loc[(i, from_cond), s]
        delta_rows.append(row)
    delta_df = pd.DataFrame(delta_rows)

    test_rows = []
    for s in state_cols:
        vals = delta_df[s].to_numpy()
        t, p_t = stats.ttest_1samp(vals, 0.0) if len(vals) > 1 else (np.nan, np.nan)
        try:
            w, p_w = stats.wilcoxon(vals) if len(vals) > 1 and np.any(vals != 0) else (np.nan, np.nan)
        except ValueError:
            w, p_w = np.nan, np.nan
        test_rows.append(dict(
            state=s, n=len(vals), n_pos=int((vals > 0).sum()), n_neg=int((vals < 0).sum()),
            n_zero=int((vals == 0).sum()), mean_delta=float(np.mean(vals)) if len(vals) else np.nan,
            t=float(t), p_ttest=float(p_t), p_wilcoxon=float(p_w) if p_w == p_w else np.nan,
        ))
    return delta_df, pd.DataFrame(test_rows), ids


def bootstrap_occupancy_delta(df, id_col, session_col, cond_col, from_cond, to_cond, state_cols,
                              n_boot=BOOTSTRAP_N, seed=SEED):
    """Session-level bootstrap (resample sessions WITH replacement, within
    id x condition) of the per-id occupancy delta, and of the group mean
    delta across ids. Returns (per_id_ci_df, group_ci_df, boot_group_means)
    -- boot_group_means lets a caller check whether one id dominates by
    comparing the full-cohort bootstrap to a leave-one-out version."""
    rng = np.random.default_rng(seed)
    sessions_by = {}
    for (i, c), g in df[df[cond_col].isin([from_cond, to_cond])].groupby([id_col, cond_col], observed=True):
        sessions_by[(i, c)] = g[session_col].unique()

    ids = sorted({i for (i, c) in sessions_by if (i, from_cond) in sessions_by and (i, to_cond) in sessions_by})
    d_states = df[df["Behavioral_State"].isin(STATES_5)]

    def _occ_for_sessions(sub):
        counts = sub["Behavioral_State"].value_counts()
        counts = counts.reindex(STATES_5, fill_value=0)
        prop = counts / counts.sum() if counts.sum() else counts.astype(float)
        out = dict(prop)
        out["Bias_Total"] = prop[BIAS_STATES].sum()
        return out

    per_id_boot = {i: {s: [] for s in state_cols} for i in ids}
    group_boot = {s: [] for s in state_cols}
    for b in range(n_boot):
        deltas_this_draw = {s: [] for s in state_cols}
        for i in ids:
            sess_from = sessions_by[(i, from_cond)]
            sess_to = sessions_by[(i, to_cond)]
            draw_from = rng.choice(sess_from, size=len(sess_from), replace=True)
            draw_to = rng.choice(sess_to, size=len(sess_to), replace=True)
            sub_from = d_states[(d_states[id_col] == i) & (d_states[cond_col] == from_cond)
                                & d_states[session_col].isin(draw_from)]
            sub_to = d_states[(d_states[id_col] == i) & (d_states[cond_col] == to_cond)
                              & d_states[session_col].isin(draw_to)]
            occ_from, occ_to = _occ_for_sessions(sub_from), _occ_for_sessions(sub_to)
            for s in state_cols:
                delta = occ_to[s] - occ_from[s]
                per_id_boot[i][s].append(delta)
                deltas_this_draw[s].append(delta)
        for s in state_cols:
            group_boot[s].append(np.mean(deltas_this_draw[s]))

    per_id_rows = []
    for i in ids:
        for s in state_cols:
            arr = np.array(per_id_boot[i][s])
            lo, hi = np.percentile(arr, [2.5, 97.5])
            per_id_rows.append(dict(**{id_col: i}, state=s, boot_mean=float(arr.mean()),
                                    ci_lo=float(lo), ci_hi=float(hi)))
    group_rows = []
    for s in state_cols:
        arr = np.array(group_boot[s])
        lo, hi = np.percentile(arr, [2.5, 97.5])
        group_rows.append(dict(state=s, boot_mean=float(arr.mean()), ci_lo=float(lo), ci_hi=float(hi),
                               ci_excludes_zero=bool(lo > 0 or hi < 0)))
    return pd.DataFrame(per_id_rows), pd.DataFrame(group_rows), ids


def leave_one_out_group_delta(delta_df, id_col, state_cols):
    """For each state, the group mean delta with each id held out in turn
    -- flags a single id driving the group effect (mean sign flips, or
    magnitude collapses, when that id is removed)."""
    rows = []
    ids = delta_df[id_col].tolist()
    for s in state_cols:
        full_mean = delta_df[s].mean()
        for held_out in ids:
            loo_mean = delta_df.loc[delta_df[id_col] != held_out, s].mean()
            rows.append(dict(state=s, held_out=held_out, full_mean=float(full_mean),
                             loo_mean=float(loo_mean), sign_flip=bool(np.sign(full_mean) != np.sign(loo_mean))))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Item 5: sticky Q-learning fits, 90-10 and 80-20 only, per animal/mouse
# ---------------------------------------------------------------------------

def _flag_bounds(alpha, beta, kappa):
    flags = []
    if abs(alpha - QLEARN_BOUNDS["alpha"][0]) < BOUND_TOL or abs(alpha - QLEARN_BOUNDS["alpha"][1]) < BOUND_TOL:
        flags.append("alpha")
    if abs(beta - QLEARN_BOUNDS["beta"][0]) < BOUND_TOL or abs(beta - QLEARN_BOUNDS["beta"][1]) < BOUND_TOL:
        flags.append("beta")
    if abs(kappa - QLEARN_BOUNDS["kappa"][0]) < BOUND_TOL or abs(kappa - QLEARN_BOUNDS["kappa"][1]) < BOUND_TOL:
        flags.append("kappa")
    return ",".join(flags)


def fit_sticky_by_id_condition(df, id_col, cond_col, conditions, seed_base_start=0):
    rows = []
    seed_counter = seed_base_start
    for (ident, cond), g in df[df[cond_col].isin(conditions)].groupby([id_col, cond_col], observed=True):
        g = g.sort_values(["Session_ID" if "Session_ID" in g.columns else "Session", "Trial"])
        choices = g["Choice_Binary"].to_numpy().astype(int)
        rewards = g["Outcome_Binary"].to_numpy().astype(int)
        res = rp.fit_sticky_model(choices, rewards, seed_base=seed_counter)
        seed_counter += 1
        alpha, beta, kappa = res.x
        rows.append({
            id_col: ident, cond_col: cond, "alpha": float(alpha), "beta": float(beta), "kappa": float(kappa),
            "nll": float(res.fun), "n_trials": int(len(g)), "converged": bool(res.success),
            "at_bound": _flag_bounds(alpha, beta, kappa),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Item 6: trial-level Q-values from a FITTED (alpha, beta, kappa), for the
# choice-vs-|Q_diff| dissociation check (Fig 7 panel g's own machinery,
# sx7.violation_vs_qdiff_by_state, reused unmodified).
# ---------------------------------------------------------------------------

def simulate_qvalues(choices, rewards, alpha, beta, kappa):
    """Same recurrence as run_pipeline.qlearn_sticky_nll's inner loop, but
    recording Q_left/Q_right/Q_diff per trial instead of only the NLL --
    a read-only companion to the already-fitted model, not a new method."""
    Q = np.array([0.5, 0.5], dtype=float)
    prev_choice = None
    q_left, q_right = [], []
    for c, r in zip(choices, rewards):
        q_left.append(Q[0])
        q_right.append(Q[1])
        Q[c] += alpha * (r - Q[c])
        prev_choice = c
    return np.array(q_left), np.array(q_right)


def add_choice_vs_qdiff_columns(df_sorted, alpha, beta, kappa):
    d = df_sorted.copy()
    choices = d["Choice_Binary"].to_numpy().astype(int)
    rewards = d["Outcome_Binary"].to_numpy().astype(int)
    q_left, q_right = simulate_qvalues(choices, rewards, alpha, beta, kappa)
    d["Q_left"], d["Q_right"] = q_left, q_right
    d["Q_diff"] = d["Q_right"] - d["Q_left"]
    d["Chose_Higher_Q"] = (
        ((d["Choice_Binary"] == 1) & (d["Q_diff"] > 0)) | ((d["Choice_Binary"] == 0) & (d["Q_diff"] < 0))
    ).astype(float)
    return d[d["Q_diff"] != 0].copy()


def qdiff_dissociation_marmoset_8020(df_marmoset, fits_df, states=("Directed Exploration", "Random Exploration"),
                                     n_bins=10):
    """Pools all 5 animals' 80-20 trials (each animal's own fitted
    alpha/beta/kappa used to simulate ITS OWN Q-values), then calls
    sx7.violation_vs_qdiff_by_state exactly as Fig 7 panel g does."""
    parts = []
    for animal in MARMOSET_ANIMALS:
        frow = fits_df[(fits_df["Animal_Name"] == animal) & (fits_df["prob_Condition"] == "80-20")]
        if frow.empty:
            continue
        alpha, beta, kappa = frow.iloc[0][["alpha", "beta", "kappa"]]
        g = df_marmoset[(df_marmoset["Animal_Name"] == animal) & (df_marmoset["prob_Condition"] == "80-20")]
        g = g.sort_values(["Session_ID", "Trial"])
        parts.append(add_choice_vs_qdiff_columns(g, alpha, beta, kappa))
    df_valid = pd.concat(parts, ignore_index=True)
    return sx7.violation_vs_qdiff_by_state(df_valid, list(states), n_bins=n_bins), df_valid
