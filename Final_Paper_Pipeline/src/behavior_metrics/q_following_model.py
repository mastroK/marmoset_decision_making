"""Per-animal Q-learning + sticky choice-kernel model, and the "does the
animal follow Q-values" panels it feeds (Supplementary Figure 3).

Ported from _source_archive/by_figure/SuppFig3/SuppFig3_candidate_07_GLM_HMM_v1_cleaned.ipynb,
STEP 1-9 (lines 1-538: data prep through the sticky-model Q-value computation)
and the Q-following aggregation cells (In[17]/In[18], lines 999-1045). The
notebook also contains a later, explicitly abandoned "OLD STEP 8" forgetting-
model variant (line 544, commented "DO NOT USE ... NO LONGER USING THIS
BECAUSE IT LEADS TO AN UNINTERPRETABLE TAU") -- not ported.
"""

import math
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy import stats as scipy_stats


def _code_choice(physical_choice):
    if physical_choice in ("BottomLeft", "LeftCenter", "TopLeft"):
        return 0
    elif physical_choice in ("BottomRight", "RightCenter", "TopRight"):
        return 1
    return np.nan


def prepare_2abt_dataframe(df, task_type, prob_condition):
    """Filter to the task/probability condition and add the minimal set of
    derived columns the Q-following panels need: Choice_Binary (with the
    vertical-session Top/Bottom recoding), Outcome_Binary, Trial_in_Block.

    (lines 86-98 filter/sort; 111-159 choice coding incl. vertical-session
    detection; 171-172 Outcome_Binary; 285-291 Trial_in_Block via BlockCount)
    """
    df_filtered = df[
        (df["Task_Type"] == task_type) & (df["prob_Condition"] == prob_condition)
    ].copy()
    df_filtered = df_filtered.sort_values(
        ["Animal_Name", "Session_ID", "Trial"]
    ).reset_index(drop=True)

    df_filtered["Choice_Binary"] = df_filtered["PhysicalChoice"].map(_code_choice)

    session_sides = df_filtered.groupby("Session_ID").apply(
        lambda x: pd.Series({
            "has_left": x["PhysicalChoice"].str.contains("Left").any(),
            "has_right": x["PhysicalChoice"].str.contains("Right").any(),
        })
    ).reset_index()
    vertical_sessions = session_sides[
        ~session_sides["has_left"] | ~session_sides["has_right"]
    ]["Session_ID"].tolist()
    if vertical_sessions:
        vmask = df_filtered["Session_ID"].isin(vertical_sessions)
        df_filtered.loc[vmask, "Choice_Binary"] = (
            df_filtered.loc[vmask, "PhysicalChoice"].str.contains("Top").astype(int)
        )

    df_filtered["Outcome_Binary"] = df_filtered["Outcome"].astype(int)
    df_filtered["Trial_in_Block"] = (
        df_filtered.groupby(["Session_ID", "BlockCount"]).cumcount()
    )

    # ADDITIVE (Figure 5): whether the right option was the high-reward-
    # probability side on this trial, needed for panel a's block-background
    # shading. Same formula as src/features/state_features.py's
    # build_state_features_df (same Reversal/80-20 snapshot, same ProbReward
    # semantics -- ProbReward is the CHOSEN option's own reward probability,
    # so together with Choice_Binary it identifies which side was high-prob
    # regardless of which side was actually chosen). Does not alter any
    # existing column; Supp Fig 3 does not read this field.
    df_filtered["High_Prob_Is_Right"] = (
        ((df_filtered["ProbReward"] == 0.8) & (df_filtered["Choice_Binary"] == 1))
        | ((df_filtered["ProbReward"] == 0.2) & (df_filtered["Choice_Binary"] == 0))
    )
    return df_filtered


def _session_starts(session_ids):
    """Boolean list, True on the first trial of each session in an already
    ordered sequence of Session_ID values (consecutive equal IDs = one
    session; a session repeated by bootstrap resampling must be passed as
    distinct consecutive blocks, see `_block_starts`)."""
    out, prev = [], object()
    for sid in session_ids:
        out.append(sid != prev)
        prev = sid
    return out


def _block_starts(lengths):
    """Session-start flags for a concatenation of blocks of the given lengths."""
    out = []
    for n in lengths:
        out.extend([True] + [False] * (int(n) - 1))
    return out


def _qlearn_sticky_nll(params, choices, rewards, new_session=None):
    """Negative log-likelihood of the Q-learning + choice-kernel model.

    `new_session` (optional, same length as `choices`): True on the first
    trial of each session, where Q-values are reset to 0.5 and the choice
    kernel to 0 -- the convention of `compute_qvalues_sticky` and the
    Methods. Since 2026-10-17 every fit passes it (RA8 showed the reset fits
    better in all five animals and moves parameters only in the third
    decimal). Without it the sequence is treated as one continuous session.
    Plain-float loop (about 10x faster than the previous numpy-scalar loop;
    identical likelihood).
    """
    alpha, beta, kappa = params
    if not (0 < alpha < 1) or beta <= 0:
        return np.inf
    q0 = q1 = 0.5
    nll = 0.0
    prev = -1
    if new_session is None:
        new_session = [False] * len(choices)
    for c, r, ns in zip(choices, rewards, new_session):
        if ns:
            q0 = q1 = 0.5
            prev = -1
        z = beta * (q1 - q0)
        if prev >= 0:
            z += kappa if prev == 1 else -kappa
        z = 50.0 if z > 50.0 else (-50.0 if z < -50.0 else z)
        p1 = 1.0 / (1.0 + math.exp(-z))
        p = p1 if c == 1 else (1.0 - p1)
        nll -= math.log(p + 1e-12)
        if c == 1:
            q1 += alpha * (r - q1)
        else:
            q0 += alpha * (r - q0)
        prev = c
    return nll


def fit_sticky_qlearning(df, x0, bounds, n_starts=50, seed=42, reset_per_session=True):
    """Fit the per-animal Q-learning + choice-kernel model (alpha = learning
    rate, beta = inverse temperature, kappa = choice-kernel weight), pooling
    each animal's sessions.

    Since 2026-10-17 (reviewer response, RA8): Q-values and the choice kernel
    are reset at the start of every session (`reset_per_session`, matching
    `compute_qvalues_sticky` and the Methods), and the fit is run from
    `n_starts` starting points -- `x0` plus random draws within the bounds
    (`kernel_models.random_starts`, seeded) -- keeping the lowest NLL. The
    previous single-start, carried-over fit is `n_starts=1,
    reset_per_session=False`; RA8 showed its optimum is the same global
    optimum under that convention.
    Returns animal, alpha, beta, kappa, nll, n_trials, n_starts,
    n_starts_at_best (starts within 0.01 NLL of the best).
    """
    from .kernel_models import random_starts
    scipy_bounds = [
        tuple(bounds["alpha"]), tuple(bounds["beta"]), tuple(bounds["kappa"]),
    ]
    starts = random_starts("single", n_starts, seed, include=list(x0))
    rows = []
    for animal in df["Animal_Name"].unique():
        animal_data = df[df["Animal_Name"] == animal].sort_values(["Session_ID", "Trial"])
        choices = animal_data["Choice_Binary"].astype(int).tolist()
        rewards = animal_data["Outcome_Binary"].astype(int).tolist()
        new_session = _session_starts(animal_data["Session_ID"].tolist()) if reset_per_session else None

        fits = [minimize(_qlearn_sticky_nll, x0=np.array(st, float), args=(choices, rewards, new_session),
                         method="L-BFGS-B", bounds=scipy_bounds) for st in starts]
        best = min(fits, key=lambda r: r.fun)
        rows.append({
            "animal": animal, "alpha": best.x[0], "beta": best.x[1],
            "kappa": best.x[2], "nll": best.fun, "n_trials": len(choices),
            "n_starts": len(starts), "n_starts_at_best": int(sum(r.fun <= best.fun + 0.01 for r in fits)),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Session-level bootstrap CI for the
# plain (non-lapse) sticky model's 3 parameters -- same session-resampling-
# with-replacement + warm-started multi-restart pattern as
# `bootstrap_sticky_qlearning_lapse_ci` below, just for `fit_sticky_qlearning`'s
# 3 params instead of that function's 4 (RA1/Supp Fig 2/Fig 4 use only the
# single full-history point estimate, no CI).
# ---------------------------------------------------------------------------

def bootstrap_sticky_qlearning_ci(df, x0, bounds, point_estimate_df, n_bootstrap=30, n_restarts_per_boot=2,
                                   seed=42):
    """Session-level bootstrap 95% CI for `fit_sticky_qlearning`'s 3
    parameters, per animal: resamples that animal's OWN sessions with
    replacement (`n_bootstrap` times, seed `seed+b`), refits (warm-started
    from `point_estimate_df`'s own fit, `n_restarts_per_boot` restarts),
    and takes the 2.5/97.5 percentiles of the resulting distributions.

    Returns a DataFrame: animal, {param}_ci95_low/high for param in
    alpha/beta/kappa, n_bootstrap.
    """
    scipy_bounds = [tuple(bounds["alpha"]), tuple(bounds["beta"]), tuple(bounds["kappa"])]
    rows = []
    for animal in df["Animal_Name"].unique():
        animal_df = df[df["Animal_Name"] == animal]
        sessions = animal_df["Session_ID"].unique()
        point_row = point_estimate_df[point_estimate_df["animal"] == animal].iloc[0]
        warm_start = [point_row["alpha"], point_row["beta"], point_row["kappa"]]

        boot_params = {"alpha": [], "beta": [], "kappa": []}
        for b in range(n_bootstrap):
            rng_b = np.random.default_rng(seed + b)
            boot_sessions = rng_b.choice(sessions, size=len(sessions), replace=True)
            # BUG FIX: a session drawn more than once must
            # appear as 2 separate sequential passes through its own trials,
            # not interleaved trial-by-trial. Sorting the concatenated result
            # by (Session_ID, Trial) -- the original approach -- collapses a
            # duplicated session's 2 copies into one Session_ID group and
            # re-sorts by Trial ACROSS both copies, producing [trial1(copy1),
            # trial1(copy2), trial2(copy1), trial2(copy2), ...] instead of
            # [trial1..N(copy1), trial1..N(copy2)] -- confirmed with a minimal
            # repro. This corrupts the recursive model's sequential
            # prev_choice/Q-value state at every duplicated-session boundary,
            # inflating apparent choice-stickiness (kappa) in every bootstrap
            # replicate (kappa's own point estimate is unaffected -- it's fit
            # on the true, non-resampled full dataset). Fix: sort each
            # session's OWN slice by Trial before concatenating, then keep
            # the concat's own block order (the resampling draw order) as
            # the final sequence -- no subsequent full-frame sort.
            boot_df = pd.concat(
                [animal_df[animal_df["Session_ID"] == s].sort_values("Trial") for s in boot_sessions],
                ignore_index=True,
            )
            choices = boot_df["Choice_Binary"].astype(int).tolist()
            rewards = boot_df["Outcome_Binary"].astype(int).tolist()
            new_session = _block_starts([int((animal_df["Session_ID"] == s).sum()) for s in boot_sessions])

            starts = [warm_start] + [
                [rng_b.uniform(lo, hi) for (lo, hi) in scipy_bounds] for _ in range(n_restarts_per_boot - 1)
            ]
            best_res = None
            for start in starts:
                res = minimize(
                    _qlearn_sticky_nll, x0=np.array(start), args=(choices, rewards, new_session),
                    method="L-BFGS-B", bounds=scipy_bounds,
                )
                if best_res is None or res.fun < best_res.fun:
                    best_res = res
            for name, val in zip(("alpha", "beta", "kappa"), best_res.x):
                boot_params[name].append(val)

        row = {"animal": animal, "n_bootstrap": n_bootstrap}
        for name, vals in boot_params.items():
            row[f"{name}_ci95_low"] = float(np.percentile(vals, 2.5))
            row[f"{name}_ci95_high"] = float(np.percentile(vals, 97.5))
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Reviewer-response addition (RA1_exploration_states.ipynb, R1-C1/R2-1/
# R2-Maj2 leakage-control adjudication, item B1): a fifth model added to
# the existing Supp Fig 2 four-model family (rl_model_comparison.py) --
# sticky Q-learning with a lapse mixture. Identical structure to
# `_qlearn_sticky_nll`/`fit_sticky_qlearning` (same continuous-across-
# sessions convention -- an animal's concatenated choices/rewards, Q not
# reset between sessions, matching how the existing sticky model is
# itself fit for Fig 4/Supp Fig 2's own "sticky" comparison entry; not a
# new inconsistency, this mirrors what's already there), with the
# observation model replaced by a lapse mixture:
#   p1 = (1-lambda)*sigmoid(beta*(Q[1]-Q[0]) + kappa*stick) + lambda*0.5
# fit jointly with alpha/beta/kappa. This is a genuinely new model (a
# 4th free parameter), so multiple seeded restarts are used, unlike the
# existing single-x0 fits.
# ---------------------------------------------------------------------------

def _qlearn_sticky_lapse_nll(params, choices, rewards, new_session=None):
    """Choice-kernel model with a lapse mixture; `new_session` as in
    `_qlearn_sticky_nll` (reset at each session since 2026-10-17)."""
    alpha, beta, kappa, lam = params
    if not (0 < alpha < 1) or beta <= 0 or not (0 <= lam <= 0.5):
        return np.inf
    q0 = q1 = 0.5
    nll = 0.0
    prev = -1
    if new_session is None:
        new_session = [False] * len(choices)
    for c, r, ns in zip(choices, rewards, new_session):
        if ns:
            q0 = q1 = 0.5
            prev = -1
        z = beta * (q1 - q0)
        if prev >= 0:
            z += kappa if prev == 1 else -kappa
        z = 50.0 if z > 50.0 else (-50.0 if z < -50.0 else z)
        p1 = (1 - lam) / (1.0 + math.exp(-z)) + lam * 0.5
        p = p1 if c == 1 else (1.0 - p1)
        nll -= math.log(p + 1e-12)
        if c == 1:
            q1 += alpha * (r - q1)
        else:
            q0 += alpha * (r - q0)
        prev = c
    return nll


def fit_sticky_qlearning_lapse(df, x0, bounds, n_restarts=5, seed=42):
    """Same per-animal fit as `fit_sticky_qlearning`, plus a jointly-fit
    lapse-mixture parameter (bounds `bounds["lam"]`, e.g. [0, 0.5]).
    `n_restarts` L-BFGS-B runs per animal (the first from `x0`, the rest
    from uniform draws within bounds via a seeded RNG), keeping the
    lowest-NLL result -- guards against local optima now that there's a
    4th free parameter, unlike the existing 3-parameter fits' single x0.
    Returns a DataFrame: animal, alpha, beta, kappa, lam, nll (summed,
    not averaged -- matching `fit_sticky_qlearning`'s own convention),
    n_trials, n_restarts_used.
    """
    scipy_bounds = [tuple(bounds["alpha"]), tuple(bounds["beta"]), tuple(bounds["kappa"]), tuple(bounds["lam"])]
    rng = np.random.default_rng(seed)
    rows = []
    for animal in df["Animal_Name"].unique():
        animal_data = df[df["Animal_Name"] == animal].sort_values(["Session_ID", "Trial"])
        choices = animal_data["Choice_Binary"].astype(int).tolist()
        rewards = animal_data["Outcome_Binary"].astype(int).tolist()
        new_session = _session_starts(animal_data["Session_ID"].tolist())

        starts = [list(x0)] + [
            [rng.uniform(lo, hi) for (lo, hi) in scipy_bounds] for _ in range(n_restarts - 1)
        ]
        best_res = None
        for start in starts:
            res = minimize(
                _qlearn_sticky_lapse_nll, x0=np.array(start), args=(choices, rewards, new_session),
                method="L-BFGS-B", bounds=scipy_bounds,
            )
            if best_res is None or res.fun < best_res.fun:
                best_res = res
        rows.append({
            "animal": animal, "alpha": best_res.x[0], "beta": best_res.x[1],
            "kappa": best_res.x[2], "lam": best_res.x[3], "nll": best_res.fun,
            "n_trials": int(len(choices)), "n_restarts_used": n_restarts,
        })
    return pd.DataFrame(rows)


def bootstrap_sticky_qlearning_lapse_ci(df, x0, bounds, point_estimate_df, n_bootstrap=30, n_restarts_per_boot=2,
                                         seed=42):
    """Session-level bootstrap 95% CI for `fit_sticky_qlearning_lapse`'s
    4 parameters, per animal: resamples that animal's OWN sessions with
    replacement (`n_bootstrap` times, seed `seed+b`), refits (warm-started
    from `point_estimate_df`'s own fit, `n_restarts_per_boot` restarts --
    fewer than the point estimate's, since the point estimate already
    searched broadly and a warm start needs less), and takes the 2.5/97.5
    percentiles of the resulting distributions.

    Returns a DataFrame: animal, {param}_ci95_low/high for param in
    alpha/beta/kappa/lam, n_bootstrap.
    """
    scipy_bounds = [tuple(bounds["alpha"]), tuple(bounds["beta"]), tuple(bounds["kappa"]), tuple(bounds["lam"])]
    rows = []
    for animal in df["Animal_Name"].unique():
        animal_df = df[df["Animal_Name"] == animal]
        sessions = animal_df["Session_ID"].unique()
        point_row = point_estimate_df[point_estimate_df["animal"] == animal].iloc[0]
        warm_start = [point_row["alpha"], point_row["beta"], point_row["kappa"], point_row["lam"]]

        boot_params = {"alpha": [], "beta": [], "kappa": [], "lam": []}
        for b in range(n_bootstrap):
            rng_b = np.random.default_rng(seed + b)
            boot_sessions = rng_b.choice(sessions, size=len(sessions), replace=True)
            # BUG FIX (same defect as above): see the
            # matching fix note in `bootstrap_sticky_qlearning_ci` above -- a
            # session drawn more than once must appear as 2 sequential
            # passes through its own trials, not interleaved trial-by-trial.
            # Sorting by (Session_ID, Trial) after concatenation does the
            # latter, corrupting the recursive model's sequential
            # prev_choice/Q-value state at every duplicated-session boundary.
            # This affects this function's alpha/beta/kappa/lam CI WIDTHS in
            # the already-reported RA1 addendum item B1 -- the point
            # estimates (fit on the true, non-resampled full dataset) are
            # unaffected.
            boot_df = pd.concat(
                [animal_df[animal_df["Session_ID"] == s].sort_values("Trial") for s in boot_sessions],
                ignore_index=True,
            )
            choices = boot_df["Choice_Binary"].astype(int).tolist()
            rewards = boot_df["Outcome_Binary"].astype(int).tolist()
            new_session = _block_starts([int((animal_df["Session_ID"] == s).sum()) for s in boot_sessions])

            starts = [warm_start] + [
                [rng_b.uniform(lo, hi) for (lo, hi) in scipy_bounds] for _ in range(n_restarts_per_boot - 1)
            ]
            best_res = None
            for start in starts:
                res = minimize(
                    _qlearn_sticky_lapse_nll, x0=np.array(start), args=(choices, rewards, new_session),
                    method="L-BFGS-B", bounds=scipy_bounds,
                )
                if best_res is None or res.fun < best_res.fun:
                    best_res = res
            for name, val in zip(("alpha", "beta", "kappa", "lam"), best_res.x):
                boot_params[name].append(val)

        row = {"animal": animal, "n_bootstrap": n_bootstrap}
        for name, vals in boot_params.items():
            row[f"{name}_ci95_low"] = float(np.percentile(vals, 2.5))
            row[f"{name}_ci95_high"] = float(np.percentile(vals, 97.5))
        rows.append(row)
    return pd.DataFrame(rows)


def aic_bic(nll_total, n_params, n_trials):
    """AIC = 2k + 2*NLL, BIC = k*ln(n) + 2*NLL. `nll_total` must be the
    SUMMED (not mean-per-trial) negative log-likelihood."""
    aic = 2 * n_params + 2 * nll_total
    bic = n_params * np.log(n_trials) + 2 * nll_total
    return float(aic), float(bic)


# ---------------------------------------------------------------------------
# Reviewer-response addition (item B2): the two-stage lapse fit -- holds
# Q_diff at the CANONICAL pipeline's already-fitted values (Fig4.json's
# alpha/beta/kappa via compute_qvalues_sticky, NOT re-fit here), and fits
# ONLY beta'/kappa'/lambda by MLE. This is a plain (vectorized) logistic-
# with-lapse regression, not a recursive Q-value simulation -- it exists
# solely so item C's posteriors are computed on the same Q_diff every
# other RA1 analysis already uses, not as an independent model-comparison
# result (B1 is that).
# ---------------------------------------------------------------------------

def _logistic_lapse_nll_vectorized(params, choice, qdiff, stick):
    beta, kappa, lam = params
    if not (0 <= lam <= 0.5):
        return np.inf
    z = beta * qdiff + kappa * stick
    p1_softmax = 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))
    p1 = (1 - lam) * p1_softmax + lam * 0.5
    p = np.where(choice == 1, p1, 1.0 - p1)
    return float(-np.sum(np.log(np.clip(p, 1e-12, 1 - 1e-12))))


def add_stick_column(df_q):
    """Previous-trial choice-stickiness indicator (+1/-1, 0 at each
    session's first trial), same convention as `_qlearn_sticky_nll`'s own
    `stick` -- needed by the two-stage lapse fit since it does not
    recompute choices recursively."""
    d = df_q.sort_values(["Animal_Name", "Session_ID", "Trial"]).copy()
    prev_choice = d.groupby(["Animal_Name", "Session_ID"])["Choice_Binary"].shift(1)
    d["Stick"] = prev_choice.map({1: 1.0, 0: -1.0}).fillna(0.0)
    return d


def fit_two_stage_lapse_by_animal(df_q, x0, bounds, n_restarts=5, seed=42):
    """Fits beta'/kappa'/lambda per animal by MLE, holding Q_diff (and
    Choice_Binary) fixed at the canonical pipeline's own values -- `df_q`
    must already have Q_diff/Choice_Binary/Stick (see `add_stick_column`).
    Multiple seeded restarts (cheap here -- vectorized, no per-trial
    Python loop). Returns a DataFrame: animal, beta, kappa, lam, nll
    (summed), n_trials.
    """
    scipy_bounds = [tuple(bounds["beta"]), tuple(bounds["kappa"]), tuple(bounds["lam"])]
    rng = np.random.default_rng(seed)
    rows = []
    for animal in df_q["Animal_Name"].unique():
        d = df_q[df_q["Animal_Name"] == animal].dropna(subset=["Q_diff", "Choice_Binary", "Stick"])
        choice = d["Choice_Binary"].values.astype(int)
        qdiff = d["Q_diff"].values.astype(float)
        stick = d["Stick"].values.astype(float)

        starts = [list(x0)] + [
            [rng.uniform(lo, hi) for (lo, hi) in scipy_bounds] for _ in range(n_restarts - 1)
        ]
        best_res = None
        for start in starts:
            res = minimize(
                _logistic_lapse_nll_vectorized, x0=np.array(start), args=(choice, qdiff, stick),
                method="L-BFGS-B", bounds=scipy_bounds,
            )
            if best_res is None or res.fun < best_res.fun:
                best_res = res
        rows.append({
            "animal": animal, "beta": best_res.x[0], "kappa": best_res.x[1], "lam": best_res.x[2],
            "nll": best_res.fun, "n_trials": int(len(choice)),
        })
    return pd.DataFrame(rows)


def bootstrap_two_stage_lapse_ci(df_q, x0, bounds, point_estimate_df, n_bootstrap=200, seed=42):
    """Session-level bootstrap 95% CI for `fit_two_stage_lapse_by_animal`'s
    3 parameters, per animal. Cheap (vectorized NLL), so a larger
    `n_bootstrap` than the recursive B1 fit's bootstrap is affordable --
    single restart per replicate, warm-started from the point estimate.
    """
    scipy_bounds = [tuple(bounds["beta"]), tuple(bounds["kappa"]), tuple(bounds["lam"])]
    rows = []
    for animal in df_q["Animal_Name"].unique():
        animal_df = df_q[df_q["Animal_Name"] == animal]
        sessions = animal_df["Session_ID"].unique()
        point_row = point_estimate_df[point_estimate_df["animal"] == animal].iloc[0]
        warm_start = np.array([point_row["beta"], point_row["kappa"], point_row["lam"]])

        boot_params = {"beta": [], "kappa": [], "lam": []}
        for b in range(n_bootstrap):
            rng_b = np.random.default_rng(seed + b)
            boot_sessions = rng_b.choice(sessions, size=len(sessions), replace=True)
            boot_df = pd.concat(
                [animal_df[animal_df["Session_ID"] == s] for s in boot_sessions], ignore_index=True
            ).dropna(subset=["Q_diff", "Choice_Binary", "Stick"])
            choice = boot_df["Choice_Binary"].values.astype(int)
            qdiff = boot_df["Q_diff"].values.astype(float)
            stick = boot_df["Stick"].values.astype(float)

            res = minimize(
                _logistic_lapse_nll_vectorized, x0=warm_start, args=(choice, qdiff, stick),
                method="L-BFGS-B", bounds=scipy_bounds,
            )
            for name, val in zip(("beta", "kappa", "lam"), res.x):
                boot_params[name].append(val)

        row = {"animal": animal, "n_bootstrap": n_bootstrap}
        for name, vals in boot_params.items():
            row[f"{name}_ci95_low"] = float(np.percentile(vals, 2.5))
            row[f"{name}_ci95_high"] = float(np.percentile(vals, 97.5))
        rows.append(row)
    return pd.DataFrame(rows)


def compute_qvalues_sticky(df, params_df):
    """Run the fitted sticky Q-learning model forward on each animal's
    actual choices/outcomes to generate trial-by-trial Q-values.
    (lines 472-532)

    ADDITIVE (Figure 4): also returns "Model_Log_Odds", the raw pre-sigmoid
    decision variable z = beta*(Q_right-Q_left) + kappa*stick -- i.e.
    logit(Model_P_Right), and exactly the manuscript's Fig 4 V(t) ("Action
    Value: V(t) = beta*[Q(right,t)-Q(left,t)] + kappa*C(t)"). Kept in its
    raw (unsquashed, clipped) form rather than re-derived via
    log(p/(1-p)) from Model_P_Right, which would lose precision once
    Model_P_Right saturates near 0/1. Every previously-existing field
    (Q_left, Q_right, Q_diff, Model_P_Right) is computed identically to
    before this was added -- Supp Fig 3, which depends on this function, is
    unaffected.
    """
    all_rows = []
    for _, param_row in params_df.iterrows():
        animal = param_row["animal"]
        alpha, beta, kappa = param_row["alpha"], param_row["beta"], param_row["kappa"]

        animal_data = df[df["Animal_Name"] == animal].sort_values(["Session_ID", "Trial"])
        for session_id, session_data in animal_data.groupby("Session_ID", sort=False):
            session_data = session_data.sort_values("Trial")
            Q = np.array([0.5, 0.5], dtype=float)
            prev_choice = None
            for _, trial in session_data.iterrows():
                c = int(trial["Choice_Binary"])
                r = int(trial["Outcome_Binary"])
                stick = 0.0 if prev_choice is None else (1.0 if prev_choice == 1 else -1.0)
                z = beta * (Q[1] - Q[0]) + kappa * stick
                z_clipped = np.clip(z, -50, 50)
                p_right = 1.0 / (1.0 + np.exp(-z_clipped))
                all_rows.append({
                    "Animal_Name": animal, "Session_ID": session_id, "Trial": trial["Trial"],
                    "Q_left": Q[0], "Q_right": Q[1], "Q_diff": Q[1] - Q[0],
                    "Model_P_Right": p_right, "Model_Log_Odds": z_clipped,
                })
                Q[c] += alpha * (r - Q[c])
                prev_choice = c

    qval_df = pd.DataFrame(all_rows)
    df_q = df.merge(
        qval_df[["Animal_Name", "Session_ID", "Trial", "Q_left", "Q_right", "Q_diff",
                 "Model_P_Right", "Model_Log_Odds"]],
        on=["Animal_Name", "Session_ID", "Trial"], how="left",
    )
    return df_q


def add_chose_higher_q(df_q):
    """Whether the animal's choice matched the model's higher-valued option.
    Ties (Q_diff == 0) are excluded, matching the source. (lines 1002-1009)
    """
    df_q = df_q.copy()
    df_q["Chose_Higher_Q"] = (
        ((df_q["Choice_Binary"] == 1) & (df_q["Q_diff"] > 0))
        | ((df_q["Choice_Binary"] == 0) & (df_q["Q_diff"] < 0))
    ).astype(float)
    # ADDITIVE (Figure 5): "violation" = the complementary framing of the
    # same boolean ("chose the LOWER-Q option" rather than "chose the
    # higher-Q option") -- computed from Chose_Higher_Q without changing it.
    df_q["Violation"] = 1.0 - df_q["Chose_Higher_Q"]
    return df_q[df_q["Q_diff"] != 0].copy()


def q_following_by_animal(df_valid):
    """Per-animal, per-session P(follow Q-values); animal-level mean/sem
    across sessions, plus a per-animal Wilcoxon test vs. chance (0.5).
    (Panel A, lines 1026-1031)
    """
    session_animal = (
        df_valid.groupby(["Animal_Name", "Session_ID"])["Chose_Higher_Q"].mean().reset_index()
    )
    animal_means = session_animal.groupby("Animal_Name")["Chose_Higher_Q"].mean()
    stat, p = scipy_stats.wilcoxon(animal_means - 0.5)
    return {
        "session_animal": session_animal,
        "animal_means": animal_means.to_dict(),
        "n_animals": int(animal_means.shape[0]),
        "mean": float(animal_means.mean()),
        "sem": float(animal_means.sem()),
        "wilcoxon_stat_vs_chance": float(stat),
        "wilcoxon_p_vs_chance": float(p),
    }


def q_following_by_trial_in_block(df_valid):
    """Per-animal, per-session, per-block-position P(follow Q-values).
    (Panel B, lines 1034-1038)
    """
    return (
        df_valid.groupby(["Animal_Name", "Session_ID", "Trial_in_Block"])["Chose_Higher_Q"]
        .mean().reset_index()
    )


def q_following_by_outcome(df_valid):
    """Per-session P(follow Q-values) split by the PREVIOUS trial's outcome
    (win/loss), with the fitted model's own prediction, plus per-animal
    paired tests.

    CORRECTED 2026-11-25. The submitted analysis (source notebook
    SuppFig3_candidate_07_GLM_HMM_v1_cleaned, "Panel C: by previous outcome")
    and this function until today grouped by `Outcome_Binary`, the outcome of
    the SAME trial whose adherence is scored. That split is circular: choosing
    the higher-Q option is choosing the side more likely to pay, so adherence
    is higher on rewarded trials by construction (0.793 vs 0.569). The split
    is now by the previous trial's outcome within the session
    (`Prev_Outcome_Binary`), as the Results and legends describe it.

    The model's prediction per trial is Model_P_Higher_Q, the fitted policy's
    probability of choosing the higher-Q option (see
    add_model_p_higher_q); it is averaged exactly like the observed
    adherence (per session, then per animal).
    """
    d = add_model_p_higher_q(add_prev_outcome(df_valid))
    d = d[d["Prev_Outcome_Binary"].notna()]
    session_outcome = (
        d.groupby(["Animal_Name", "Session_ID", "Prev_Outcome_Binary"])[["Chose_Higher_Q", "Model_P_Higher_Q"]]
        .mean().reset_index()
    )
    session_outcome["Prev_Outcome_Binary"] = session_outcome["Prev_Outcome_Binary"].astype(int)
    by_animal = session_outcome.groupby(["Animal_Name", "Prev_Outcome_Binary"])[["Chose_Higher_Q", "Model_P_Higher_Q"]].mean()
    animal_outcome = by_animal["Chose_Higher_Q"].unstack("Prev_Outcome_Binary").dropna()
    animal_pred = by_animal["Model_P_Higher_Q"].unstack("Prev_Outcome_Binary").reindex(animal_outcome.index)
    stat, p = scipy_stats.wilcoxon(animal_outcome[1], animal_outcome[0])

    # ADDITIVE (Figure 5c): the manuscript's Fig 5c reports this same
    # rewarded-vs-unrewarded adherence comparison with a *paired t-test*
    # (not the Wilcoxon signed-rank test Supp Fig 3 already uses) --
    # added as new keys alongside the existing wilcoxon_stat/wilcoxon_p,
    # which are untouched. Per this pipeline's standing pseudoreplication
    # fix, both a naive session-level paired test (n=sessions, animal
    # membership ignored -- pseudoreplicated) and the corrected per-animal
    # paired test (n=5 animals) are reported; the per-animal one is treated
    # as the real result.
    ttest_stat_by_animal, ttest_p_by_animal = scipy_stats.ttest_rel(
        animal_outcome[1], animal_outcome[0]
    )
    session_pivot = (
        session_outcome.pivot_table(index="Session_ID", columns="Prev_Outcome_Binary",
                                     values="Chose_Higher_Q")
        .dropna()
    )
    naive_ttest_stat, naive_ttest_p = scipy_stats.ttest_rel(
        session_pivot[1], session_pivot[0]
    )

    # observed vs the single-kappa model's own prediction, per outcome and for the asymmetry
    vs_model = {}
    for o, name in ((1, "after_win"), (0, "after_loss")):
        t, pv = scipy_stats.ttest_rel(animal_outcome[o], animal_pred[o])
        vs_model[name] = {"observed_mean": float(animal_outcome[o].mean()), "observed_sem": float(animal_outcome[o].sem()),
                          "predicted_mean": float(animal_pred[o].mean()), "predicted_sem": float(animal_pred[o].sem()),
                          "paired_t": float(t), "p": float(pv),
                          "n_animals_observed_above": int((animal_outcome[o] > animal_pred[o]).sum())}
    asym_obs = animal_outcome[1] - animal_outcome[0]
    asym_pred = animal_pred[1] - animal_pred[0]
    t, pv = scipy_stats.ttest_rel(asym_obs, asym_pred)
    vs_model["asymmetry_win_minus_loss"] = {"observed_mean": float(asym_obs.mean()), "observed_sem": float(asym_obs.sem()),
                                            "predicted_mean": float(asym_pred.mean()), "predicted_sem": float(asym_pred.sem()),
                                            "paired_t": float(t), "p": float(pv),
                                            "n_animals_observed_above": int((asym_obs > asym_pred).sum())}

    return {
        "session_outcome": session_outcome,
        "split_by": "outcome of the previous trial in the same session (Prev_Outcome_Binary); corrected 2026-11-25",
        "n_animals": int(animal_outcome.shape[0]),
        "p_follow_win": float(animal_outcome[1].mean()),
        "p_follow_win_sem": float(animal_outcome[1].sem()),
        "p_follow_loss": float(animal_outcome[0].mean()),
        "p_follow_loss_sem": float(animal_outcome[0].sem()),
        "model_predicted_p_follow_win": float(animal_pred[1].mean()),
        "model_predicted_p_follow_loss": float(animal_pred[0].mean()),
        "observed_vs_model": vs_model,
        "wilcoxon_stat": float(stat),
        "wilcoxon_p": float(p),
        "paired_ttest_stat_by_animal": float(ttest_stat_by_animal),
        "paired_ttest_p_by_animal": float(ttest_p_by_animal),
        "paired_ttest_df_by_animal": int(animal_outcome.shape[0] - 1),
        "paired_ttest_stat_naive_session_level": float(naive_ttest_stat),
        "paired_ttest_p_naive_session_level": float(naive_ttest_p),
        "n_sessions_naive": int(session_pivot.shape[0]),
    }


def violation_rate_by_animal(df_valid):
    """Violation rate (1 - Chose_Higher_Q) per session/animal -- Figure 5b.
    ADDITIVE: reuses q_following_by_animal's own per-session/per-animal
    grouping and simply reframes it as violation rather than following (the
    same underlying per-session quantity, complementary framing)."""
    follow = q_following_by_animal(df_valid)
    session_animal = follow["session_animal"].copy()
    session_animal["Violation_Rate"] = 1.0 - session_animal["Chose_Higher_Q"]
    animal_means = session_animal.groupby("Animal_Name")["Violation_Rate"].mean()
    return {
        "session_animal": session_animal,
        "animal_means": animal_means.to_dict(),
        "n_animals": int(animal_means.shape[0]),
        # "Overall mean ... across all animals and sessions" (Figure 5b
        # legend, dashed line) -- pooled equally over all sessions,
        # NOT animal-weighted (see mean_of_animal_means below for the
        # animal-weighted alternative, reported alongside for transparency).
        "overall_mean_pooled_sessions": float(session_animal["Violation_Rate"].mean()),
        "mean_of_animal_means": float(animal_means.mean()),
        "sem_of_animal_means": float(animal_means.sem()),
    }


def violation_rate_by_trial_in_block(df_valid):
    """Violation rate (1 - Chose_Higher_Q) per animal/session/trial-in-block
    -- Figure 5d. ADDITIVE: reuses q_following_by_trial_in_block's own
    grouping, reframed as violation."""
    by_pos = q_following_by_trial_in_block(df_valid).copy()
    by_pos["Violation_Rate"] = 1.0 - by_pos["Chose_Higher_Q"]
    return by_pos


def add_model_p_higher_q(df_valid):
    """Model_P_Higher_Q: the fitted policy's probability of choosing the
    option with the higher Q-value on this trial, P_model(right) if
    Q_right > Q_left, otherwise 1 - P_model(right) (ties are already
    excluded from df_valid). Its mean is the adherence rate the model itself
    predicts, the direct counterpart of the observed Chose_Higher_Q."""
    d = df_valid.copy()
    p = d["Model_P_Right"]
    d["Model_P_Higher_Q"] = np.where(d["Q_diff"] > 0, p, 1.0 - p)
    return d


def add_policy_predicted_adherence(df_valid):
    """Per-trial policy-predicted adherence (Supp Fig 3 b, c).

    CORRECTED 2026-11-25. Policy_Predicted_Adherence is now the model's own
    probability of choosing the higher-Q option (Model_P_Higher_Q), the
    quantity the observed adherence (Chose_Higher_Q) should be compared with.
    Until today it was p^2 + (1 - p)^2, the probability that two independent
    draws from the policy agree; that formula had been chosen because it
    reproduced the submitted number (0.722), not because it predicts
    adherence. It is kept as Policy_Two_Draw_Agreement, and max(p, 1 - p)
    as Policy_Argmax_Single_Draw (the probability that a draw picks the
    option the policy favours, which can differ from the higher-Q option
    because of the choice kernel), both for the record only.
    """
    df_valid = add_model_p_higher_q(df_valid)
    p = df_valid["Model_P_Right"]
    df_valid["Policy_Predicted_Adherence"] = df_valid["Model_P_Higher_Q"]
    df_valid["Policy_Two_Draw_Agreement"] = p**2 + (1.0 - p) ** 2
    df_valid["Policy_Argmax_Single_Draw"] = np.maximum(p, 1.0 - p)
    return df_valid


def observed_vs_predicted_adherence_by_animal(df_valid_pred):
    """Per-animal observed P(Q-adherence) vs. policy-predicted adherence
    rate (Supp Fig 3 panel b) -- same per-session-then-per-animal
    aggregation as q_following_by_animal, applied to Chose_Higher_Q
    (observed), Policy_Predicted_Adherence (predicted, primary "two draws
    agree" definition), and Policy_Argmax_Single_Draw (predicted,
    alternative "single draw produces the argmax" reading -- see
    add_policy_predicted_adherence docstring), plus paired t-tests across
    animals (observed vs. each predicted definition; matching the
    manuscript's own t(4) comparison in form, Results text/Supp Fig 3b
    legend)."""
    cols = ["Chose_Higher_Q", "Policy_Predicted_Adherence", "Policy_Argmax_Single_Draw", "Policy_Two_Draw_Agreement"]
    session_animal = (
        df_valid_pred.groupby(["Animal_Name", "Session_ID"])[cols].mean().reset_index()
    )
    animal_means = session_animal.groupby("Animal_Name")[cols].mean()
    stat_two, p_two = scipy_stats.ttest_rel(
        animal_means["Chose_Higher_Q"], animal_means["Policy_Two_Draw_Agreement"]
    )
    stat, p = scipy_stats.ttest_rel(
        animal_means["Chose_Higher_Q"], animal_means["Policy_Predicted_Adherence"]
    )
    stat_alt, p_alt = scipy_stats.ttest_rel(
        animal_means["Chose_Higher_Q"], animal_means["Policy_Argmax_Single_Draw"]
    )
    return {
        "animal_observed": animal_means["Chose_Higher_Q"].to_dict(),
        "animal_predicted": animal_means["Policy_Predicted_Adherence"].to_dict(),
        "n_animals": int(animal_means.shape[0]),
        "observed_mean": float(animal_means["Chose_Higher_Q"].mean()),
        "observed_sem": float(animal_means["Chose_Higher_Q"].sem()),
        "predicted_mean": float(animal_means["Policy_Predicted_Adherence"].mean()),
        "predicted_sem": float(animal_means["Policy_Predicted_Adherence"].sem()),
        "paired_ttest_df": int(animal_means.shape[0] - 1),
        "paired_ttest_stat": float(stat),
        "paired_ttest_p": float(p),
        # Cross-check using the sentence's other ("single draw produces the
        # argmax") reading -- see docstring above. Not the primary result.
        "animal_predicted_argmax_single_draw": animal_means["Policy_Argmax_Single_Draw"].to_dict(),
        "predicted_argmax_single_draw_mean": float(animal_means["Policy_Argmax_Single_Draw"].mean()),
        "predicted_argmax_single_draw_sem": float(animal_means["Policy_Argmax_Single_Draw"].sem()),
        "paired_ttest_stat_argmax_single_draw": float(stat_alt),
        "paired_ttest_p_argmax_single_draw": float(p_alt),
        # The formula used until 2026-11-25 (p^2 + (1-p)^2), for the record only.
        "predicted_definition": "model P(choose the higher-Q option), Model_P_Higher_Q (corrected 2026-11-25)",
        "previous_two_draw_agreement_mean": float(animal_means["Policy_Two_Draw_Agreement"].mean()),
        "previous_two_draw_agreement_sem": float(animal_means["Policy_Two_Draw_Agreement"].sem()),
        "paired_ttest_stat_two_draw_agreement": float(stat_two),
        "paired_ttest_p_two_draw_agreement": float(p_two),
    }


def add_prev_outcome(df_valid):
    """Previous-trial binary outcome within (animal, session) -- needed to
    split panel c's observed-minus-predicted-adherence curve by whether the
    prior trial was rewarded. ADDITIVE: adds Prev_Outcome_Binary only."""
    d = df_valid.sort_values(["Animal_Name", "Session_ID", "Trial"]).copy()
    g = d.groupby(["Animal_Name", "Session_ID"])
    d["Prev_Outcome_Binary"] = g["Outcome_Binary"].shift(1)
    # df_valid has Q-value ties removed; only use the row above if it is the immediately preceding trial
    d.loc[g["Trial"].shift(1) != d["Trial"] - 1, "Prev_Outcome_Binary"] = np.nan
    return d


def adherence_diff_by_qdiff_and_outcome(df_valid_pred_prev, n_bins):
    """Observed-minus-predicted adherence (Chose_Higher_Q -
    Policy_Predicted_Adherence) as a function of |Q_right - Q_left|,
    split by whether the previous trial was rewarded -- Supp Fig 3 panel c.
    Bins |Q_diff| into `n_bins` equal-width bins over its observed range.
    """
    d = df_valid_pred_prev[df_valid_pred_prev["Prev_Outcome_Binary"].notna()].copy()
    d["Abs_Q_Diff"] = d["Q_diff"].abs()
    d["Adherence_Minus_Predicted"] = d["Chose_Higher_Q"] - d["Policy_Predicted_Adherence"]
    d["qdiff_bin"] = pd.cut(d["Abs_Q_Diff"], bins=n_bins)

    records = []
    for prev_outcome, sub in d.groupby("Prev_Outcome_Binary"):
        grouped = sub.groupby("qdiff_bin", observed=True)["Adherence_Minus_Predicted"].agg(
            mean="mean", sem="sem", n="count"
        ).reset_index()
        grouped["bin_center"] = grouped["qdiff_bin"].apply(lambda iv: iv.mid).astype(float)
        grouped["prev_outcome"] = int(prev_outcome)
        records.append(grouped)
    return pd.concat(records, ignore_index=True)


def violation_direction_by_animal(df_valid):
    """Direction of Q-value violations (left vs. right side chosen on
    violation trials) by animal -- Supp Fig 3 panel d. Choice_Binary is
    1=right, 0=left, so the mean of Choice_Binary among violation trials
    is the proportion directed right. Includes both the population-pooled
    test (matching the manuscript's own binomial test, pseudoreplicated
    across sessions/animals) and a per-animal Wilcoxon-vs-chance test (the
    pseudoreplication-corrected version), per this pipeline's standing
    convention -- both reported side by side.
    """
    viol = df_valid[df_valid["Violation"] == 1]
    per_animal_prop_right = viol.groupby("Animal_Name")["Choice_Binary"].mean()

    population_prop_right = float(viol["Choice_Binary"].mean())
    population_n = int(len(viol))
    population_binom = scipy_stats.binomtest(
        int(viol["Choice_Binary"].sum()), population_n, p=0.5
    )

    per_animal_stat, per_animal_p = scipy_stats.wilcoxon(per_animal_prop_right - 0.5)

    return {
        "n_violations_total": population_n,
        "n_violations_per_animal": {
            str(k): int(v) for k, v in viol.groupby("Animal_Name").size().items()
        },
        "population_prop_right": population_prop_right,
        "population_prop_left": 1.0 - population_prop_right,
        "population_binomial_p_naive": float(population_binom.pvalue),
        "per_animal_prop_right": {str(k): float(v) for k, v in per_animal_prop_right.items()},
        "per_animal_prop_left": {str(k): float(1.0 - v) for k, v in per_animal_prop_right.items()},
        "per_animal_wilcoxon_stat_vs_chance": float(per_animal_stat),
        "per_animal_wilcoxon_p_vs_chance": float(per_animal_p),
        "n_animals": int(per_animal_prop_right.shape[0]),
    }


def add_next_trial_fields(df_valid):
    """Next-trial (within animal/session) outcome and Q-following status --
    shared prep for Supp Fig 3 panels e (reward on next trial) and f
    (Q-following on next trial), both conditioned on the CURRENT trial's
    Violation status. ADDITIVE: adds Next_Outcome_Binary/Next_Chose_Higher_Q
    only."""
    d = df_valid.sort_values(["Animal_Name", "Session_ID", "Trial"]).copy()
    d["Next_Outcome_Binary"] = d.groupby(["Animal_Name", "Session_ID"])["Outcome_Binary"].shift(-1)
    d["Next_Chose_Higher_Q"] = d.groupby(["Animal_Name", "Session_ID"])["Chose_Higher_Q"].shift(-1)
    return d


def paired_by_violation(df_with_next, value_col):
    """Session-level (naive, matching the manuscript legend's own paired
    t-test -- pseudoreplicated across animals) and per-animal-corrected
    paired comparison of `value_col` on trials following a Q-violation vs.
    trials following adherence. Shared aggregation for Supp Fig 3 panel e
    (value_col="Next_Outcome_Binary") and panel f
    (value_col="Next_Chose_Higher_Q").
    """
    d = df_with_next[df_with_next[value_col].notna()].copy()
    session_level = (
        d.groupby(["Animal_Name", "Session_ID", "Violation"])[value_col]
        .mean().reset_index()
    )
    session_pivot = session_level.pivot_table(
        index=["Animal_Name", "Session_ID"], columns="Violation", values=value_col
    ).dropna()
    naive_stat, naive_p = scipy_stats.ttest_rel(session_pivot[1.0], session_pivot[0.0])

    animal_level = (
        session_level.groupby(["Animal_Name", "Violation"])[value_col]
        .mean().unstack("Violation").dropna()
    )
    animal_stat, animal_p = scipy_stats.ttest_rel(animal_level[1.0], animal_level[0.0])

    return {
        "session_pairs": session_pivot.rename(
            columns={0.0: "after_adherence", 1.0: "after_violation"}
        ).reset_index().to_dict(orient="records"),
        "n_sessions": int(session_pivot.shape[0]),
        "after_violation_mean": float(session_pivot[1.0].mean()),
        "after_violation_sem": float(session_pivot[1.0].sem()),
        "after_adherence_mean": float(session_pivot[0.0].mean()),
        "after_adherence_sem": float(session_pivot[0.0].sem()),
        "naive_session_level_ttest_stat": float(naive_stat),
        "naive_session_level_ttest_p": float(naive_p),
        "naive_session_level_df": int(session_pivot.shape[0] - 1),
        "n_animals": int(animal_level.shape[0]),
        "per_animal_ttest_stat": float(animal_stat),
        "per_animal_ttest_p": float(animal_p),
        "per_animal_df": int(animal_level.shape[0] - 1),
    }


def violation_rate_vs_accuracy_by_session(df_valid):
    """Session-level violation rate vs. accuracy (p(High Prob)) per animal,
    with per-animal linear regression (r, p) -- Supp Fig 3 panel g.
    "High Prob" here is (ProbReward == 0.8), i.e. whether the CHOSEN option
    was the higher-reward-probability side that trial (same ProbReward
    semantics used elsewhere in this module -- see prepare_2abt_dataframe's
    High_Prob_Is_Right docstring). Sessions are ordered chronologically by
    Date within animal (for the legend's early-to-late color gradient).
    """
    d = df_valid.copy()
    d["High_Prob"] = (d["ProbReward"] == 0.8).astype(int)
    session_level = d.groupby(["Animal_Name", "Session_ID"]).agg(
        violation_rate=("Violation", "mean"),
        p_high_prob=("High_Prob", "mean"),
        date=("Date", "first"),
    ).reset_index()

    results = {}
    for animal, sdf in session_level.groupby("Animal_Name"):
        sdf = sdf.sort_values("date").reset_index(drop=True)
        slope, intercept, r, p, se = scipy_stats.linregress(sdf["violation_rate"], sdf["p_high_prob"])
        results[animal] = {
            "n_sessions": int(len(sdf)),
            "r": float(r),
            "p": float(p),
            "slope": float(slope),
            "intercept": float(intercept),
            "sessions": sdf[["Session_ID", "violation_rate", "p_high_prob", "date"]].assign(
                session_order=range(len(sdf))
            ).to_dict(orient="records"),
        }
    return results


def select_representative_sessions(df_valid, animal):
    """Lowest- and highest-violation-rate sessions for one animal --
    Figure 5a's representative low/high violation sessions.

    JUDGMENT CALL: the manuscript names the animal (Fiona, Figure 5a
    legend) but does not give an exact session-selection rule beyond "low"
    and "high" violation rate sessions. This picks the single lowest- and
    single highest- per-session violation-rate session for that animal
    among its own sessions in the dataset (ties broken by Session_ID sort
    order, which does not occur in practice since violation rate is a
    continuous per-session mean over many trials).
    """
    sub = df_valid[df_valid["Animal_Name"] == animal]
    session_rate = sub.groupby("Session_ID")["Violation"].mean().sort_values()
    low_session, high_session = session_rate.index[0], session_rate.index[-1]
    return {
        "animal": animal,
        "low_session": low_session,
        "low_violation_rate": float(session_rate.loc[low_session]),
        "high_session": high_session,
        "high_violation_rate": float(session_rate.loc[high_session]),
        "n_sessions": int(session_rate.shape[0]),
        "session_rates": session_rate.to_dict(),
    }


def add_rolling_wsls_violation_features(df_q, rolling_window):
    """Reviewer-response addition (RA2_validation_statistics.ipynb, R2-2):
    rolling-window versions of win-stay, lose-switch, and Q-value-violation
    rate, for the "control clustering" check -- does state structure
    persist when the K-Means/HMM feature set additionally includes
    history-of-outcome information, not just the accuracy/switch-rate/
    deviation features the classifier itself is built from?

    Uses the SAME rolling-window/min_periods convention as
    `state_features.build_state_features_df`'s Rolling_Accuracy/
    Rolling_Switch_Rate (continuous, smoothed features suitable as K-Means/
    HMM inputs). `_WinStay`/`_LoseSwitch` are always-defined 0/1
    indicators of whether EACH trial itself was a win-stay/lose-switch
    trial (0 when it wasn't, e.g. lose-switch is 0 on a trial following a
    win) -- NOT NaN'd on whichever pattern doesn't apply: win-stay and
    lose-switch are mutually exclusive by construction (a trial's previous
    outcome is either a win or a loss, never both), so a 5-trial rolling
    window can never simultaneously have >=3 non-NaN win-stay AND >=3
    non-NaN lose-switch values if either were NaN'd this way -- confirmed
    directly: an earlier version of this function that did NaN each on the
    other's condition produced an all-empty feature matrix once both were
    required by the same `dropna(features)` call downstream. Requires
    `df_q` to already carry `Violation` (from `add_chose_higher_q`) and
    the base `PhysicalSwitch`/`Outcome_Binary` columns from
    `state_features.build_state_features_df`.
    """
    d = df_q.sort_values(["Animal_Name", "Session_ID", "Trial"]).copy()
    prev_outcome = d.groupby("Session_ID")["Outcome_Binary"].shift(1)
    d["_WinStay"] = ((prev_outcome == 1) & (d["PhysicalSwitch"] == 0)).astype(float)
    d["_LoseSwitch"] = ((prev_outcome == 0) & (d["PhysicalSwitch"] == 1)).astype(float)
    d.loc[prev_outcome.isna(), ["_WinStay", "_LoseSwitch"]] = np.nan

    d["Rolling_WinStay_Rate"] = d.groupby("Session_ID")["_WinStay"].transform(
        lambda x: x.rolling(rolling_window, min_periods=3).mean()
    )
    d["Rolling_LoseSwitch_Rate"] = d.groupby("Session_ID")["_LoseSwitch"].transform(
        lambda x: x.rolling(rolling_window, min_periods=3).mean()
    )
    d["Rolling_Violation_Rate"] = d.groupby("Session_ID")["Violation"].transform(
        lambda x: x.rolling(rolling_window, min_periods=3).mean()
    )
    return d.drop(columns=["_WinStay", "_LoseSwitch"])


def flag_boundary_pinned_fits(fit_df, bounds, tol=1e-3):
    """Reviewer-response addition (RA4_condition_wise_RL.ipynb, R2-5):
    flags each row of a `fit_sticky_qlearning`-style dataframe (columns
    animal/alpha/beta/kappa, one row per animal) whose fitted value sits
    within `tol` of either bound passed to the L-BFGS-B optimizer -- i.e.
    the optimizer was pinned at the edge of the allowed range rather than
    finding an interior optimum. A boundary-pinned value is not a genuine
    estimate of that parameter (it says "the likelihood keeps improving
    as this parameter approaches the edge," not "this is the best-fit
    value") and should not be treated as comparable to an interior fit in
    the same downstream test.

    Found necessary directly: fitting the sticky model separately on
    100-0 data pins alpha at 0.9999 (the upper bound) for 4/5 animals --
    this is the real-data analogue of the parameter-recovery section's
    own finding that alpha is poorly identified at 100-0 (mean absolute
    recovery error 0.382 there vs. ~0.06-0.07 at 90-10/80-20), not an
    independent finding.

    Adds one boolean column per parameter (`{param}_boundary_pinned`)
    plus `any_boundary_pinned`.
    """
    d = fit_df.copy()
    for param in ("alpha", "beta", "kappa"):
        lo, hi = bounds[param]
        d[f"{param}_boundary_pinned"] = (d[param] <= lo + tol) | (d[param] >= hi - tol)
    d["any_boundary_pinned"] = d[[f"{p}_boundary_pinned" for p in ("alpha", "beta", "kappa")]].any(axis=1)
    return d
