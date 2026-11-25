"""Reviewer-response addition (RA7_100_0_vs_80_20_validity.ipynb, comment 2):
a task-statistics null for Fig 8's 80-20 vs. 100-0 state-occupancy shift.

State-occupancy thresholds were fit on 80-20 and reused unchanged on 100-0
(see `state_classifier.py`'s module docstring / `REVIEWER_AUDIT.md` Audit
1d) -- so part of the observed occupancy shift between conditions could in
principle be the classifier reacting to 100-0's different trial statistics
alone, with no real change in strategy. This module builds the
corresponding null: for each animal, replay BOTH conditions' own real
trial-by-trial reward schedule through that animal's SINGLE, FIXED
80-20-fitted (alpha, beta, kappa) (`parameter_recovery.simulate_agent_on_
schedule`), reclassify each synthetic realization with the unmodified
`classify_state_v7`, and compare the resulting null occupancy shift to the
real observed one.
"""

import functools

import numpy as np
import pandas as pd

from . import state_classifier
from .parameter_recovery import simulate_agent_on_schedule


def build_null_condition_df(df_cond_animal, alpha, beta, kappa, rolling_window, seed):
    """One synthetic realization of `df_cond_animal` (one animal's one
    real, already-fully-featured condition dataframe -- `state_features.
    build_state_features_df`'s output for 80-20, `cross_condition.build_
    100_0_features_df`'s for 100-0 -- sorted by its own Session_ID/Trial).
    Structural columns (BlockCount, Block_Transition, Trials_Since_
    Transition, High_Prob_Is_Right, Expected_PRight, Session_ID grouping)
    are copied unchanged; Choice_Binary/Outcome_Binary are resampled from
    `alpha`/`beta`/`kappa` held FIXED via `simulate_agent_on_schedule`, and
    every column downstream of choice/outcome is recomputed with the exact
    same rolling-window logic `build_state_features_df`/`build_100_0_
    features_df` use.
    """
    d = df_cond_animal.copy()
    high_prob_value = d["Expected_PRight"].max()
    low_prob_value = d["Expected_PRight"].min()

    choices, rewards = simulate_agent_on_schedule(
        alpha, beta, kappa, d["High_Prob_Is_Right"].values, high_prob_value, low_prob_value, seed,
    )
    d["Choice_Binary"] = choices
    d["Outcome_Binary"] = rewards
    d["PhysicalSwitch"] = d.groupby("Session_ID")["Choice_Binary"].diff().fillna(0).abs().astype(int)
    d["Rolling_Accuracy"] = (
        d.groupby("Session_ID")["Outcome_Binary"]
        .transform(lambda x: x.rolling(window=rolling_window, min_periods=3).mean())
    )
    d["Rolling_PRight"] = (
        d.groupby("Session_ID")["Choice_Binary"]
        .transform(lambda x: x.rolling(window=rolling_window, min_periods=3).mean())
    )
    d["Rolling_Switch_Rate"] = (
        d.groupby("Session_ID")["PhysicalSwitch"]
        .transform(lambda x: x.rolling(window=rolling_window, min_periods=3).mean())
    )
    d["Choice_Deviation"] = (d["Rolling_PRight"] - d["Expected_PRight"]).abs()
    return d


def classify_null_df(d, adaptation_window, fast_accuracy_threshold, classify_config):
    """Runs the real, unmodified `state_classifier.classify_state_v7`
    pipeline (block-level Adaptation labeling, then the Directed/Random
    Exploration + Bias + Exploit branch logic) on a synthetic realization
    from `build_null_condition_df`."""
    block_labels = state_classifier.label_block_adaptation_speed(d, adaptation_window, fast_accuracy_threshold)
    adaptation_labels = state_classifier.compute_adaptation_labels(
        d, adaptation_window, fast_accuracy_threshold, block_labels=block_labels
    )
    classify = functools.partial(
        state_classifier.classify_state_v7, adaptation_labels=adaptation_labels, config=classify_config
    )
    d["Behavioral_State"] = d.apply(classify, axis=1)
    return d


def simulate_null_occupancy(df_80, df_100, fitted_params_by_animal, rolling_window,
                             adaptation_window, fast_accuracy_threshold, classify_config,
                             states, n_sims, seed):
    """For each animal, replay BOTH conditions' real trial-by-trial
    schedule `n_sims` times through that animal's own 80-20-fitted
    (alpha, beta, kappa) held fixed, classify each synthetic realization,
    and return long-format per-(animal, condition, sim, state) occupancy
    fractions (fraction of that realization's trials labeled each state).
    """
    rows = []
    for animal, params in fitted_params_by_animal.items():
        alpha, beta, kappa = params["alpha"], params["beta"], params["kappa"]
        for label, df_cond in (("80-20", df_80), ("100-0", df_100)):
            d_animal = df_cond[df_cond["Animal_Name"] == animal].sort_values(["Session_ID", "Trial"])
            if d_animal.empty:
                continue
            for sim in range(n_sims):
                d_sim = build_null_condition_df(d_animal, alpha, beta, kappa, rolling_window, seed=seed + sim)
                d_sim = classify_null_df(d_sim, adaptation_window, fast_accuracy_threshold, classify_config)
                counts = d_sim["Behavioral_State"].value_counts(normalize=True)
                for state in states:
                    rows.append({
                        "animal": animal, "condition": label, "sim": sim,
                        "state": state, "occupancy": float(counts.get(state, 0.0)),
                    })
    return pd.DataFrame(rows)


def per_sim_state_shifts(null_occ_df):
    """The null (100-0 minus 80-20) occupancy shift for each (sim, state)
    -- one row per simulated realization, averaged across animals first
    (matching this pipeline's per-animal-then-pooled convention). This is
    the actual null DISTRIBUTION (e.g. `n_sims` draws per state), not just
    its mean/std -- used both by `null_shift_test`'s p-value calculation
    and by the CDF plot, which shows the distribution's full shape rather
    than collapsing it to a mean+SEM (the shift is not always symmetric).
    """
    pivot = null_occ_df.pivot_table(index=["animal", "sim", "state"], columns="condition", values="occupancy")
    pivot = pivot.reset_index()
    pivot["shift"] = pivot["100-0"] - pivot["80-20"]
    return pivot.groupby(["sim", "state"])["shift"].mean().reset_index()


def null_shift_test(null_occ_df, observed_shift_by_state, states):
    """Empirical p-value per state: fraction of null sims whose
    simulated (100-0 minus 80-20) occupancy shift -- averaged across
    animals, matching this pipeline's per-animal-then-pooled convention --
    is at least as extreme as the real observed shift (`observed_shift_
    by_state[state]`, computed from Fig 8's own real classified data).

    `p_empirical` compares magnitudes (|null| >= |observed|): it asks whether
    the real shift is LARGER than the null's, so a real shift smaller than,
    or opposite to, a large null shift is never flagged. `p_two_sided`
    (added 2026-10-23) = 2 * min(P(null <= observed), P(null >= observed))
    asks whether the real shift DIFFERS from the null's in either direction.
    """
    per_sim_state = per_sim_state_shifts(null_occ_df)

    rows = []
    for state in states:
        null_shifts = per_sim_state.loc[per_sim_state["state"] == state, "shift"].values
        observed_shift = observed_shift_by_state.get(state, np.nan)
        if len(null_shifts) and pd.notna(observed_shift):
            p = float(np.mean(np.abs(null_shifts) >= abs(observed_shift)))
            p2 = float(min(1.0, 2 * min(np.mean(null_shifts <= observed_shift), np.mean(null_shifts >= observed_shift))))
        else:
            p = p2 = np.nan
        rows.append({
            "state": state,
            "observed_shift": observed_shift,
            "null_mean_shift": float(null_shifts.mean()) if len(null_shifts) else np.nan,
            "null_std_shift": float(null_shifts.std()) if len(null_shifts) else np.nan,
            "n_null_sims": int(len(null_shifts)),
            "p_empirical": p,
            "p_two_sided": p2,
        })
    return pd.DataFrame(rows)


def rolling_window_straddle_stats(df, rolling_window):
    """Two distinct disclosures about how much data a `rolling_window`-trial
    rolling window costs, computed on real (not simulated) data:
      - `pct_in_adaptation_window`: fraction of trials with
        `Trials_Since_Transition < rolling_window` (matches
        `label_block_adaptation_speed`'s own Adaptation-window condition,
        though the ACTUAL Adapting-labeled fraction is slightly smaller --
        see module caller -- since a session's opening block is not
        eligible for an Adaptation label).
      - `pct_rolling_window_straddles_transition`: fraction of trials whose
        OWN trailing rolling window (size `rolling_window`, ending at that
        trial) spans a genuine block boundary, i.e. reaches back into the
        PRECEDING block -- true whenever `Trials_Since_Transition <
        rolling_window - 1` (a window ending at Trials_Since_Transition=k
        covers k-`rolling_window`+1 .. k; that only stays inside the
        current block once k >= rolling_window - 1).
    """
    d = df
    in_adaptation = d["Trials_Since_Transition"] < rolling_window
    straddles = d["Trials_Since_Transition"] < (rolling_window - 1)
    return {
        "n_trials": int(len(d)),
        "pct_in_adaptation_window": float(in_adaptation.mean() * 100),
        "pct_rolling_window_straddles_transition": float(straddles.mean() * 100),
    }
