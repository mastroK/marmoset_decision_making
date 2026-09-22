"""Reviewer-response addition (RA7_100_0_vs_80_20_validity.ipynb, comment 3):
bout-termination hazard by behavioral state.

Win-stay/lose-switch is not an independent validation of the state labels
-- it is an outcome-conditioned mean of the same `PhysicalSwitch` column
`Rolling_Switch_Rate` (a state-DEFINING feature) is built from (see
`q_following_model.compute_win_stay_lose_switch` / `wsls.py`). A same-side
choice bout's own termination hazard -- P(switch on the very next trial |
currently L trials into a bout, in state S) -- is genuinely independent:
it is not computed from any rolling window and was never part of any
threshold used to define a state.
"""

import numpy as np
import pandas as pd
from scipy import stats


def add_bout_position(df):
    """Per-trial position within the current run of consecutive same-side
    choices: 0 = first trial of a new bout (this trial is either a
    session's first trial, or immediately follows a `PhysicalSwitch==1`
    trial); increments by 1 for every trial the bout continues. Uses the
    existing `PhysicalSwitch` column -- no new switch logic.
    """
    d = df.sort_values(["Animal_Name", "Session_ID", "Trial"]).copy()
    is_first_of_session = d.groupby("Session_ID").cumcount() == 0
    d["Bout_Start"] = (d["PhysicalSwitch"] == 1) | is_first_of_session
    d["Bout_ID"] = d.groupby("Session_ID")["Bout_Start"].cumsum()
    d["Bout_Position"] = d.groupby(["Session_ID", "Bout_ID"]).cumcount()
    return d


def bout_hazard_by_state(df_with_bout_position, state_col, animal_col, max_bout_length):
    """Discrete hazard P(switch on the NEXT trial | current trial sits at
    `Bout_Position` L, current state = S), aggregated per-animal-then-
    across-animals (this pipeline's standard pseudoreplication-correction
    convention, matching `iti_analysis.iti_by_state`). `df_with_bout_
    position` must already carry `Bout_Position` (from `add_bout_
    position`); trials with no defined next trial (session's last trial)
    are dropped, and only `Bout_Position < max_bout_length` is kept (bout
    lengths beyond that are pooled too sparsely per animal to be useful).
    """
    d = df_with_bout_position.sort_values([animal_col, "Session_ID", "Trial"]).copy()
    d["Next_Switch"] = d.groupby("Session_ID")["PhysicalSwitch"].shift(-1)
    d = d.dropna(subset=["Next_Switch"])
    d = d[d["Bout_Position"] < max_bout_length]

    session_level = (
        d.groupby([animal_col, "Session_ID", state_col, "Bout_Position"])["Next_Switch"]
        .mean().reset_index()
    )
    animal_level = (
        session_level.groupby([animal_col, state_col, "Bout_Position"])["Next_Switch"]
        .mean().reset_index()
    )
    summary = animal_level.groupby([state_col, "Bout_Position"])["Next_Switch"].agg(
        hazard_mean="mean",
        hazard_sem=lambda x: x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan,
        n_animals="count",
    ).reset_index()
    return {"session_level": session_level, "animal_level": animal_level, "summary": summary}


def compare_hazard_across_states(animal_level, state_col, animal_col, bout_positions, states):
    """Per representative `Bout_Position` L, paired Wilcoxon signed-rank
    comparison of hazard between every pair of `states`, across animals
    (matching this pipeline's small-n paired-test convention,
    `iti_analysis.iti_by_state`'s own post-win-vs-post-loss test).
    """
    rows = []
    for L in bout_positions:
        d_l = animal_level[animal_level["Bout_Position"] == L]
        piv = d_l.pivot(index=animal_col, columns=state_col, values="Next_Switch")
        for i, s1 in enumerate(states):
            for s2 in states[i + 1:]:
                if s1 not in piv.columns or s2 not in piv.columns:
                    continue
                sub = piv[[s1, s2]].dropna()
                if len(sub) > 1:
                    stat, p = stats.wilcoxon(sub[s1], sub[s2])
                else:
                    stat, p = np.nan, np.nan
                rows.append({
                    "bout_position": L, "state_a": s1, "state_b": s2,
                    "mean_a": float(sub[s1].mean()) if len(sub) else np.nan,
                    "mean_b": float(sub[s2].mean()) if len(sub) else np.nan,
                    "n_animals": int(len(sub)),
                    "wilcoxon_stat": float(stat) if pd.notna(stat) else None,
                    "wilcoxon_p": float(p) if pd.notna(p) else None,
                })
    return pd.DataFrame(rows)
