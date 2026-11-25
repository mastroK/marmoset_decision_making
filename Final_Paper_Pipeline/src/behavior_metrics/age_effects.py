"""RA6 -- age-effects analysis (new, not tied to a specific reviewer comment
ID): does 80-20 task behavior change with age, at the trial level and the
state level, both across the 5 animals and within an individual animal's
own testing history.

Age comes from real animal-facility birth dates (config.yaml's
ra6.birth_dates -- not derivable from any file already in this pipeline),
joined onto each trial's own session Date. Within-animal age bins are
TERCILES of that animal's own session-level age range (not a shared
absolute cutoff across animals, and not given life-stage names) -- the 5
animals cover very different absolute age ranges and per-animal spans, so
"Early/Middle/Late" always means "earlier vs. later in this animal's own
recorded history," reported as age-in-years, not a claimed developmental
stage.
"""

import numpy as np
import pandas as pd
from scipy import stats


def add_age_years(df, birth_dates, date_col="Date", animal_col="Animal_Name"):
    """Add `Age_Years` (float, session Date minus that animal's birth date,
    /365.25). `birth_dates` is {animal_name: "YYYY-MM-DD"}.
    """
    d = df.copy()
    dob = pd.to_datetime(pd.Series(birth_dates))
    session_date = pd.to_datetime(d[date_col])
    d["Age_Years"] = (session_date - d[animal_col].map(dob)).dt.days / 365.25
    return d


def add_iti(df, session_col="Session_ID", trial_col="Trial", start_time_col="AbsoluteTrialStartTime"):
    """Add `ITI_sec`: the trial-start-to-trial-start interval (seconds)
    within a session, i.e. `start_time_col`'s consecutive difference (ms
    -> s), NaN for each session's first trial (no preceding trial).

    Disclosed limitation: `ReactionTime`/`EndTimes`/`StartTimes` are all
    100%% unpopulated in this snapshot, so there is no way to separate a
    trial's own response/reward-delivery duration from the true dead-time
    gap before the next trial -- this is the START-TO-START interval,
    which conflates the two, not a purified dead-time ITI. Rows with a
    non-positive `ITI_sec` (timestamp anomalies, not real gaps) are kept
    in the column but flagged via `ITI_valid` rather than silently
    dropped; callers computing summary stats should filter on it.
    """
    d = df.sort_values([session_col, trial_col]).copy()
    d["ITI_sec"] = d.groupby(session_col, observed=True)[start_time_col].diff() / 1000.0
    d["ITI_valid"] = d["ITI_sec"] > 0
    return d


def session_level_summary(df, session_col="Session_ID", animal_col="Animal_Name",
                           age_col="Age_Years", high_prob_col="High_Prob",
                           switch_col="PhysicalSwitch", iti_col="ITI_sec", iti_valid_col="ITI_valid",
                           start_time_col="AbsoluteTrialStartTime"):
    """One row per session: Animal_Name, Age_Years (mean -- effectively
    constant within a session, taking the mean just to collapse safely),
    N_Trials, P_High_Prob, Switch_Rate, Median_ITI_sec (over `ITI_valid`
    rows only), Session_Duration_sec (last - first `start_time_col`, ms
    -> s; a courser session-length measure than ITI, unaffected by the
    ITI-validity filter).
    """
    def _median_iti(g):
        valid = g.loc[g[iti_valid_col], iti_col]
        return float(valid.median()) if len(valid) else np.nan

    agg = df.groupby(session_col, observed=True).apply(
        lambda g: pd.Series({
            animal_col: g[animal_col].iloc[0],
            age_col: g[age_col].mean(),
            "N_Trials": len(g),
            "P_High_Prob": g[high_prob_col].mean(),
            "Switch_Rate": g[switch_col].mean(),
            "Median_ITI_sec": _median_iti(g),
            "N_ITI_Invalid": int((~g[iti_valid_col]).sum()) - 1,  # -1: the session's own first-trial NaN isn't an anomaly
            "Session_Duration_sec": (g[start_time_col].max() - g[start_time_col].min()) / 1000.0,
        }),
        include_groups=False,
    ).reset_index()
    return agg


def add_bandit_metrics(session_df, df, session_col="Session_ID"):
    """Merge 4 more traditional per-session bandit-task metrics onto
    `session_df` (from `session_level_summary`): Win_Stay/Lose_Shift
    (`wsls.win_stay_lose_shift_by_session` -- already exists for Fig 2,
    reused unchanged here, not recomputed), Reward_Rate (mean
    Outcome_Binary -- the raw empirical reward rate, distinct from
    P_High_Prob's behavioral-optimality measure since the 80-20
    contingency is itself probabilistic), and Choice_Entropy_Bits (Shannon
    entropy of P(choose right), 0 = deterministic, 1 = maximally
    unpredictable -- same formula as
    `state_taxonomy_v7._binary_entropy_bits`, reimplemented locally since
    that one is a module-private helper).
    """
    from src.behavior_metrics import wsls

    wsls_df = wsls.win_stay_lose_shift_by_session(df).rename(
        columns={"session_id": session_col, "win_stay": "Win_Stay", "lose_shift": "Lose_Shift"}
    )
    merged = session_df.merge(wsls_df[[session_col, "Win_Stay", "Lose_Shift"]], on=session_col, how="left")

    def _entropy_bits(p):
        if pd.isna(p) or p <= 0.0 or p >= 1.0:
            return 0.0
        return float(-p * np.log2(p) - (1.0 - p) * np.log2(1.0 - p))

    extra = df.groupby(session_col, observed=True).agg(
        Reward_Rate=("Outcome_Binary", "mean"), _P_Right=("Choice_Binary", "mean"),
    ).reset_index()
    extra["Choice_Entropy_Bits"] = extra["_P_Right"].apply(_entropy_bits)
    merged = merged.merge(
        extra[[session_col, "Reward_Rate", "Choice_Entropy_Bits"]], on=session_col, how="left"
    )
    return merged


def assign_epochs(session_df, gap_days=30, animal_col="Animal_Name", age_col="Age_Years",
                  session_col="Session_ID", condition_col="prob_Condition"):
    """Split each animal's sessions into discrete testing EPOCHS: a new
    epoch starts whenever the gap to the previous session (by age, i.e.
    date) exceeds `gap_days`. In this dataset the between-epoch gaps are
    94-927 days while within-epoch gaps are days, so the split is
    insensitive to the exact threshold. Returns (session_df with an
    integer `Epoch` column numbered 1..k per animal, epoch_summary_df with
    per-epoch n_sessions / age range / condition mix)."""
    d = session_df.sort_values([animal_col, age_col]).copy()
    gap_years = gap_days / 365.25
    d["Epoch"] = (
        d.groupby(animal_col, observed=True)[age_col]
        .transform(lambda a: (a.diff().fillna(0.0) > gap_years).cumsum() + 1)
        .astype(int)
    )
    summary = d.groupby([animal_col, "Epoch"], observed=True).agg(
        n_sessions=(session_col, "nunique"), age_min=(age_col, "min"), age_max=(age_col, "max"),
        age_mean=(age_col, "mean"),
    ).reset_index()
    if condition_col in d.columns:
        mix = pd.crosstab([d[animal_col], d["Epoch"]], d[condition_col], normalize="index").round(3)
        mix.columns = [f"p_{c}" for c in mix.columns]
        summary = summary.merge(mix.reset_index(), on=[animal_col, "Epoch"], how="left")
    return d, summary


def session_level_state_occupancy(df, states, session_col="Session_ID", state_col="Behavioral_State"):
    """Per-session proportion of trials in each state in `states`, wide
    format (one row per session, one column per state) -- same
    denominator convention as `state_taxonomy_v7.state_occupancy_by_animal`
    (proportion of trials restricted to `states`, not all trials), just
    grouped by session instead of animal, and returned as a 0-1
    proportion (not the *_by_animal percent-scale convention) for direct
    use as a PCA feature.
    """
    d = df[df[state_col].isin(states)].copy()
    counts = d.groupby([session_col, state_col], observed=True).size().unstack(state_col, fill_value=0)
    counts = counts.reindex(columns=states, fill_value=0)
    prop = counts.div(counts.sum(axis=1), axis=0)
    return prop.reset_index()


def assign_age_terciles(df, labels, session_col="Session_ID", animal_col="Animal_Name",
                         age_col="Age_Years"):
    """Split each animal's OWN sessions into `len(labels)` nearly-equal-count
    bins by session-level age rank (np.array_split -- deterministic, no
    qcut edge-collision risk). Returns (df_with_Age_Bin, bin_summary_df).

    `df_with_Age_Bin` is `df` with a new categorical `Age_Bin` column
    (ordered, matching `labels`), broadcast from the session level.
    `bin_summary_df`: Animal_Name, Age_Bin, n_sessions, age_min, age_max,
    age_mean -- for manifest reporting (real bin edges, not just labels).
    """
    session_age = (
        df.groupby([animal_col, session_col], observed=True)[age_col].mean().reset_index()
    )
    bin_rows = []
    session_to_bin = {}
    for animal, g in session_age.groupby(animal_col, observed=True):
        g_sorted = g.sort_values(age_col)
        splits = np.array_split(g_sorted[session_col].to_numpy(), len(labels))
        splits_age = np.array_split(g_sorted[age_col].to_numpy(), len(labels))
        for label, sessions_in_bin, ages_in_bin in zip(labels, splits, splits_age):
            for s in sessions_in_bin:
                session_to_bin[s] = label
            bin_rows.append({
                animal_col: animal, "Age_Bin": label,
                "n_sessions": int(len(sessions_in_bin)),
                "age_min": float(ages_in_bin.min()) if len(ages_in_bin) else np.nan,
                "age_max": float(ages_in_bin.max()) if len(ages_in_bin) else np.nan,
                "age_mean": float(ages_in_bin.mean()) if len(ages_in_bin) else np.nan,
            })

    d = df.copy()
    d["Age_Bin"] = pd.Categorical(
        d[session_col].map(session_to_bin), categories=list(labels), ordered=True
    )
    bin_summary_df = pd.DataFrame(bin_rows)
    return d, bin_summary_df


def age_coverage_by_animal(session_df, animal_col="Animal_Name", age_col="Age_Years"):
    """One row per animal: age_min/age_max/n_sessions of its OWN tested
    window. This is the honest denominator for any cohort-wide non-linear
    age claim -- the 5 animals' windows form a staircase (each overlapping
    only its neighbors) rather than all spanning the full range, so a
    curve shape at either end of the pooled age axis is really just
    "what that one animal happens to do," not evidence of a cohort-level
    pattern. Feeds `plotting.plot_age_coverage` and the manifest directly.
    """
    g = session_df.groupby(animal_col, observed=True)[age_col]
    out = g.agg(age_min="min", age_max="max", n_sessions="count").reset_index()
    return out.sort_values("age_min").reset_index(drop=True)


def flag_point_outside_ci(param_df, params, animal_col="Animal_Name", age_bin_col="Age_Bin"):
    """Diagnostic: rows of `param_df` (from `qlearning_beta_by_age_bin`)
    where a param's own point estimate falls outside its bootstrap
    [ci95_low, ci95_high] -- a real fit-instability signal (the point
    landing in a different local optimum than most bootstrap replicates,
    same phenomenon as RA1's Zazu B1 degenerate fit), not a data-entry
    error. Disclosed rather than silently clipped away by the plot.
    """
    rows = []
    for param in params:
        lo, hi = f"{param}_ci95_low", f"{param}_ci95_high"
        outside = param_df[(param_df[param] < param_df[lo]) | (param_df[param] > param_df[hi])]
        for row in outside.itertuples():
            rows.append({
                animal_col: getattr(row, animal_col), age_bin_col: getattr(row, age_bin_col),
                "param": param, "point": getattr(row, param),
                "ci95_low": getattr(row, lo), "ci95_high": getattr(row, hi),
            })
    return pd.DataFrame(rows)


def param_trend_by_age_bin(param_df, param, animal_col="Animal_Name", age_x_col="age_mean", min_bins=3):
    """Per-animal linear trend of a Q-learning param (alpha/beta/kappa)
    across that animal's own age-tercile points (`param_df` from
    `qlearning_beta_by_age_bin`, one row per (animal, age_bin)). Animals
    with fewer than `min_bins` bins get NaN slope/r/p (flagged via
    `n_bins`, not silently dropped).
    """
    rows = []
    for animal, g in param_df.groupby(animal_col, observed=True):
        g_sorted = g.sort_values(age_x_col)
        if len(g_sorted) < min_bins:
            rows.append({animal_col: animal, "n_bins": len(g_sorted), "slope": np.nan, "r": np.nan, "p": np.nan})
            continue
        res = stats.linregress(g_sorted[age_x_col], g_sorted[param])
        rows.append({
            animal_col: animal, "n_bins": len(g_sorted),
            "slope": float(res.slope), "r": float(res.rvalue), "p": float(res.pvalue),
        })
    return pd.DataFrame(rows)


def qlearning_beta_by_age_bin(df, x0, bounds, animal_col="Animal_Name", age_bin_col="Age_Bin",
                               n_bootstrap=30, n_restarts_per_boot=2, seed=42):
    """Fit the sticky Q-learning model (`q_following_model.fit_sticky_qlearning`)
    separately for each (animal, age_bin) subset, with a session-level
    bootstrap CI (`bootstrap_sticky_qlearning_ci`) per subset. Returns a
    DataFrame with one row per (animal, age_bin): alpha/beta/kappa point
    estimates, {param}_ci95_low/high, n_sessions, n_trials.

    Imports `q_following_model` locally to avoid a module-level circular
    import (that module does not import this one, but keeping the
    dependency direction explicit here).
    """
    from src.behavior_metrics import q_following_model as qmodel

    rows = []
    for (animal, age_bin), g in df.groupby([animal_col, age_bin_col], observed=True):
        if g[age_bin_col].isna().all() or len(g) == 0:
            continue
        point_df = qmodel.fit_sticky_qlearning(g, x0, bounds)
        if point_df.empty:
            continue
        point_row = point_df.iloc[0]
        ci_df = qmodel.bootstrap_sticky_qlearning_ci(
            g, x0, bounds, point_df, n_bootstrap=n_bootstrap,
            n_restarts_per_boot=n_restarts_per_boot, seed=seed,
        )
        ci_row = ci_df.iloc[0]
        rows.append({
            animal_col: animal, age_bin_col: age_bin,
            "n_sessions": g["Session_ID"].nunique(), "n_trials": int(len(g)),
            "alpha": float(point_row["alpha"]), "beta": float(point_row["beta"]),
            "kappa": float(point_row["kappa"]),
            "alpha_ci95_low": float(ci_row["alpha_ci95_low"]), "alpha_ci95_high": float(ci_row["alpha_ci95_high"]),
            "beta_ci95_low": float(ci_row["beta_ci95_low"]), "beta_ci95_high": float(ci_row["beta_ci95_high"]),
            "kappa_ci95_low": float(ci_row["kappa_ci95_low"]), "kappa_ci95_high": float(ci_row["kappa_ci95_high"]),
        })
    return pd.DataFrame(rows)


def state_occupancy_by_age_bin(df, states, bin_summary_df, animal_col="Animal_Name",
                                age_bin_col="Age_Bin", state_col="Behavioral_State"):
    """Per (animal, age_bin) occupancy proportion for each state in
    `states` (same denominator convention as
    `state_taxonomy_v7.state_occupancy_by_animal`, called once per bin
    subset). Long-format: Animal_Name, Age_Bin, Behavioral_State,
    Proportion, plus that bin's own age_mean joined from `bin_summary_df`
    for plotting against real age rather than a bare bin label.
    """
    from src.behavior_metrics import state_taxonomy_v7 as sx7

    rows = []
    for age_bin, g in df.groupby(age_bin_col, observed=True):
        if g[state_col].isna().all():
            continue
        pct = sx7.state_occupancy_by_animal(g, states)
        long = pct.reset_index().melt(id_vars=animal_col, var_name=state_col, value_name="Proportion")
        long[age_bin_col] = age_bin
        rows.append(long)
    long_df = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if not long_df.empty:
        long_df = long_df.merge(
            bin_summary_df[[animal_col, age_bin_col, "age_mean"]], on=[animal_col, age_bin_col], how="left",
        )
    return long_df


def episode_length_by_age_bin(episodes_df, bin_summary_df, session_to_bin_map, animal_col="Animal_Name",
                               age_bin_col="Age_Bin", session_col="Session_ID", state_col="state"):
    """Attach `Age_Bin` to an existing episode-level dataframe (from
    `state_taxonomy_v7.episode_run_lengths`, which has no age concept) via
    a {Session_ID: Age_Bin} map, then summarize episode length per
    (animal, age_bin, state) with `episode_length_summary`.
    """
    from src.behavior_metrics import state_taxonomy_v7 as sx7

    d = episodes_df.copy()
    d[age_bin_col] = d[session_col].map(session_to_bin_map)
    d = d.dropna(subset=[age_bin_col])

    summaries = []
    for age_bin, g in d.groupby(age_bin_col, observed=True):
        s = sx7.episode_length_summary(g, state_col=state_col, by_animal_col=animal_col)
        s[age_bin_col] = age_bin
        summaries.append(s)
    summary_df = pd.concat(summaries, ignore_index=True) if summaries else pd.DataFrame()
    if not summary_df.empty:
        summary_df = summary_df.merge(
            bin_summary_df[[animal_col, age_bin_col, "age_mean"]], on=[animal_col, age_bin_col], how="left",
        )
    return summary_df


# ---------------------------------------------------------------------------
# Adolescent-vs-adult addition (user request, 2026-09-22): unlike
# `assign_age_terciles` above (per-animal RELATIVE bins, always
# `len(labels)` nearly-equal-count groups regardless of absolute age),
# this uses one ABSOLUTE age cutoff shared across animals -- the maturity
# boundary is a real, fixed point in a marmoset's life, not something
# that should shift depending on which years of an individual animal
# happen to have been tested. Only meaningful for animals with sessions
# on both sides of the cutoff: per `age_coverage_by_animal`, that is
# Knuckles (1.17-4.22yr) and Sonic (1.23-4.22yr) only -- Sunflower/Zazu/
# Fiona were never tested before age 2, so they cannot contribute an
# "Adolescent" bin at all. Knuckles and Sonic share an identical recorded
# birth date (2022-06-09, adjacent facility IDs) -- almost certainly
# littermates -- so this is reported as two separate within-animal
# comparisons, never pooled into one n=2 "adolescent cohort" claim.
# ---------------------------------------------------------------------------

def assign_life_stage_bin(df, maturity_age_years=2.0, session_col="Session_ID", animal_col="Animal_Name",
                           age_col="Age_Years"):
    """Split sessions into 'Adolescent' (age < `maturity_age_years`) vs
    'Adult' (age >= `maturity_age_years`), an ABSOLUTE cutoff shared
    across animals -- not per-animal terciles. No upper bound on 'Adult':
    a fixed upper cutoff (e.g. 8yr) has no basis in marmoset biology
    (captive lifespan runs well past that) and would arbitrarily exclude
    an older animal's own later sessions from 'Adult' rather than
    including them, so every session at or above the maturity cutoff
    counts as Adult regardless of how old.

    Returns (df_with_Life_Stage, bin_summary_df) -- same shape/convention
    as `assign_age_terciles`.
    """
    d = df.copy()
    d["Life_Stage"] = pd.Categorical(
        np.where(d[age_col] < maturity_age_years, "Adolescent", "Adult"),
        categories=["Adolescent", "Adult"], ordered=True,
    )
    bin_summary_df = (
        d.groupby([animal_col, "Life_Stage"], observed=True)
        .agg(n_sessions=(session_col, "nunique"), age_min=(age_col, "min"), age_max=(age_col, "max"),
             age_mean=(age_col, "mean"))
        .reset_index()
    )
    return d, bin_summary_df
