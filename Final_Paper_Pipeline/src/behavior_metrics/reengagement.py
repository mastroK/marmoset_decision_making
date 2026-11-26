"""Engagement bouts: Fig 1 panels g (representative session), h (re-engagement
within block) and i (re-engagement across block transitions), plus the text's
bout statistics.

Ported 2026-11-20 from the cells of
_source_archive/by_figure/Fig1/04_LocationBasedShifting.ipynb that drew the
SUBMITTED panels (Kevin: keep the submitted figures): CELL 11 (ITI), CELL 13
REVISED (bouts), the bout-type cell, CELL 16 (panel g), 'Bout_Length_
Distribution.svg' (panel h) and 'Block_Transition_First3_Bouts.svg' (panel i).
Until then this module ported the notebook's later "STATS EXTRACTION" cell,
which used a different bout definition (no minimum bout length, ITI >= 15 s,
end window = last 3 trials). Its numbers did not match the submitted panels
(about 28 bouts per session instead of the legend's 8.8), and the text's
STAT 5-7 came from it while the figure came from these cells. Both the figure
and the text statistics now come from the one definition below.

Bout definition (reproduces the submitted panels exactly on the pipeline data):
  - ITI = the pause before each choice: the time from the previous outcome to
    the outcome of that choice (iti_analysis.pause_before_choice). The first
    and last trial of each session (no value) and trials with ITI > max_iti
    (1000 s) are dropped before bouts are built.
  - A new bout starts when ITI > bout_iti_threshold (15 s, strictly greater)
    or the block differs from the previous kept trial's block.
  - Bouts shorter than min_bout_trials (10) are dropped.
  - Bout type: 'first' for the first kept bout of a session; otherwise
    'block_transition' if its first trial is the first trial of a block, else
    'iti_break'.
  Blocks are identified by BlockCount (the true block index).

Realigned 26 Nov 2026: the ported code used start(t) - start(t-1) as the ITI
of trial t. The task has no start cue, so a pause sits inside the trial whose
choice ends it; that ITI held the pause inside trial t-1, so each bout began on
the second choice after a pause and the first choice was counted as the last
trial of the previous bout.

Corrected 26 Nov 2026 (definition audit): the ported code typed a bout
'block_transition' when its block differed from that of the previous KEPT
trial. When the bout that opened a block was shorter than min_bout_trials and
dropped, the next kept bout started mid-block yet was typed 'block_transition'
(27% of those bouts). It also used the repeating `Block` label.
Panel h uses 'iti_break' bouts and panel i 'block_transition' bouts, each in
sessions with at least min_bouts_per_session of that type (3 for both; the
submitted panel h used 70 sessions with >= 3, which is what reproduces it, not
the >= 2 left in the archived notebook's last run), ranked 1, 2, 3 within the
session. Start accuracy = trials 1-3 of a bout, end accuracy = trial 8 onward
(trial_in_bout >= end_from_trial = 7), each averaged within the session's bout.
"""

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats


def kept_bouts(df, bout_iti_threshold, max_iti, min_bout_trials):
    """Trials of the bouts kept for Fig 1 g-i (see module docstring), with
    columns ITI, Bout_ID (per session), Trial_in_Bout (0-indexed), Bout_Type,
    sorted by session and trial. Also returns the number of bouts before the
    length filter."""
    t = df.sort_values(["Session_ID", "Trial"]).reset_index(drop=True).copy()
    t["Block_Start"] = t["BlockCount"] != t.groupby("Session_ID")["BlockCount"].shift(1)
    from .iti_analysis import pause_before_choice
    t = pause_before_choice(t)
    t = t[t["ITI"] <= max_iti].reset_index(drop=True)
    prev_block = t.groupby("Session_ID")["BlockCount"].shift(1)
    t["Is_Break"] = (t["ITI"] > bout_iti_threshold) | (t["BlockCount"] != prev_block)
    t["Bout_ID"] = t.groupby("Session_ID")["Is_Break"].cumsum()
    t["Trial_in_Bout"] = t.groupby(["Session_ID", "Bout_ID"]).cumcount()
    lengths = t.groupby(["Session_ID", "Bout_ID"])["Trial"].transform("size")
    n_bouts_all = int(t.groupby(["Session_ID", "Bout_ID"]).ngroups)
    k = t[lengths >= min_bout_trials].reset_index(drop=True)

    starts = k[k["Trial_in_Bout"] == 0].copy()
    first_of_session = ~starts["Session_ID"].duplicated()
    starts["Bout_Type"] = np.where(first_of_session, "first",
                                   np.where(starts["Block_Start"].values, "block_transition", "iti_break"))
    k = k.merge(starts[["Session_ID", "Bout_ID", "Bout_Type"]], on=["Session_ID", "Bout_ID"], how="left")
    return k, n_bouts_all


def bouts_per_session(kept):
    """Mean +/- SD number of kept bouts per session, over sessions with at least
    one kept bout -- the legend's "8.8+/-5.0 bouts per session"."""
    counts = kept.groupby("Session_ID")["Bout_ID"].nunique()
    return {"mean": float(counts.mean()), "std": float(counts.std(ddof=1)), "n_sessions": int(len(counts)),
            "definition": "bouts of >= min_bout_trials trials per session, sessions with at least one"}


def representative_session_trace(kept, min_bouts_session, min_bouts_example, example_index, rolling_window):
    """Panel g as submitted (CELL 16): among sessions with >= min_bouts_session
    kept bouts, those with >= min_bouts_example bouts; take the one at
    example_index in Session_ID order. The trace holds that session's KEPT
    trials only, placed end to end (trials in bouts shorter than the minimum are
    not shown). block_change marks a block change from the previous plotted
    trial. Returns (trace, session_id, n_trials_in_session)."""
    n = kept.groupby("Session_ID")["Bout_ID"].nunique()
    multi = n[n >= min_bouts_session]
    good = multi[multi >= min_bouts_example]
    session_id = good.index[example_index] if len(good) > example_index else good.index[0]
    d = kept[kept["Session_ID"] == session_id].sort_values("Trial").reset_index(drop=True).copy()
    d["bout_num"] = d["Bout_ID"]
    d["block_change"] = d["BlockCount"] != d["BlockCount"].shift(1)
    d.loc[0, "block_change"] = False
    d["rolling_accuracy"] = d["Outcome"].rolling(rolling_window, min_periods=1, center=True).mean()
    return d, session_id


def ranked_bouts(kept, bout_type, min_bouts_per_session, bout_ranks):
    """Trials of bouts of `bout_type` in sessions with >= min_bouts_per_session
    such bouts, with bout_rank (1, 2, 3 ... within the session), restricted to
    `bout_ranks`."""
    b = kept[kept["Bout_Type"] == bout_type]
    n = b.groupby("Session_ID")["Bout_ID"].nunique()
    b = b[b["Session_ID"].isin(n[n >= min_bouts_per_session].index)].copy()
    b["bout_rank"] = b.groupby("Session_ID")["Bout_ID"].rank(method="dense").astype(int)
    return b[b["bout_rank"].isin(bout_ranks)].reset_index(drop=True)


def bout_table(ranked, start_window, end_from_trial, criterion_accuracy=None, criterion_window=None):
    """One row per bout: session, animal, rank, length, start accuracy (first
    `start_window` trials), end accuracy (trial_in_bout >= end_from_trial), and
    optionally trials to a rolling-accuracy criterion."""
    rows = []
    for (sid, bid), g in ranked.groupby(["Session_ID", "Bout_ID"], sort=False):
        o = g["Outcome"].values
        row = {"session_id": sid, "animal": g["Animal_Name"].iloc[0], "bout_rank": int(g["bout_rank"].iloc[0]),
               "n_trials": len(g), "start_acc": float(o[:start_window].mean()),
               "end_acc": float(o[end_from_trial:].mean()) if len(o) > end_from_trial else np.nan}
        if criterion_accuracy is not None:
            crit = None
            for i in range(len(o) - criterion_window + 1):
                if o[i:i + criterion_window].mean() >= criterion_accuracy:
                    crit = i + criterion_window
                    break
            row["trials_to_criterion"] = crit
            row["reached_criterion"] = crit is not None
        rows.append(row)
    return pd.DataFrame(rows)


def position_curves(ranked, bin_size, max_trial):
    """Panel h/i line: accuracy pooled over all bouts at each trial-in-bout bin
    (bins of `bin_size` trials, labelled by their first trial), mean and SEM
    over trials, bins up to `max_trial`."""
    d = ranked.copy()
    d["trial_in_bout"] = (d["Trial_in_Bout"] // bin_size) * bin_size
    out = d.groupby(["bout_rank", "trial_in_bout"])["Outcome"].agg(mean="mean", sem="sem", n="count").reset_index()
    return out[out["trial_in_bout"] <= max_trial].reset_index(drop=True)


def start_vs_end(bouts, bout_ranks):
    """Per rank: bar values as submitted (mean +/- SEM over sessions' bouts),
    the paired session-level Wilcoxon, and the paired per-animal Wilcoxon
    (animal means of the session values; the test the submitted text used)."""
    rows = []
    for r in bout_ranks:
        b = bouts[bouts["bout_rank"] == r]
        bb = b.dropna(subset=["start_acc", "end_acc"])
        a = bb.groupby("animal")[["start_acc", "end_acc"]].mean()
        p_s = scipy_stats.wilcoxon(bb["start_acc"], bb["end_acc"]).pvalue if len(bb) >= 3 else np.nan
        p_a = scipy_stats.wilcoxon(a["start_acc"], a["end_acc"]).pvalue if len(a) >= 3 else np.nan
        rows.append({
            "bout_rank": r, "n_bouts": int(len(b)), "n_bouts_with_end": int(len(bb)),
            "n_animals": int(b["animal"].nunique()),
            "start_mean": float(b["start_acc"].mean()), "start_sem": float(scipy_stats.sem(b["start_acc"])),
            "end_mean": float(b["end_acc"].mean()),
            "end_sem": float(scipy_stats.sem(b["end_acc"].dropna())),
            "wilcoxon_p_sessions": float(p_s),
            "animal_start_mean": float(a["start_acc"].mean()), "animal_end_mean": float(a["end_acc"].mean()),
            "wilcoxon_p_animals": float(p_a),
        })
    return pd.DataFrame(rows)


def bout_length_kruskal(bouts, bout_ranks):
    """Kruskal-Wallis test of bout length across ranks (text STAT 6)."""
    groups = [bouts[bouts["bout_rank"] == r]["n_trials"].values for r in bout_ranks]
    h_stat, p_val = scipy_stats.kruskal(*groups)
    return {"bout_ranks": list(bout_ranks), "means": [float(np.mean(g)) for g in groups],
            "medians": [float(np.median(g)) for g in groups],
            "sems": [float(scipy_stats.sem(g)) for g in groups], "n_per_rank": [int(len(g)) for g in groups],
            "h_stat": float(h_stat), "p_value": float(p_val)}


def reengagement_summary(bt_bouts):
    """Fraction of panel i's bouts reaching the rolling criterion, and mean/SEM
    trials to criterion among those that did (text STAT 7)."""
    reached = bt_bouts[bt_bouts["reached_criterion"]]["trials_to_criterion"].astype(float)
    return {"n_bouts_total": int(len(bt_bouts)), "n_animals": int(bt_bouts["animal"].nunique()),
            "frac_reached_criterion": float(bt_bouts["reached_criterion"].mean()),
            "mean_trials_to_criterion": float(reached.mean()),
            "sem_trials_to_criterion": float(scipy_stats.sem(reached))}


def disengagement_accuracy(df, disengagement_iti_threshold):
    """Accuracy of the first choice after a pause longer than
    disengagement_iti_threshold, trial-level and per-animal-vs-chance (Fig 1f /
    STAT 2). The pause is the outcome-to-outcome interval ending with that choice
    (iti_analysis.pause_before_choice; corrected 26 Nov 2026 from start(t) -
    start(t-1), which scored the second choice after the pause). All pauses above
    the threshold are included (no upper limit)."""
    from .iti_analysis import pause_before_choice
    d = pause_before_choice(df).rename(columns={"ITI": "ITI_calc"})

    high_iti = d[d["ITI_calc"] > disengagement_iti_threshold]["Outcome"]
    high_iti_per_animal = d[d["ITI_calc"] > disengagement_iti_threshold].groupby("Animal_Name")["Outcome"].mean()
    _, p_val = scipy_stats.wilcoxon(high_iti_per_animal - 0.5)

    return {
        "n_trials": int(len(high_iti)),
        "n_animals": int(len(high_iti_per_animal)),
        "mean": float(high_iti.mean()),
        "sem": float(scipy_stats.sem(high_iti)),
        "wilcoxon_p_vs_chance_per_animal": float(p_val),
        "animal_mean": float(high_iti_per_animal.mean()),
        "animal_sem": float(high_iti_per_animal.sem()),
        "mean_pause_s": float(d[d["ITI_calc"] > disengagement_iti_threshold]["ITI_calc"].mean()),
    }
