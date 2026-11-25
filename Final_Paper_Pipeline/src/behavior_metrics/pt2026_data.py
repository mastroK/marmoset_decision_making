"""PT2026 wild-type mouse cohort (the lab's own mice; entered the paper by author
decision 2026-11-19, Figure 9 and the supplementary figure on reinforcement-learning
parameters by reward schedule).

Source files (read only; paths in config.yaml `fig9.pt2026`). Since 2026-11-24 these are the frozen snapshot
in _source_archive/data_snapshots/mouse_this_study/ (wild-type mice, trials before the crossover date), written
by tools/make_mouse_this_study_snapshot.py from the lab export; filter 1 below is then already satisfied:
  <data_dir>/mouse_this_study_trials.csv          one row per trial
  <data_dir>/mouse_this_study_session_record.csv  one row per session (task settings)

Rows kept, in the order the filters are applied:
  1. The trial file is read in chunks (`read_chunksize`) and, inside each chunk,
     only rows with Genotype == `genotype` ("WT") are kept; of those, every row
     whose Date is on or after `crossover_start_date` (2026-10-26; ISO date
     strings compared as text) is discarded before the chunk is concatenated.
     The pre-registered crossover phase is therefore never loaded into memory
     beyond the chunk being filtered, never enters any data frame returned here,
     and is never analysed (only the number of discarded rows is reported).
     PV-Cre, SST-Cre and ChR2 x SST-Cre mice are removed by the genotype filter.
  2. Sessions whose session-record block setting is not exactly
     `block_range` (Block Range Min 10, Block Range Max 30 trials) are dropped
     (6 sessions in the 6 Nov 2026 export).
  3. Checks (assertions): no laser stimulation (laser_stim == 0 on every kept
     row) and only `sex` ("male") mice remain (18 mice).
  4. Phases: each mouse's sessions are ordered by date and split into runs of a
     constant reward schedule. Run 1 = "baseline" (80-20, 3-27 Sep 2026), run 2 =
     "switch" (90-10 for 9 mice, 70-30 for the other 9; 28 Sep-9 Oct), run 3 =
     "return" (80-20 again, 12-23 Oct). Exactly three runs per mouse are
     required (asserted), with the schedules above.

Trials are mapped onto the marmoset raw schema with
`fig9_cross_species.map_mouse_trials` (Decision 1 = right port, Target = high-
probability side, blocks = runs of a constant high side) and their features are
built by `state_features.build_state_features_df` (via
`fig9_cross_species.build_features`), exactly as for the published (Beron) mice.
The selection reproduces the SfN-poster scripts it replaces
(analyses/poster_sfn_2026/section2_predictability_species/compute_pt2026.py).
"""

import os

import pandas as pd

from . import fig9_cross_species as f9

PHASE_OF_RUN = {1: "baseline", 2: "switch", 3: "return"}
TRIAL_COLS = ["Trial", "Decision", "Reward", "Target", "Condition", "Mouse", "Session ID", "Genotype", "Date",
              "Switch", "Sex", "Start_Age", "laser_stim"]


def pt_config(config):
    """The `fig9.pt2026` block with its data paths resolved (relative paths are
    relative to Final_Paper_Pipeline/, like `fig9.cross_species_dir`)."""
    c = dict(config["fig9"]["pt2026"])
    root = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    d = c["data_dir"] if os.path.isabs(c["data_dir"]) else os.path.normpath(os.path.join(root, c["data_dir"]))
    c["trials_path"] = os.path.join(d, c["trials_file"])
    c["session_record_path"] = os.path.join(d, c["session_record_file"])
    return c


def load_pt2026_trials(config):
    """Rows kept as described in the module docstring. Returns (trials, sessions,
    qc): `trials` has the source columns plus `phase`; `sessions` one row per kept
    session (Mouse, Session ID, date, cond, run, phase)."""
    c = pt_config(config)
    cross = str(c["crossover_start_date"])
    parts, n_cross, n_rows_read, n_rows_wt = [], 0, 0, 0
    for ch in pd.read_csv(c["trials_path"], usecols=TRIAL_COLS, chunksize=int(c["read_chunksize"]), low_memory=False):
        n_rows_read += len(ch)
        ch = ch[ch["Genotype"] == c["genotype"]]
        n_rows_wt += len(ch)
        late = ch["Date"] >= cross
        n_cross += int(late.sum())
        parts.append(ch[~late])
    pt = pd.concat(parts, ignore_index=True)
    del parts
    assert (pt["Date"] < cross).all()
    rec = pd.read_csv(c["session_record_path"])
    lo, hi = c["block_range"]
    bad = set(rec.loc[~((rec["Block Range Min"] == lo) & (rec["Block Range Max"] == hi)), "Session ID"])
    bad_here = sorted(set(pt["Session ID"]) & bad)
    pt = pt[~pt["Session ID"].isin(bad)]
    assert pt["laser_stim"].max() == 0 and set(pt["Sex"]) == {c["sex"]}
    sess = (pt.groupby(["Mouse", "Session ID"]).agg(date=("Date", "first"), cond=("Condition", "first"))
            .reset_index().sort_values(["Mouse", "date"]))
    sess["run"] = sess.groupby("Mouse")["cond"].transform(lambda x: (x != x.shift()).cumsum())
    assert sess["run"].max() == 3 and (sess.groupby("Mouse")["run"].max() == 3).all(), sess["run"].max()
    sess["phase"] = sess["run"].map(PHASE_OF_RUN)
    chk = sess.groupby("phase").agg(conds=("cond", lambda x: sorted(set(x))), first=("date", "min"),
                                    last=("date", "max"), n=("Session ID", "size"))
    base_c = c["baseline_schedule"]
    assert chk.loc["baseline", "conds"] == [base_c] and chk.loc["return", "conds"] == [base_c]
    assert set(chk.loc["switch", "conds"]) == set(c["switch_schedules"])
    pt = pt.merge(sess[["Session ID", "phase"]], on="Session ID")
    arm = sess[sess["phase"] == "switch"].groupby("Mouse")["cond"].first()
    qc = {"source_files": {"trials": c["trials_path"], "session_record": c["session_record_path"]},
          "n_rows_read": int(n_rows_read), "n_rows_genotype_kept": int(n_rows_wt),
          "n_rows_crossover_rows_dropped_at_read": int(n_cross), "crossover_start_date": cross,
          "dropped_nonstandard_block_sessions": bad_here, "block_range_kept": [lo, hi],
          "phases": {ph: {"conds": r["conds"], "first": r["first"], "last": r["last"], "n_sessions": int(r["n"])}
                     for ph, r in chk.iterrows()},
          "n_mice": int(pt["Mouse"].nunique()),
          "arms": {s: sorted(arm[arm == s].index) for s in c["switch_schedules"]},
          "start_age_days": sorted(float(v) for v in pt["Start_Age"].unique()),
          "sessions_per_mouse_by_phase": {ph: {"min": int(v.min()), "max": int(v.max())} for ph, v in
                                          sess.groupby(["phase", "Mouse"]).size().groupby("phase")},
          "n_trials_by_phase": {ph: int(n) for ph, n in pt.groupby("phase").size().items()}}
    return pt, sess, qc


def phase_features(pt, config, model=None, post_window=None):
    """Features (and, when `model` is given, K-means labels and reversal columns via
    `fig9_cross_species.label_and_mark_reversals`) for each phase.
    Returns ({"baseline": df, "switch": {schedule: df}, "return": df}, mapping
    checks with the same nesting)."""
    c = pt_config(config)
    c2p = {k: float(v) for k, v in config["fig9"]["condition_to_prob"].items()}
    roll = config["state_taxonomy"]["rolling_window"]
    base_c = c["baseline_schedule"]
    out, checks = {}, {}
    for ph, conds in (("baseline", [base_c]), ("switch", list(c["switch_schedules"])), ("return", [base_c])):
        mapped = f9.map_mouse_trials(pt[pt["phase"] == ph], "Mouse", "Session ID", "Trial", "Decision", "Reward",
                                     "Target", "Condition", c2p, switch_col="Switch")
        feats = f9.build_features(mapped, conds, roll)
        chk = {s: f9.mapping_checks(feats[s]) for s in conds}
        if model is not None:
            feats = {s: f9.label_and_mark_reversals(feats[s], model, post_window) for s in conds}
        if ph == "switch":
            out[ph], checks[ph] = feats, chk
        else:
            out[ph], checks[ph] = feats[base_c], chk[base_c]
    return out, checks


def switch_arm_of(phases):
    """{mouse: switch schedule} from the switch-phase feature frames."""
    return {a: s for s, d in phases["switch"].items() for a in d["Animal_Name"].unique()}


def summarise_arms(phases):
    """Sorted mice per switch schedule."""
    arm = switch_arm_of(phases)
    return {s: sorted(a for a, v in arm.items() if v == s) for s in phases["switch"]}


__all__ = ["load_pt2026_trials", "phase_features", "pt_config", "switch_arm_of", "summarise_arms", "PHASE_OF_RUN"]
