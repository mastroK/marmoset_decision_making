#!/usr/bin/env python3
"""Section 3 (mouse lifespan) -- shared classified cache + figures S3_01..S3_04.

Pipeline (identical to cross_species_comparison/run_pipeline.py, Section 2):
  parquet -> keep Condition == '80-20' -> drop sessions whose Target mirrors Decision on
  every trial (thyroid_behavior.hochbaum.flag_target_mirrors_choice_sessions) -> map columns
  to the Beron schema (Mouse, Session, Choice_Binary, Outcome_Binary, PhysicalSwitch,
  High_Prob_Is_Right, High_Prob, block_id) -> add_rolling_features (window 5, min_periods 3)
  -> classify_state_updated_noAdapting with THRESHOLD_SETS['marmoset'] (headline) and
  THRESHOLD_SETS['mouse_calibrated'] (sensitivity).

Outputs (section3_lifespan/):
  cache/trials_classified_<thresholds>.parquet   per-trial table with ages
  cache/block_summary_<thresholds>.csv           one row per (Mouse, retrain)
  figures/S3_01_age_coverage.svg                 sessions vs age per mouse + 113-mouse marginal
  figures/S3_02_young_old_sessions.svg           one KM male, young vs old session, 5 states
  figures/S3_03_occupancy_vs_age.svg             occupancy vs age (marmoset thresholds)
  figures/S3_03b_occupancy_vs_age_mouse_calibrated.svg
  figures/S3_04_first_exposure_by_age_group.svg  retrain-0 occupancy by first-exposure age group
  manifest_states.json

Usage:
  python3 build_section3_states.py [--data PARQUET] [--thresholds marmoset mouse_calibrated]
                                   [--use-cache]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

POSTER = Path("/Users/kevinmastro/Documents/Github/marmoset_decision_making/analyses/poster_2026_states_lifespan")
sys.path.insert(0, str(POSTER))
import poster_style as ps  # noqa: E402

CSC = Path("/Users/kevinmastro/Documents/Github/marmoset_decision_making/cross_species_comparison")
sys.path.insert(0, str(CSC))
from run_pipeline import (  # noqa: E402
    MIN_PERIODS,
    ROLLING_WINDOW,
    THRESHOLD_SETS,
    add_rolling_features,
    make_classify_state_updated_noAdapting,
)

THY = Path("/Users/kevinmastro/Documents/Github/thyroid_aging_behavior")
try:  # reuse the thyroid repo's session-quality helpers by import ...
    sys.path.insert(0, str(THY / "src"))
    from thyroid_behavior.hochbaum import flag_shaping_sessions, flag_target_mirrors_choice_sessions
    HOCHBAUM_SOURCE = "import thyroid_behavior.hochbaum"
except Exception as exc:  # ... or fall back to a verbatim copy of their logic
    HOCHBAUM_SOURCE = f"verbatim copy (import failed: {exc!r})"

    def flag_shaping_sessions(df, col_session="Session ID", col_choice="Decision", col_target="Target",
                              col_reward="Reward", col_condition="Condition"):
        d = df[df[col_condition] == "100-0"]
        nt = d[d[col_choice] != d[col_target]]
        pay = nt.groupby(col_session, observed=True)[col_reward].mean()
        return set(pay[pay > 0.05].index)

    def flag_target_mirrors_choice_sessions(df, condition="80-20", col_session="Session ID",
                                            col_choice="Decision", col_target="Target",
                                            col_condition="Condition"):
        d = df[df[col_condition] == condition]
        mirrored = (d[col_choice] != d[col_target]).groupby(d[col_session], observed=True).all()
        return set(mirrored[mirrored].index)

SEC = POSTER / "section3_lifespan"
FIG = SEC / "figures"
CACHE = SEC / "cache"

DEFAULT_DATA = THY / "data/interim/bandit_trials_subset.parquet"
ANIMAL_TABLE = THY / "data/processed/animal_table.csv"
CROSS_SECTIONAL = THY / "results/05_hochbaum_t3_comparison/per_animal_measures.csv"

STATES_5 = ps.STATES_5
BIAS_STATES = ["Left Bias", "Right Bias"]
EXPLORE_STATES = ["Directed Exploration", "Random Exploration"]
OCC_COLS = STATES_5 + ["Bias_Total"]
PANEL_TITLES = {**{s: s for s in STATES_5}, "Bias_Total": "Left + Right Bias"}
MIN_SESSIONS_PER_BLOCK = 5
SEX_LABEL = {"M": "Male", "F": "Female"}
AGE_XLIM = (0, 140)

CACHE_COLS = ["Mouse", "Session ID", "Date", "age_wk", "sex", "cohort", "retrain", "Trial", "blockTrial",
              "Decision", "Reward", "Target", "Switch", "0_ITI", "0_trialDuration", "Block ID",
              "Rolling_Accuracy", "Rolling_Switch_Rate", "Rolling_PRight", "Choice_Deviation",
              "Behavioral_State"]

LOG: dict = {}  # numbers collected while building, written into the manifest


def log(key, value):
    LOG[key] = value
    print(f"  [{key}] {value}")


# ============================================================================
# 1. Load, filter, map columns, add ages
# ============================================================================

def _read_one(data_path: Path) -> pd.DataFrame:
    if str(data_path).lower().endswith(".csv"):
        # full lab export (ALL_merged_df.csv, ~650 MB): read only what the pipeline needs
        usecols = ["Trial", "blockTrial", "0_ITI", "0_trialDuration", "Decision", "Reward", "Session ID",
                   "Condition", "Switch", "Target", "Block ID", "retrain", "Cohort_Name", "Date", "Mouse",
                   "DOB", "Sex", "laser_stim"]
        df = pd.read_csv(data_path, usecols=usecols, parse_dates=["Date"], low_memory=False)
        n_laser = int((df["laser_stim"] == 1).sum())
        df = df[df["laser_stim"] != 1].drop(columns=["laser_stim"])
        log(f"laser_stim_trials_dropped[{data_path.name}]", n_laser)
    else:
        df = pd.read_parquet(data_path)
    log(f"input_rows[{data_path.name}]", int(len(df)))
    return df


def load_trials(data_paths) -> pd.DataFrame:
    """One or several trial-level exports (parquet or lab CSV), concatenated on their shared columns."""
    t0 = time.time()
    paths = [Path(p) for p in (data_paths if isinstance(data_paths, (list, tuple)) else [data_paths])]
    frames = [_read_one(p) for p in paths]
    if len(frames) > 1:
        common = [c for c in frames[0].columns if all(c in f.columns for f in frames)]
        dup = set.intersection(*[set(f["Mouse"].unique()) for f in frames])
        assert not dup, f"mouse ids present in more than one file: {sorted(dup)[:10]}"
        frames = [f[common] for f in frames]
        log("data_files", [str(p) for p in paths])
    df = pd.concat(frames, ignore_index=True)
    log("input_rows", int(len(df)))
    log("input_mice", int(df["Mouse"].nunique()))
    log("input_sessions", int(df["Session ID"].nunique()))
    log("input_condition_counts", {k: int(v) for k, v in df["Condition"].value_counts().items()})

    shaping = flag_shaping_sessions(df)
    log("n_100_0_shaping_sessions_flagged", len(shaping))
    mirrored = flag_target_mirrors_choice_sessions(df, condition="80-20")
    log("mirrored_80_20_sessions_dropped", sorted(mirrored))

    df = df[df["Condition"] == "80-20"]
    n_8020 = df["Session ID"].nunique()
    df = df[~df["Session ID"].isin(mirrored)].copy()
    log("sessions_80_20_before_mirror_drop", int(n_8020))
    log("sessions_kept", int(df["Session ID"].nunique()))
    log("trials_kept", int(len(df)))

    # ---- ages / sex / cohort: from the file itself when it carries DOB/Sex (full export),
    #      otherwise from the thyroid-repo animal table (37-mouse parquet subset) -------------
    if {"DOB", "Sex"}.issubset(df.columns):
        df["dob"] = pd.to_datetime(df["DOB"])
        df["sex"] = df["Sex"].astype(str).str.lower().map({"male": "M", "female": "F", "m": "M", "f": "F"})
        df["cohort"] = df["Cohort_Name"]
        log("age_sex_source", "columns DOB/Sex/Cohort_Name of the data file")
        at = None
    else:
        at = pd.read_csv(ANIMAL_TABLE, parse_dates=["dob"])
    # 'animal' already holds the bandit id (FC10B -> 10B); check, then fall back to stripping 'FC'
    if at is not None:
        key = at["animal"].astype(str)
        missing = sorted(set(df["Mouse"].unique()) - set(key))
        if missing:
            alt = at["sample_id"].astype(str).str.replace(r"^FC", "", regex=True)
            key = key.where(key.isin(df["Mouse"].unique()), alt)
            missing = sorted(set(df["Mouse"].unique()) - set(key))
        log("mice_unmatched_in_animal_table", missing)
        at = at.assign(_key=key).drop_duplicates("_key").set_index("_key")
        df["dob"] = df["Mouse"].map(at["dob"])
        df["sex"] = df["Mouse"].map(at["sex"])
        df["cohort"] = df["Mouse"].map(at["cohort"])
    assert df["dob"].notna().all() and df["sex"].notna().all(), "every mouse needs dob and sex"
    coh_mismatch = df.loc[df["cohort"] != df["Cohort_Name"], "Mouse"].unique().tolist()
    log("cohort_mismatch_parquet_vs_table", coh_mismatch)
    df["age_wk"] = (df["Date"] - df["dob"]).dt.days / 7.0

    # ---- Beron-schema columns expected by run_pipeline --------------------------------
    df = df.sort_values(["Mouse", "Session ID", "Trial"]).reset_index(drop=True)
    df["Session"] = df["Session ID"]
    df["Choice_Binary"] = df["Decision"].astype(float)
    df["Outcome_Binary"] = df["Reward"].astype(float)
    df["PhysicalSwitch"] = df["Switch"].astype(float)
    df["High_Prob_Is_Right"] = df["Target"].astype(float)
    df["High_Prob"] = (df["Decision"] == df["Target"]).astype(float)
    df["block_id"] = df["Block ID"]

    # session-quality descriptors (thyroid repo "qualifying" rules) -- reported, not applied
    ss = df.groupby("Session ID").agg(n=("Trial", "size"), iti_med=("0_ITI", "median"))
    log("sessions_lt30_trials_kept", int((ss["n"] < 30).sum()))
    log("sessions_median_iti_gt3s_kept", int((ss["iti_med"] > 3).sum()))
    log("local_accuracy", round(float(df["High_Prob"].mean()), 4))
    log("local_switch_rate", round(float(df["PhysicalSwitch"].mean()), 4))
    print(f"  loaded in {time.time() - t0:.1f}s")
    return df


# ============================================================================
# 2. Features + classifier (vectorized, checked against the row-wise original)
# ============================================================================

def classify_vectorized(df: pd.DataFrame, t: dict) -> np.ndarray:
    acc = df["Rolling_Accuracy"].to_numpy(float)
    dev = df["Choice_Deviation"].to_numpy(float)
    sw = df["Rolling_Switch_Rate"].to_numpy(float)
    pr = df["Rolling_PRight"].to_numpy(float)
    hr = df["High_Prob_Is_Right"].to_numpy(float).astype(bool)

    unknown = np.isnan(acc) | np.isnan(dev)
    bias = dev > t["bias_dev_floor"]
    # same branch as the row-wise function: if high side is right -> Left if PRight < lo else Right;
    # otherwise -> Right if PRight > hi else Left
    is_left = np.where(hr, pr < t["bias_pright_lo"], ~(pr > t["bias_pright_hi"]))
    conds = [unknown,
             bias & is_left,
             bias & ~is_left,
             acc < t["random_acc_ceiling"],
             (sw >= t["directed_switch_floor"]) & (acc <= t["directed_acc_ceiling"])]
    labels = ["Unknown", "Left Bias", "Right Bias", "Random Exploration", "Directed Exploration"]
    return np.select(conds, labels, default="Exploitation")


def classify(df: pd.DataFrame, thresholds_name: str, n_check: int = 50_000, seed: int = 0) -> pd.Series:
    t = THRESHOLD_SETS[thresholds_name]
    vec = classify_vectorized(df, t)
    rowwise = make_classify_state_updated_noAdapting(t)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(df), size=min(n_check, len(df)), replace=False)
    ref = df.iloc[idx].apply(rowwise, axis=1).to_numpy()
    n_mismatch = int((ref != vec[idx]).sum())
    log(f"classifier_check_{thresholds_name}", {"rows_checked": int(len(idx)), "mismatches": n_mismatch})
    assert n_mismatch == 0, f"vectorized classifier differs from row-wise on {n_mismatch} rows"
    return pd.Series(vec, index=df.index, name="Behavioral_State")


# ============================================================================
# 3. Block summary (one row per Mouse x retrain)
# ============================================================================

def block_summary(df: pd.DataFrame) -> pd.DataFrame:
    g_keys = ["Mouse", "retrain"]
    d = df.copy()
    d["is_known"] = d["Behavioral_State"].isin(STATES_5)
    for s in STATES_5:
        d[f"is_{s}"] = d["Behavioral_State"] == s
    d["is_explore"] = d["Behavioral_State"].isin(EXPLORE_STATES)
    d["is_bias"] = d["Behavioral_State"].isin(BIAS_STATES)

    # previous-trial outcome / choice within session (as compute_win_stay_lose_switch)
    gs = d.groupby(["Mouse", "Session"], sort=False)
    d["prev_outcome"] = gs["Outcome_Binary"].shift(1)
    d["prev_choice"] = gs["Choice_Binary"].shift(1)
    valid = d["prev_outcome"].notna()
    repeat = (d["Choice_Binary"] == d["prev_choice"]).astype(float)
    d["ws_num"] = np.where(valid & (d["prev_outcome"] == 1), repeat, np.nan)
    d["ls_num"] = np.where(valid & (d["prev_outcome"] == 0), 1 - repeat, np.nan)

    for name, mask in [("Exploitation", d["is_Exploitation"]), ("Exploration", d["is_explore"]), ("Bias", d["is_bias"])]:
        d[f"iti_{name}"] = d["0_ITI"].where(mask)

    sess = d.groupby(["Mouse", "retrain", "Session ID"]).agg(n=("Trial", "size"), iti_med=("0_ITI", "median"))
    sess_flags = sess.groupby(g_keys).agg(
        n_sessions=("n", "size"),
        n_sessions_lt30_trials=("n", lambda x: int((x < 30).sum())),
        n_sessions_median_iti_gt3s=("iti_med", lambda x: int((x > 3).sum())),
    )

    agg = d.groupby(g_keys).agg(
        n_trials=("Trial", "size"),
        age_wk_mean=("age_wk", "mean"), age_wk_min=("age_wk", "min"), age_wk_max=("age_wk", "max"),
        date_first=("Date", "min"), date_last=("Date", "max"),
        sex=("sex", "first"), cohort=("cohort", "first"),
        n_known=("is_known", "sum"),
        **{f"n_{s}": (f"is_{s}", "sum") for s in STATES_5},
        mean_abs_choice_deviation=("Choice_Deviation", "mean"),
        win_stay=("ws_num", "mean"), lose_switch=("ls_num", "mean"),
        n_win_trials=("ws_num", "count"), n_lose_trials=("ls_num", "count"),
        iti_mean_all=("0_ITI", "mean"),
        iti_mean_Exploitation=("iti_Exploitation", "mean"),
        iti_mean_Exploration=("iti_Exploration", "mean"),
        iti_mean_Bias=("iti_Bias", "mean"),
        n_iti_Exploitation=("iti_Exploitation", "count"),
        n_iti_Exploration=("iti_Exploration", "count"),
        n_iti_Bias=("iti_Bias", "count"),
    ).join(sess_flags)

    # occupancy: denominator = trials in one of the 5 named states (RA6 lib.occupancy_by_id_condition)
    for s in STATES_5:
        agg[s] = agg[f"n_{s}"] / agg["n_known"]
    agg["Bias_Total"] = agg[BIAS_STATES].sum(axis=1)
    agg["frac_unknown"] = 1 - agg["n_known"] / agg["n_trials"]
    agg["include_in_means"] = agg["n_sessions"] >= MIN_SESSIONS_PER_BLOCK
    agg = agg.reset_index()
    front = ["Mouse", "retrain", "sex", "cohort", "n_sessions", "n_trials", "age_wk_mean", "age_wk_min",
             "age_wk_max", "date_first", "date_last", "include_in_means"] + OCC_COLS + ["frac_unknown"]
    return agg[front + [c for c in agg.columns if c not in front]]


def build_cache(df: pd.DataFrame, thresholds_name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = df.copy()
    df["Behavioral_State"] = classify(df, thresholds_name)
    occ_all = df["Behavioral_State"].value_counts(normalize=True).round(4).to_dict()
    log(f"pooled_state_fraction_{thresholds_name}", occ_all)
    CACHE.mkdir(parents=True, exist_ok=True)
    out_tr = CACHE / f"trials_classified_{thresholds_name}_thresholds.parquet"
    df[CACHE_COLS].to_parquet(out_tr, index=False)
    bs = block_summary(df)
    out_bs = CACHE / f"block_summary_{thresholds_name}.csv"
    bs.to_csv(out_bs, index=False)
    print(f"  wrote {out_tr}\n  wrote {out_bs}")
    return df, bs


def load_cache(thresholds_name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_parquet(CACHE / f"trials_classified_{thresholds_name}_thresholds.parquet")
    bs = pd.read_csv(CACHE / f"block_summary_{thresholds_name}.csv", parse_dates=["date_first", "date_last"])
    # derived columns the figure code uses but the cache does not store
    if "High_Prob" not in df.columns:
        df["High_Prob"] = (df["Decision"] == df["Target"]).astype(float)
    if "High_Prob_Is_Right" not in df.columns:
        df["High_Prob_Is_Right"] = df["Target"].astype(float)
    if "Session" not in df.columns:
        df["Session"] = df["Session ID"]
    return df, bs


# ============================================================================
# Helpers
# ============================================================================

def finish(fig, name: str) -> Path:
    path = ps.save(fig, FIG / f"{name}.svg")
    ps.assert_text_is_text(path)
    plt.close(fig)
    print(f"  saved {path}")
    return path


def sex_legend_handles(n_by_sex: dict, kind="line"):
    handles = []
    for sx in ["M", "F"]:
        lab = f"{SEX_LABEL[sx]} (n = {n_by_sex.get(sx, 0)})"
        if kind == "line":
            handles.append(Line2D([], [], color=ps.SEX_COLORS[sx], lw=ps.LW_LINE, marker="o", label=lab))
        else:
            handles.append(Patch(color=ps.SEX_COLORS[sx], label=lab))
    return handles


def choose_age_bins(bs: pd.DataFrame, candidate_edges=(0, 30, 50, 70, 90, 110, np.inf), min_blocks=4):
    """Start from the candidate edges and merge the last two bins until every sex has
    >= min_blocks blocks in every bin."""
    edges = list(candidate_edges)
    while len(edges) > 2:
        cut = pd.cut(bs["age_wk_mean"], edges)
        counts = bs.groupby(["sex", cut], observed=False).size().unstack(0)
        if (counts.fillna(0) >= min_blocks).all().all():
            break
        edges.pop(-2)
    labels = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        if lo == 0:
            labels.append(f"<{hi:g}")
        elif np.isinf(hi):
            labels.append(f"≥{lo:g}")
        else:
            labels.append(f"{lo:g}–{hi:g}")
    return edges, labels


# ============================================================================
# S3_01 -- age coverage
# ============================================================================

def fig_s3_01(df: pd.DataFrame, bs: pd.DataFrame) -> dict:
    sess = (df.groupby(["Mouse", "retrain", "Session ID"])
              .agg(age_wk=("age_wk", "first"), sex=("sex", "first")).reset_index())
    first_age = sess.groupby("Mouse")["age_wk"].min()
    mice = (sess.groupby("Mouse").agg(sex=("sex", "first"), first=("age_wk", "min")).reset_index())
    mice["sex_rank"] = mice["sex"].map({"M": 0, "F": 1})
    mice = mice.sort_values(["sex_rank", "first"], ascending=[True, False]).reset_index(drop=True)
    ypos = {m: i for i, m in enumerate(mice["Mouse"])}  # females at bottom? no: M on top (higher y)
    # put males as the upper group: reverse so y increases upward with males above females
    ypos = {m: len(mice) - 1 - i for i, m in enumerate(mice["Mouse"])}
    n_by_sex = mice["sex"].value_counts().to_dict()

    # first exposure = each mouse's first 80-20 session of its retrain-0 block, from the data itself
    fe = sess[sess["retrain"] == 0].groupby("Mouse").agg(age_wk=("age_wk", "min"), sex=("sex", "first")).reset_index()
    cs = fe
    cs_n = cs["sex"].value_counts().to_dict()

    fig = plt.figure(figsize=(10, 8))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.1, 4.2], hspace=0.12)
    ax_top = fig.add_subplot(gs[0])
    ax = fig.add_subplot(gs[1], sharex=ax_top)

    # ---- marginal: age at first exposure (retrain 0) for every mouse in the data ----------
    bins = np.arange(0, 105, 5)
    ax_top.hist([cs.loc[cs.sex == "M", "age_wk"], cs.loc[cs.sex == "F", "age_wk"]], bins=bins,
                stacked=True, color=[ps.SEX_COLORS["M"], ps.SEX_COLORS["F"]], edgecolor="white", linewidth=0.8)
    ax_top.set_ylabel("Mice", labelpad=8)
    # leave the upper ~60 % of the panel free so the legend never sits on the small bars at 55-80 wk
    ax_top.set_ylim(0, 1.5 * np.histogram(cs["age_wk"], bins=bins)[0].max())
    ax_top.set_yticks([0, 10, 20])
    ax_top.set_title(f"Age at first exposure (n = {len(cs)} mice)", fontsize=ps.FS_TITLE, pad=8)
    ax_top.tick_params(labelbottom=False)
    ax_top.spines["bottom"].set_visible(True)
    ax_top.legend(handles=[Patch(color=ps.SEX_COLORS["M"], label=f"Male (n = {cs_n.get('M', 0)})"),
                           Patch(color=ps.SEX_COLORS["F"], label=f"Female (n = {cs_n.get('F', 0)})"),
                           Patch(color="#d8d8d8", label="retraining block (one tick per session)")],
                  loc="upper right", handlelength=1.2, borderaxespad=0.0, labelspacing=0.3)

    # ---- main: one row per mouse, blocks shaded, one marker per session ---------------
    block_shades = ["#e8e8e8", "#cfcfcf"]
    for (m, r), b in bs.groupby(["Mouse", "retrain"]):
        y = ypos[m]
        ax.barh(y, b["age_wk_max"].iloc[0] - b["age_wk_min"].iloc[0] + 0.3, left=b["age_wk_min"].iloc[0] - 0.15,
                height=0.82, color=block_shades[int(r) % 2], zorder=1)
    for sx, s in sess.groupby("sex"):
        ax.scatter(s["age_wk"], s["Mouse"].map(ypos), s=14, marker="|", linewidths=1.2,
                   color=ps.SEX_COLORS[sx], zorder=3)
    ax.set_ylim(-0.7, len(mice) - 0.3)
    ax.set_yticks([])
    ax.set_xlim(*AGE_XLIM)
    ax.set_xlabel("Age (weeks)")
    ps.despine(ax, left=True)
    # sex group labels in the left margin (rows are too tight for 18 pt mouse ids)
    for sx in ["M", "F"]:
        ys = [ypos[m] for m in mice.loc[mice.sex == sx, "Mouse"]]
        ax.text(-3, np.mean(ys), f"{SEX_LABEL[sx]}\n{n_by_sex[sx]} mice", ha="right", va="center",
                color=ps.SEX_COLORS[sx], fontsize=ps.FS_LABEL, fontweight="bold", clip_on=False)
    ax.set_ylabel("Longitudinal set (one row per mouse)", labelpad=95)

    path = finish(fig, "S3_01_age_coverage")
    return {
        "id": "S3_01", "file": str(path), "title": "Age coverage of the longitudinal and cross-sectional mice",
        "size_in": "10 x 8",
        "description": (f"Bottom: one row per longitudinal mouse (n = {len(mice)}; males above, females below, each "
                        "sorted by first age), one tick per 80-20 session at the mouse's age (weeks) in that session; "
                        "grey bars alternate shading across retraining blocks (retrain 0-6). Top: stacked histogram of "
                        f"first-exposure age for the {len(cs)}-mouse cross-sectional set (5-week bins)."),
        "data_sources": [str(DEFAULT_DATA), str(ANIMAL_TABLE)],
        "key_numbers": [
            f"longitudinal mice: {n_by_sex.get('M', 0)} M, {n_by_sex.get('F', 0)} F; sessions plotted: {len(sess)} (trials cache)",
            f"session ages span {sess.age_wk.min():.1f}-{sess.age_wk.max():.1f} wk; first-exposure age {first_age.min():.1f}-{first_age.max():.1f} wk (trials cache)",
            f"cross-sectional set: {len(cs)} mice ({cs_n.get('M', 0)} M, {cs_n.get('F', 0)} F), first-exposure age {cs.age_wk.min():.1f}-{cs.age_wk.max():.1f} wk, median {cs.age_wk.median():.1f} (per_animal_measures.csv)",
        ],
        "caveats": [],
    }


# ============================================================================
# S3_02 -- same mouse young vs old (S1_03-style layout)
# ============================================================================

def pick_example_sessions(df: pd.DataFrame, lo=300, hi=500):
    sess = (df.groupby(["Mouse", "retrain", "Session ID"])
              .agg(age_wk=("age_wk", "first"), n=("Trial", "size"), Date=("Date", "first"),
                   cohort=("cohort", "first"), sex=("sex", "first")).reset_index())
    km = sess[(sess.cohort == "Aging_Cohort_KM") & (sess.sex == "M")]
    span = km.groupby("Mouse")["age_wk"].agg(lambda x: x.max() - x.min()).sort_values(ascending=False)
    mouse = span.index[0]
    ms = km[km.Mouse == mouse].sort_values("Date")
    ok = ms[(ms.n >= lo) & (ms.n <= hi)]
    young_block = ok.loc[ok.retrain >= 1, "retrain"].min()
    young = ok[ok.retrain == young_block].iloc[0]
    old = ok[ok.retrain == ok.retrain.max()].iloc[-1]
    return mouse, span.iloc[0], young, old


def draw_session(fig, gs_sub, d: pd.DataFrame, title: str, n_x: int, show_xlabel: bool):
    d = d.sort_values("Trial").reset_index(drop=True)
    n = len(d)
    x = np.arange(n)
    gs = gs_sub.subgridspec(4, 1, height_ratios=[0.32, 0.55, 1.1, 0.38], hspace=0.12)
    ax_side, ax_ch, ax_acc, ax_st = (fig.add_subplot(gs[i]) for i in range(4))

    # block high-reward side strip + block boundaries
    side_colors = {1.0: ps.DARK, 0.0: ps.LIGHT_GREY}
    blocks = d["Block ID"].to_numpy()
    starts = np.flatnonzero(np.r_[True, blocks[1:] != blocks[:-1]])
    ends = np.r_[starts[1:], n]
    for s0, e0 in zip(starts, ends):
        ax_side.barh(0, e0 - s0, left=s0, height=1, color=side_colors[float(d["Target"].iloc[s0])])
    ax_side.set_ylabel("High side", rotation=0, ha="right", va="center", labelpad=10)
    ax_side.set_title(title, loc="left", pad=8)

    # choices (top row = right, bottom = left), filled = rewarded
    rew = d["Reward"].to_numpy() == 1
    ch = d["Decision"].to_numpy()
    ax_ch.scatter(x[rew], ch[rew], s=18, marker="o", color=ps.DARK, linewidths=0, zorder=3)
    ax_ch.scatter(x[~rew], ch[~rew], s=18, marker="o", facecolors="white", edgecolors=ps.DARK, linewidths=0.9, zorder=3)
    ax_ch.set_ylim(-0.6, 1.6)
    ax_ch.set_yticks([0, 1])
    ax_ch.set_yticklabels(["L", "R"])
    ax_ch.set_ylabel("Choice", rotation=0, ha="right", va="center", labelpad=10)
    ax_ch.tick_params(axis="y", length=0)

    # rolling accuracy (5-trial window used by the classifier)
    ax_acc.plot(x, d["Rolling_Accuracy"], color=ps.DARK, lw=2.0, zorder=3)
    ax_acc.plot([-0.5, n - 0.5], [0.5, 0.5], color=ps.GREY, ls="--", lw=1.2, alpha=0.8)
    ax_acc.set_ylim(0, 1.04)
    ax_acc.set_yticks([0, 0.5, 1])
    ax_acc.set_ylabel("Rolling\naccuracy", labelpad=10)

    # state strip
    st = d["Behavioral_State"].to_numpy()
    runs = np.flatnonzero(np.r_[True, st[1:] != st[:-1]])
    run_ends = np.r_[runs[1:], n]
    for s0, e0 in zip(runs, run_ends):
        ax_st.barh(0, e0 - s0, left=s0, height=1, color=ps.STATE_COLORS.get(st[s0], ps.STATE_COLORS["Unknown"]))
    ax_st.set_ylabel("State", rotation=0, ha="right", va="center", labelpad=10)

    for ax in (ax_side, ax_ch, ax_acc, ax_st):
        ax.set_xlim(-0.5, n_x - 0.5)
        for s0 in starts[1:]:
            ax.axvline(s0 - 0.5, color="black", ls="--", lw=1.0, alpha=0.5, zorder=4)
    for ax in (ax_side, ax_st):
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    for ax in (ax_side, ax_ch, ax_acc):
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
    ax_ch.spines["left"].set_visible(False)
    if show_xlabel:
        ax_st.set_xticks(np.arange(0, n_x + 1, 100))
        ax_st.set_xlabel("Trial")
    else:
        ax_st.set_xticks([])
    return [ax_side, ax_ch, ax_acc, ax_st]


def fig_s3_02(df: pd.DataFrame) -> dict:
    mouse, span, young, old = pick_example_sessions(df)
    dy = df[df["Session ID"] == young["Session ID"]]
    do = df[df["Session ID"] == old["Session ID"]]
    n_x = int(max(len(dy), len(do)))

    fig = plt.figure(figsize=(12, 8))
    outer = fig.add_gridspec(2, 1, hspace=0.32, top=0.85, bottom=0.09, left=0.12, right=0.985)
    axes_y = draw_session(fig, outer[0], dy, f"Mouse {mouse}, {young.age_wk:.0f} weeks old (retrain {int(young.retrain)})", n_x, False)
    axes_o = draw_session(fig, outer[1], do, f"Mouse {mouse}, {old.age_wk:.0f} weeks old (retrain {int(old.retrain)})", n_x, True)
    fig.align_ylabels(axes_y + axes_o)

    handles = [Patch(color=ps.STATE_COLORS[s], label=s) for s in STATES_5]
    handles += [Line2D([], [], marker="o", color=ps.DARK, ls="none", ms=8, label="rewarded"),
                Line2D([], [], marker="o", markerfacecolor="white", markeredgecolor=ps.DARK, ls="none", ms=8, label="unrewarded"),
                Patch(color=ps.DARK, label="high side: right"), Patch(color=ps.LIGHT_GREY, label="high side: left")]
    fig.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.55, 1.0), columnspacing=1.2,
               handlelength=1.3, handletextpad=0.5)

    path = finish(fig, "S3_02_young_old_sessions")

    def occ(d):
        v = d["Behavioral_State"].value_counts()
        k = v.reindex(STATES_5, fill_value=0)
        return (k / k.sum()).round(3).to_dict()

    return {
        "id": "S3_02", "file": str(path), "title": "Same mouse, young and old: a session colored by state",
        "size_in": "12 x 8",
        "description": (f"Two 80-20 sessions from KM male {mouse} (the KM male with the widest age span, {span:.0f} wk): "
                        f"top {young['Session ID']} at {young.age_wk:.1f} wk (retrain {int(young.retrain)}, {len(dy)} trials), bottom "
                        f"{old['Session ID']} at {old.age_wk:.1f} wk (retrain {int(old.retrain)}, {len(do)} trials). Rows: block high-reward side, "
                        "choices (filled = rewarded), 5-trial rolling accuracy, trial-by-trial state (marmoset thresholds). "
                        "Both sessions share the trial axis."),
        "data_sources": [str(CACHE / "trials_classified_marmoset_thresholds.parquet")],
        "key_numbers": [f"young session occupancy (5-state denominator): {occ(dy)} (trials cache)",
                        f"old session occupancy: {occ(do)} (trials cache)",
                        f"young: {int(dy['Block ID'].nunique())} blocks, accuracy {dy['High_Prob'].mean():.2f}; old: {int(do['Block ID'].nunique())} blocks, accuracy {do['High_Prob'].mean():.2f}"],
        "caveats": ["Session choice rule: the KM male with the widest session-age span; young = earliest retrain>=1 session with "
                    "300-500 trials; old = last session of the last retrain block with 300-500 trials. All KM males have ~77 wk spans "
                    "(same calendar), so the tie was broken by max span then alphabetical order.",
                    "Layout follows Final_Paper_Pipeline/src/plotting/fig7.plot_panel_a (block strip, rolling accuracy, state strip) "
                    "with a choices/rewards row added; the Section 1 builder's S1_03 may differ in detail."],
    }


# ============================================================================
# S3_03 / S3_03b -- occupancy vs age
# ============================================================================

def spearman_by_sex(bsm: pd.DataFrame) -> dict:
    out = {}
    for sx in ["M", "F"]:
        b = bsm[bsm.sex == sx]
        for col in OCC_COLS:
            rho, p = stats.spearmanr(b["age_wk_mean"], b[col])
            out[f"{sx}:{col}"] = {"rho": round(float(rho), 3), "p": round(float(p), 4), "n_blocks": int(len(b))}
    return out


def fig_s3_03(bs: pd.DataFrame, thresholds_name: str, name: str, fig_id: str) -> dict:
    bsm = bs[bs.include_in_means].copy()
    edges, labels = choose_age_bins(bsm)
    bsm["bin"] = pd.cut(bsm["age_wk_mean"], edges, labels=labels)
    counts = bsm.groupby(["sex", "bin"], observed=False).size().unstack(0).fillna(0).astype(int)
    n_mice = bsm.groupby("sex")["Mouse"].nunique().to_dict()
    sp = spearman_by_sex(bsm)

    fig, axes = plt.subplots(2, 3, figsize=(12, 7.5), sharex=True)
    for ax, col in zip(axes.ravel(), OCC_COLS):
        for (m, sx), b in bsm.groupby(["Mouse", "sex"]):
            b = b.sort_values("age_wk_mean")
            ax.plot(b["age_wk_mean"], 100 * b[col], color=ps.SEX_COLORS[sx], lw=1.2, alpha=0.35, marker="o",
                    ms=3.5, zorder=2)
        for k, sx in enumerate(["M", "F"]):
            g = bsm[bsm.sex == sx].groupby("bin", observed=False)
            xm = g["age_wk_mean"].mean()
            ym = 100 * g[col].mean()
            ye = 100 * g[col].sem()
            ax.errorbar(xm + (k - 0.5) * 2.0, ym, yerr=ye, color=ps.SEX_COLORS[sx], lw=ps.LW_LINE, marker="o",
                        ms=9, capsize=4, zorder=5, markeredgecolor="white", markeredgewidth=1)
        ax.set_title(PANEL_TITLES[col], pad=6)
        ax.set_xlim(*AGE_XLIM)
        ax.set_ylim(bottom=0)
        ax.margins(y=0.08)
    for ax in axes[:, 0]:
        ax.set_ylabel("Occupancy (%)")
    for ax in axes[1, :]:
        ax.set_xlabel("Age (weeks)")
    n_blocks = bsm.groupby("sex").size().to_dict()
    handles = [Line2D([], [], color=ps.SEX_COLORS[sx], lw=1.2, alpha=0.6, marker="o", ms=4,
                      label=f"{SEX_LABEL[sx]}: {n_mice[sx]} mice, {n_blocks[sx]} blocks") for sx in ["M", "F"]]
    handles.append(Line2D([], [], color=ps.DARK, lw=ps.LW_LINE, marker="o", ms=9, markeredgecolor="white",
                          label="age-bin mean ± SEM"))
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), handlelength=1.8,
               columnspacing=2.0)
    for ax in axes.ravel():
        ax.set_xticks([0, 40, 80, 120])
    fig.tight_layout(rect=[0, 0, 1, 0.94], w_pad=1.5, h_pad=1.2)
    path = finish(fig, name)

    tset = THRESHOLD_SETS[thresholds_name]
    thr_short = {k: v for k, v in tset.items() if k != "description"}
    key_numbers = [f"blocks plotted: {len(bsm)} ({counts.sum().to_dict()} by sex); excluded <{MIN_SESSIONS_PER_BLOCK} sessions: {int((~bs.include_in_means).sum())} (block_summary_{thresholds_name}.csv)",
                   f"age bins (wk) {labels}; blocks per bin M={counts['M'].tolist()}, F={counts['F'].tolist()}",
                   f"thresholds {thresholds_name}: {thr_short}"]
    for col in OCC_COLS:
        m, f = sp[f"M:{col}"], sp[f"F:{col}"]
        key_numbers.append(f"Spearman occupancy vs age, {col}: males rho={m['rho']:+.3f} p={m['p']:.3g} (n={m['n_blocks']}); "
                           f"females rho={f['rho']:+.3f} p={f['p']:.3g} (n={f['n_blocks']}) -- descriptive, uncorrected, blocks within a mouse not independent")
    gm = bsm.groupby("sex")[OCC_COLS].mean().mul(100).round(1)
    key_numbers.append(f"mean occupancy (%) across blocks by sex: {gm.to_dict(orient='index')}")
    caveats_extra = []
    beron_csv = CSC / "outputs" / f"{thresholds_name}_thresholds" / "state_proportions_by_condition.csv"
    perf_csv = Path("/Users/kevinmastro/Documents/Github/marmoset_decision_making/analyses/RA6_9010_vs_8020/performance_mouse.csv")
    if beron_csv.exists():
        bp = pd.read_csv(beron_csv)
        bp = bp[bp.Condition == "80-20"].set_index("Behavioral_State")["proportion"]
        local = LOG.get(f"pooled_state_fraction_{thresholds_name}", {})
        acc_txt = ""
        if perf_csv.exists():
            pm = pd.read_csv(perf_csv)
            acc_txt = f"; Beron 80-20 accuracy {pm.loc[pm.Condition == '80-20', 'Accuracy'].mean():.2f} vs {LOG.get('local_accuracy', float('nan')):.2f} here"
        caveats_extra.append(
            f"Same classifier, very different mice: pooled all-trial fractions here (Exploitation {local.get('Exploitation', float('nan')):.2f}, "
            f"Left+Right Bias {local.get('Left Bias', 0) + local.get('Right Bias', 0):.2f}) vs Beron 80-20 in Section 2 "
            f"(Exploitation {bp.get('Exploitation', float('nan')):.2f}, Bias {bp.get('Left Bias', 0) + bp.get('Right Bias', 0):.2f}; "
            f"{beron_csv.name}){acc_txt}. With Expected_PRight = 1/0 and a deviation floor of {THRESHOLD_SETS[thresholds_name]['bias_dev_floor']}, "
            "any 5-trial window with <= 2 high-side choices is labelled Bias, so lower accuracy maps directly onto Bias occupancy.")
    return {
        "id": fig_id, "file": str(path),
        "title": f"State occupancy vs age ({'marmoset' if thresholds_name == 'marmoset' else 'mouse-calibrated'} thresholds)",
        "size_in": "12 x 7.5",
        "description": (f"Six panels (5 states + Left+Right Bias): occupancy (%, denominator = trials in the 5 named states) per "
                        f"(mouse, retrain block) vs mean age of the block. Thin lines connect each mouse's blocks (colored by sex); "
                        f"heavy points = mean +/- SEM per sex within age bins {labels} wk (x = mean block age in bin, males/females "
                        f"offset by +/-1 wk). Classifier: run_pipeline add_rolling_features + classify_state_updated_noAdapting with "
                        f"THRESHOLD_SETS['{thresholds_name}']. n = {len(bsm)} blocks, {sum(n_mice.values())} mice."),
        "data_sources": [str(CACHE / f"block_summary_{thresholds_name}.csv"), str(DEFAULT_DATA), str(ANIMAL_TABLE)],
        "key_numbers": key_numbers,
        "caveats": [
            "This is the 37-animal local subset (bandit_trials_subset.parquet) of the 95-mouse longitudinal cohort; the full "
            "ALL_merged_df.csv on /Volumes/Neurobio was offline, so the script takes --data to re-run on it.",
            "The bandit repo's own 4-state analysis (mastro_mouse_bandit_analysis NB07, 192 mouse x retrain rows) found no "
            "occupancy trend with age: Pearson r = -0.007 for Exploitation and r = 0.031 for Exploration (verified in the notebook output).",
            "Spearman values are descriptive and uncorrected; blocks from the same mouse are not independent and age is confounded "
            "with task exposure (retrain number) and with cohort/sex (KM cohort = males only).",
            "Occupancy denominator excludes 'Unknown' trials (first two trials of each session, rolling min_periods = 3), following "
            "RA6_9010_vs_8020/lib.occupancy_by_id_condition rather than run_pipeline main's all-trials normalization.",
            f"{LOG.get('sessions_lt30_trials_kept', '?')} kept sessions have < 30 trials and {LOG.get('sessions_median_iti_gt3s_kept', '?')} have median ITI > 3 s "
            "(thyroid-repo 'qualifying' rules); they were kept here because the spec pipeline only excludes 100-0 and mirrored sessions "
            "(per-block counts are in block_summary_*.csv).",
        ] + caveats_extra,
    }


# ============================================================================
# S3_04 -- first exposure (retrain 0) occupancy by age group
# ============================================================================

FIRST_EXPOSURE_EDGES = [0, 12, 18, 25, 40, 100]


def fig_s3_04(bs: pd.DataFrame) -> dict | str:
    b0 = bs[(bs.retrain == 0) & bs.include_in_means].copy()
    b0["grp"] = pd.cut(b0["age_wk_min"], FIRST_EXPOSURE_EDGES)
    grp_counts = b0.groupby("grp", observed=True).size()
    n_ok = int((grp_counts >= 3).sum())
    log("first_exposure_group_counts", {str(k): int(v) for k, v in grp_counts.items()})
    if n_ok < 3:
        return f"S3_04 skipped: only {n_ok} first-exposure age groups with >= 3 mice (counts {grp_counts.to_dict()})"
    groups = [g for g in grp_counts.index if grp_counts[g] >= 3]
    b0 = b0[b0["grp"].isin(groups)]
    glabels, granges = [], []
    for g in groups:
        a = b0.loc[b0.grp == g, "age_wk_min"]
        glabels.append(f"{a.median():.0f}")  # tick label = group median (ranges in the manifest)
        granges.append(f"{a.min():.1f}-{a.max():.1f}")
    gx = {g: i for i, g in enumerate(groups)}
    n_mice = b0.groupby("sex")["Mouse"].nunique().to_dict()
    sex_counts = b0.groupby(["grp", "sex"], observed=True).size().unstack(1).fillna(0).astype(int)

    rng = np.random.default_rng(1)
    jit = rng.uniform(-0.18, 0.18, size=len(b0))
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.5), sharex=True)
    for ax, col in zip(axes.ravel(), OCC_COLS):
        for (sx), b in b0.groupby("sex"):
            xj = b["grp"].map(gx).astype(float) + jit[b0.index.get_indexer(b.index)]
            ax.scatter(xj, 100 * b[col], s=55, color=ps.SEX_COLORS[sx], alpha=0.55, linewidths=0, zorder=2)
            for g in groups:
                bb = b[b.grp == g]
                if len(bb) >= 3:
                    off = -0.08 if sx == "M" else 0.08
                    ax.errorbar(gx[g] + off, 100 * bb[col].mean(), yerr=100 * bb[col].sem(), color=ps.SEX_COLORS[sx],
                                marker="_", ms=22, mew=3.5, lw=ps.LW_LINE, capsize=0, zorder=5)
        ax.set_title(PANEL_TITLES[col], pad=6)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(glabels)
        ax.set_xlim(-0.6, len(groups) - 0.4)
        ax.set_ylim(bottom=0)
        ax.margins(y=0.1)
    for ax in axes[:, 0]:
        ax.set_ylabel("Occupancy (%)")
    handles = [Line2D([], [], marker="o", ls="none", ms=9, color=ps.SEX_COLORS[sx], alpha=0.7,
                      label=f"{SEX_LABEL[sx]} ({n_mice.get(sx, 0)} mice)") for sx in ["M", "F"]]
    handles.append(Line2D([], [], marker="_", ls="none", ms=18, mew=3.5, color=ps.DARK, label="mean ± SEM (≥ 3 mice)"))
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), handlelength=1.4, columnspacing=2.0)
    fig.tight_layout(rect=[0, 0, 1, 0.94], w_pad=1.5, h_pad=1.2)
    y0 = min(ax.get_position().y0 for ax in axes[1])  # one shared x label just under the tick labels
    fig.supxlabel("Age at first exposure (weeks, group median)", fontsize=ps.FS_LABEL, y=y0 - 0.075, va="top")
    path = finish(fig, "S3_04_first_exposure_by_age_group")

    gm = b0.groupby(["grp", "sex"], observed=True)[OCC_COLS].mean().mul(100).round(1)
    return {
        "id": "S3_04", "file": str(path), "title": "First-exposure state occupancy by age at first exposure",
        "size_in": "12 x 7.5",
        "description": (f"Retrain-0 (first 80-20 exposure) occupancy per mouse, grouped by age at the first 80-20 session "
                        f"(tick label = group median; group ranges {granges} wk; edges {FIRST_EXPOSURE_EDGES}), points colored by sex, horizontal bars = mean +/- SEM "
                        f"per sex where a group has >= 3 mice of that sex. n = {len(b0)} mice ({n_mice}). Marmoset thresholds."),
        "data_sources": [str(CACHE / "block_summary_marmoset.csv")],
        "key_numbers": [f"mice per group: {dict(zip(glabels, grp_counts[groups].tolist()))}; by sex: {sex_counts.to_dict(orient='index')}",
                        f"mean occupancy (%) by group x sex: {gm.reset_index().assign(grp=lambda d: d.grp.astype(str)).to_dict(orient='records')}"],
        "caveats": ["Age groups are the natural clusters of first-exposure age in this subset (cohorts started the task together), "
                    "so group = cohort/sex to a large extent: the 20 wk and 59-60 wk groups are KM males only.",
                    "Retrain-0 blocks include the first 80-20 sessions after 100-0 shaping, i.e. task acquisition, not steady-state behavior."],
    }


# ============================================================================
# main
# ============================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, nargs="+", default=[DEFAULT_DATA], help="one or more trial-level parquet/csv exports (default: local 37-mouse subset)")
    ap.add_argument("--thresholds", nargs="+", default=["marmoset", "mouse_calibrated"],
                    choices=["marmoset", "mouse_calibrated"], help="threshold sets to classify with (headline = marmoset)")
    ap.add_argument("--use-cache", action="store_true", help="skip classification; read cache/ written by a previous run")
    ap.add_argument("--skip-figures", action="store_true")
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    ps.apply()

    caches = {}
    if args.use_cache:
        for th in args.thresholds:
            caches[th] = load_cache(th)
    else:
        print("Loading trials ...")
        df = load_trials(args.data)
        print(f"Rolling features (window {ROLLING_WINDOW}, min_periods {MIN_PERIODS}) ...")
        t0 = time.time()
        df = add_rolling_features(df)
        print(f"  {time.time() - t0:.1f}s")
        for th in args.thresholds:
            print(f"Classifying with THRESHOLD_SETS['{th}'] ...")
            caches[th] = build_cache(df, th)

    manifest = {"section": "section3_lifespan", "part": "states", "script": str(Path(__file__).resolve()),
                "data": [str(p) for p in args.data], "hochbaum_helpers": HOCHBAUM_SOURCE, "figures": [], "not_built": [],
                "cache_files": sorted(str(p) for p in CACHE.glob("*")), "log": {}}
    if args.skip_figures:
        manifest["log"] = LOG
        (SEC / "manifest_states.json").write_text(json.dumps(manifest, indent=2, default=str))
        return

    head = "marmoset" if "marmoset" in caches else args.thresholds[0]
    df_h, bs_h = caches[head]
    print("S3_01 ..."); manifest["figures"].append(fig_s3_01(df_h, bs_h))
    print("S3_02 ..."); manifest["figures"].append(fig_s3_02(df_h))
    if "marmoset" in caches:
        print("S3_03 ..."); manifest["figures"].append(fig_s3_03(caches["marmoset"][1], "marmoset", "S3_03_occupancy_vs_age", "S3_03"))
    if "mouse_calibrated" in caches:
        print("S3_03b ..."); manifest["figures"].append(fig_s3_03(caches["mouse_calibrated"][1], "mouse_calibrated",
                                                                 "S3_03b_occupancy_vs_age_mouse_calibrated", "S3_03b"))
    print("S3_04 ...")
    r = fig_s3_04(bs_h)
    if isinstance(r, str):
        manifest["not_built"].append(r)
    else:
        manifest["figures"].append(r)
    manifest["log"] = LOG
    (SEC / "manifest_states.json").write_text(json.dumps(manifest, indent=2, default=str))
    print(f"wrote {SEC / 'manifest_states.json'}")


if __name__ == "__main__":
    main()
