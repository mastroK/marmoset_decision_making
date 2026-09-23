"""
Trials-per-session throughput + total trial counts across the 3 named
task stages of the training pipeline: Visual Discrimination Task (VDT),
VDT-with-reversal, and 2ABT. Self-contained -- reads directly from the
raw Drive merge, writes only into this analysis's own directory. Not
part of Final_Paper_Pipeline (Reversal-only scope) or
cross_species_comparison (mouse-specific).

TASK DEFINITION (confirmed with user 2026-09-23 -- the raw merge's
Task_Type column alone is not self-explanatory, and the project's own
code uses "VDT"/"VDT-reversal" informally for specific Task_Type/
prob_Condition slices, e.g. criterion.py's "deterministic VDT-reversal"
comment for WhereTask/100-0):
    VDT            = Task_Type == "WhatTask"                     (all prob_Condition)
    VDT-reversal   = Task_Type == "WhereTask" & prob_Condition == "100-0"
    2ABT           = Task_Type == "Reversal"  & prob_Condition in {"80-20", "90-10"}

Excludes one known data bug (preprocessing/python/README.md): 710 trials
under the animal name "Griffin_Visual_Discrimination_Task_NoInitiation"
are a mislabeled duplicate of real animal "Griffin" (an over-greedy
filename-parsing bug baked into one old converted CSV) -- dropped here,
not counted as a 5th "animal".

No cohort restriction: unlike Final_Paper_Pipeline/RA6/RA7 (which are
scoped to the 5-animal 2ABT cohort), this is a colony-wide training-
funnel overview, so every real animal with trials in each task slice is
included, whichever animals those happen to be for that task.
"""

import os
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["svg.fonttype"] = "none"  # real, editable <text>, not glyph outlines
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

MERGED_DATA_PATH = (
    "/Users/kevinmastro/Library/CloudStorage/GoogleDrive-kmastro@broadinstitute.org/"
    "Shared drives/Broad Marmoset/2-Experiments/5 - Monkey Logic Task/2 - Raw Data/"
    "Merged_Data/preprocessed_master_merged_data_with_metadata_20260918.csv"
)
BUGGY_ANIMAL_NAME = "Griffin_Visual_Discrimination_Task_NoInitiation"

TASK_COLOR = {
    "VDT": "#8e44ad",
    "VDT-reversal": "#2980b9",
    "2ABT": "#16a085",
}
TASKS = ["VDT", "VDT-reversal", "2ABT"]
FONTSIZE = 10
MIN_SESSIONS_STABLE = 5  # matches this project's own established convention
                          # (analyses/RA6_9010_vs_8020, RA6 epoch_level_tests):
                          # below this, a per-animal mean is a leverage point,
                          # not a stable estimate -- flagged, not dropped.


def _clean(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def load_task_slices():
    usecols = ["Animal_Name", "Session_ID", "prob_Condition", "Task_Type"]
    df = pd.read_csv(MERGED_DATA_PATH, usecols=usecols, low_memory=False)
    df = df[df["Animal_Name"] != BUGGY_ANIMAL_NAME]

    slices = {
        "VDT": df[df["Task_Type"] == "WhatTask"],
        "VDT-reversal": df[(df["Task_Type"] == "WhereTask") & (df["prob_Condition"] == "100-0")],
        "2ABT": df[(df["Task_Type"] == "Reversal") & (df["prob_Condition"].isin(["80-20", "90-10"]))],
    }
    return slices


def per_animal_trials_per_session(task_df):
    """One row per animal: n_sessions, n_trials, mean/median trials per
    session (mean of PER-SESSION trial counts, i.e. each session weighted
    equally regardless of animal -- not total_trials/total_sessions
    pooled, which would let animals with more sessions dominate)."""
    per_session = task_df.groupby(["Animal_Name", "Session_ID"]).size().rename("n_trials").reset_index()
    out = per_session.groupby("Animal_Name").agg(
        n_sessions=("Session_ID", "nunique"),
        n_trials=("n_trials", "sum"),
        mean_trials_per_session=("n_trials", "mean"),
        median_trials_per_session=("n_trials", "median"),
    ).reset_index()
    out["unstable"] = out["n_sessions"] < MIN_SESSIONS_STABLE
    return out.sort_values("Animal_Name")


def plot_overview(per_animal_by_task, totals_df, out_path, seed=42):
    rng = np.random.default_rng(seed)
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(8.2, 4.0))

    x = np.arange(len(TASKS))
    any_unstable = False
    for xi, task in zip(x, TASKS):
        d = per_animal_by_task[task]
        vals = d["mean_trials_per_session"].values
        mean = vals.mean()
        sem = vals.std(ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else 0.0
        axL.bar(xi, mean, width=0.55, color=TASK_COLOR[task], alpha=0.30, edgecolor=TASK_COLOR[task],
                linewidth=1.4, zorder=2)
        axL.errorbar(xi, mean, yerr=sem, color=TASK_COLOR[task], capsize=4, elinewidth=1.4, zorder=3)
        jitter = rng.normal(0, 0.06, len(vals))
        stable_mask = ~d["unstable"].values
        any_unstable = any_unstable or (~stable_mask).any()
        axL.scatter((xi + jitter)[stable_mask], vals[stable_mask], color=TASK_COLOR[task], edgecolor="black",
                    linewidth=0.4, s=36, alpha=0.9, zorder=4)
        axL.scatter((xi + jitter)[~stable_mask], vals[~stable_mask], facecolors="none",
                    edgecolor=TASK_COLOR[task], linewidth=1.1, s=36, alpha=0.9, zorder=4)
    axL.set_xticks(x)
    axL.set_xticklabels(TASKS, fontsize=FONTSIZE)
    axL.set_ylabel("Trials per session\n(mean across sessions, one dot per animal)", fontsize=FONTSIZE)
    title = "Daily throughput"
    axL.set_title(title, fontsize=FONTSIZE + 1)
    axL.set_xlim(-0.6, len(TASKS) - 0.4)
    axL.tick_params(axis="y", labelsize=FONTSIZE - 1)
    if any_unstable:
        axL.text(0.02, 0.02, f"open circle = animal with\n<{MIN_SESSIONS_STABLE} sessions", transform=axL.transAxes,
                  fontsize=FONTSIZE - 3, va="bottom", ha="left", style="italic", color="dimgray")
    _clean(axL)

    bars = axR.bar(x, totals_df["n_trials"], width=0.55,
                    color=[TASK_COLOR[t] for t in TASKS], alpha=0.85, edgecolor="black", linewidth=0.6)
    for xi, task in zip(x, TASKS):
        row = totals_df.loc[totals_df["task"] == task].iloc[0]
        axR.text(xi, row["n_trials"], f"{int(row['n_trials']):,} trials\n{int(row['n_sessions']):,} sessions\n"
                                       f"n={int(row['n_animals'])} animals",
                  ha="center", va="bottom", fontsize=FONTSIZE - 2)
    axR.set_xticks(x)
    axR.set_xticklabels(TASKS, fontsize=FONTSIZE)
    axR.set_ylabel("Total trials collected", fontsize=FONTSIZE)
    axR.set_title("Total data collected", fontsize=FONTSIZE + 1)
    axR.set_ylim(0, totals_df["n_trials"].max() * 1.32)
    axR.tick_params(axis="y", labelsize=FONTSIZE - 1)
    _clean(axR)

    fig.suptitle("Task pipeline: Visual Discrimination → VDT-reversal → 2ABT", fontsize=FONTSIZE + 1, y=1.03)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.savefig(out_path.replace(".svg", ".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)


def main():
    slices = load_task_slices()

    per_animal_by_task = {}
    totals_rows = []
    for task in TASKS:
        d = per_animal_trials_per_session(slices[task])
        d.insert(0, "task", task)
        per_animal_by_task[task] = d
        totals_rows.append(dict(
            task=task,
            n_animals=int(d["Animal_Name"].nunique()),
            n_sessions=int(d["n_sessions"].sum()),
            n_trials=int(d["n_trials"].sum()),
            mean_trials_per_session_across_animals=float(d["mean_trials_per_session"].mean()),
        ))
        print(f"=== {task} ===")
        print(d.round(2).to_string(index=False))
        print()

    totals_df = pd.DataFrame(totals_rows)
    print("=== Totals ===")
    print(totals_df.round(2).to_string(index=False))

    per_animal_all = pd.concat(per_animal_by_task.values(), ignore_index=True)
    per_animal_all.to_csv(os.path.join(HERE, "per_animal_trials_by_task.csv"), index=False)
    totals_df.to_csv(os.path.join(HERE, "task_totals.csv"), index=False)

    out_path = os.path.join(FIG_DIR, "trials_per_session_and_total_by_task.svg")
    plot_overview(per_animal_by_task, totals_df, out_path)
    print(f"\nSaved: {out_path} (+ .png)")
    print(f"Saved: per_animal_trials_by_task.csv, task_totals.csv")


if __name__ == "__main__":
    main()
