"""Reviewer-response addition (RA7_100_0_vs_80_20_validity.ipynb, R1/R2 on
Fig 8's 80-20 vs. 100-0 comparison): task-comparison confound, task-
statistics null, and non-defining-variable validation figures.
"""

import numpy as np
import matplotlib.pyplot as plt

from .style import clean_axes

COL_8020 = "#4878CF"
COL_1000 = "#D65F5F"
COND_COLORS = {"80-20": COL_8020, "100-0": COL_1000}
FONTSIZE = 8


def plot_block_length_comparison(block_lengths, out_path):
    """PAPER-response candidate. Block-length distribution, 80-20 vs.
    100-0, on the exact Fig 8 snapshots (comment 1's volatility check)."""
    fig, ax = plt.subplots(figsize=(3.2, 2.8))
    conditions = ["80-20", "100-0"]
    data = [block_lengths.loc[block_lengths["condition"] == c, "block_length"].values for c in conditions]
    parts = ax.violinplot(data, showmedians=True)
    for i, body in enumerate(parts["bodies"]):
        body.set_facecolor(COND_COLORS[conditions[i]])
        body.set_alpha(0.6)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(conditions, fontsize=FONTSIZE)
    ax.set_ylabel("block length (trials)", fontsize=FONTSIZE)
    clean_axes(ax)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_null_vs_observed_shift(null_shift_df, out_path):
    """PAPER-response candidate. Per state: null-simulation shift
    distribution (100-0 minus 80-20 occupancy, agent strategy held fixed)
    vs. the real observed shift -- the task-statistics null test
    (comment 2)."""
    states = null_shift_df["state"].tolist()
    fig, ax = plt.subplots(figsize=(1.0 * len(states) + 1.5, 2.8))
    x = np.arange(len(states))
    ax.errorbar(x, null_shift_df["null_mean_shift"], yerr=null_shift_df["null_std_shift"],
                fmt="o", color="#888888", markersize=5, capsize=3, label="null (fixed strategy)")
    ax.scatter(x, null_shift_df["observed_shift"], color="black", marker="D", s=32, zorder=3, label="observed")
    for i, row in null_shift_df.iterrows():
        ax.annotate(f"p={row['p_empirical']:.3g}", (i, row["observed_shift"]),
                    textcoords="offset points", xytext=(6, 4), fontsize=6)
    ax.axhline(0, color="gray", linewidth=0.6, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels(states, fontsize=FONTSIZE - 1, rotation=30, ha="right")
    ax.set_ylabel("occupancy shift\n(100-0 minus 80-20)", fontsize=FONTSIZE)
    ax.legend(fontsize=FONTSIZE - 1, frameon=False, loc="best")
    clean_axes(ax)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_iti_by_state(iti_summary_80, iti_summary_100, state_col, out_path):
    """PAPER-response candidate. Mean +/- SEM ITI per behavioral state,
    80-20 vs. 100-0 side by side (comment 3's independent-variable check)."""
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.8), sharey=True)
    for ax, label, summary in zip(axes, ["80-20", "100-0"], [iti_summary_80, iti_summary_100]):
        summary = summary.sort_values("mean")
        y = np.arange(len(summary))
        ax.errorbar(summary["mean"], y, xerr=summary["sem"], fmt="o", color=COND_COLORS[label],
                    markersize=5, capsize=3)
        ax.set_yticks(y)
        ax.set_yticklabels(summary[state_col], fontsize=FONTSIZE - 1)
        ax.set_xlabel("ITI (s)", fontsize=FONTSIZE)
        ax.set_title(label, fontsize=FONTSIZE, color=COND_COLORS[label])
        clean_axes(ax)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_bout_hazard_by_state(hazard_summary, state_col, out_path, state_colors=None):
    """PAPER-response candidate. Bout-termination hazard vs. bout
    position, one line per behavioral state (comment 3's second
    independent-variable check)."""
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    states = hazard_summary[state_col].unique()
    for state in states:
        sub = hazard_summary[hazard_summary[state_col] == state].sort_values("Bout_Position")
        color = (state_colors or {}).get(state)
        ax.errorbar(sub["Bout_Position"], sub["hazard_mean"], yerr=sub["hazard_sem"],
                    fmt="o-", markersize=4, capsize=2, linewidth=1.0, label=state, color=color)
    ax.set_xlabel("bout position (trials since last switch)", fontsize=FONTSIZE)
    ax.set_ylabel("P(switch on next trial)", fontsize=FONTSIZE)
    ax.legend(fontsize=FONTSIZE - 1.5, frameon=False, loc="best")
    clean_axes(ax)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
