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


def _ecdf_step(ax, values, **kwargs):
    """Empirical CDF as a step line: x = sorted values, y = i/n. Used in
    place of a mean+SEM/mean+std summary everywhere the underlying
    distribution is skewed enough that a single point-and-errorbar
    misrepresents it (block length, ITI, the null-simulation shift are
    all right-skewed or bounded, not roughly symmetric)."""
    x = np.sort(np.asarray(values))
    y = np.arange(1, len(x) + 1) / len(x)
    ax.step(x, y, where="post", **kwargs)


def plot_block_length_comparison(block_lengths, out_path):
    """PAPER-response candidate. Block-length CDF, 80-20 vs. 100-0, on the
    exact Fig 8 snapshots (comment 1's volatility check) -- a CDF shows
    the long tail directly instead of collapsing it into a mean/median."""
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    for cond in ["80-20", "100-0"]:
        values = block_lengths.loc[block_lengths["condition"] == cond, "block_length"].values
        _ecdf_step(ax, values, color=COND_COLORS[cond], linewidth=1.4, label=cond)
    ax.set_xlabel("block length (trials)", fontsize=FONTSIZE)
    ax.set_ylabel("cumulative fraction of blocks", fontsize=FONTSIZE)
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=FONTSIZE - 1, frameon=False, loc="lower right")
    clean_axes(ax)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_null_vs_observed_shift(per_sim_state_df, observed_shift_by_state, out_path, state_colors=None):
    """PAPER-response candidate. Per state: the FULL null-simulation shift
    distribution (100-0 minus 80-20 occupancy, agent strategy held fixed,
    one draw per sim) as a CDF, with the real observed shift marked as a
    vertical line in the same color -- the task-statistics null test
    (comment 2). Replaces a mean+/-std errorbar, which hides whether the
    null distribution is symmetric around its mean (several states'
    aren't)."""
    states = sorted(per_sim_state_df["state"].unique())
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    for state in states:
        color = (state_colors or {}).get(state, "#888888")
        null_shifts = per_sim_state_df.loc[per_sim_state_df["state"] == state, "shift"].values
        _ecdf_step(ax, null_shifts, color=color, linewidth=1.2, label=state)
        observed = observed_shift_by_state.get(state)
        if observed is not None:
            ax.axvline(observed, color=color, linewidth=1.2, linestyle="--", alpha=0.8)
    ax.axvline(0, color="gray", linewidth=0.6, zorder=0)
    ax.set_xlabel("occupancy shift, 100-0 minus 80-20\n(solid = null CDF, dashed = observed)", fontsize=FONTSIZE)
    ax.set_ylabel("cumulative fraction of null sims", fontsize=FONTSIZE)
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=FONTSIZE - 1.5, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    clean_axes(ax)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_iti_cdf_by_state(iti_timing_80, iti_timing_100, state_col, out_path, state_colors=None):
    """PAPER-response candidate. Trial-level ITI CDF per behavioral state,
    80-20 vs. 100-0 side by side (comment 3's independent-variable check).
    Replaces a mean+/-SEM point per state, which -- on data this skewed
    (a handful of very long ITIs pull the mean far above the bulk of the
    distribution) -- does not represent where most of a state's trials
    actually sit."""
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.0), sharey=True)
    for ax, label, d_timing in zip(axes, ["80-20", "100-0"], [iti_timing_80, iti_timing_100]):
        states = sorted(d_timing[state_col].unique())
        for state in states:
            color = (state_colors or {}).get(state, "#888888")
            values = d_timing.loc[d_timing[state_col] == state, "ITI"].values
            _ecdf_step(ax, values, color=color, linewidth=1.2, label=state)
        ax.set_xlabel("ITI (s)", fontsize=FONTSIZE)
        ax.set_title(label, fontsize=FONTSIZE, color=COND_COLORS[label])
        clean_axes(ax)
    axes[0].set_ylabel("cumulative fraction of trials", fontsize=FONTSIZE)
    axes[0].set_ylim(0, 1.02)
    axes[1].legend(fontsize=FONTSIZE - 1.5, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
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
