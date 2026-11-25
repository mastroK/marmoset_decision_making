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


def plot_order_control(occ_by_cell, states, out_path, state_colors=None):
    """PAPER-response candidate (addendum 2026-10-23, curriculum-order control).
    Per state, each animal's occupancy in its pre-2026 uncued 80-20 block, its
    2026 100-0 block and its 2026 80-20 block (thin line per animal; bold =
    mean +/- SEM, in the state's colour). If the two 80-20 blocks match, time,
    practice and age do not move the states, so the 100-0 difference is the
    reward condition rather than the June-before-August order of the 2026
    cohort."""
    labels = list(occ_by_cell)
    axes = np.atleast_1d(plt.subplots(1, len(states), figsize=(1.45 * len(states) + 0.4, 2.5))[1])
    fig = axes[0].figure
    x = np.arange(len(labels))
    for ax, state in zip(axes, states):
        color = (state_colors or {}).get(state, "#444444")
        vals = np.vstack([occ_by_cell[lab][state].values for lab in labels])  # cells x animals
        for j in range(vals.shape[1]):
            ax.plot(x, vals[:, j], color=color, alpha=0.35, linewidth=0.8, marker="o", markersize=2.5)
        mean = vals.mean(axis=1)
        sem = vals.std(axis=1, ddof=1) / np.sqrt(vals.shape[1])
        ax.errorbar(x, mean, yerr=sem, color=color, linewidth=1.8, marker="o", markersize=4, capsize=2, zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels([lab.replace(" (", "\n(") for lab in labels], fontsize=FONTSIZE - 1.5)
        ax.set_xlim(-0.4, len(labels) - 0.6)
        ax.set_title(state, fontsize=FONTSIZE, color=color)
        ax.tick_params(labelsize=FONTSIZE - 1)
        clean_axes(ax)
    axes[0].set_ylabel("fraction of trials", fontsize=FONTSIZE)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def _real_vs_frozen_panel(ax, real, frozen, metric, conditions, color, p_by_cond):
    """One measure across `conditions`: thin line per animal (real data), bold = mean +/- SEM, grey
    dashed = mean of what each animal's frozen 80-20 policy produces on that condition's schedule
    (anchored at the animal's real 80-20 value). * = real change differs from the frozen-policy
    change (two-sided, p < 0.05)."""
    x = np.arange(len(conditions))
    vals = np.vstack([real[c][metric].values for c in conditions])  # conditions x animals
    for j in range(vals.shape[1]):
        ax.plot(x, vals[:, j], color=color, alpha=0.35, linewidth=0.7, marker="o", markersize=2)
    ok = np.isfinite(vals)
    mean = np.nanmean(vals, axis=1)
    sem = np.nanstd(vals, axis=1, ddof=1) / np.sqrt(ok.sum(axis=1))
    ax.errorbar(x, mean, yerr=sem, color=color, linewidth=1.6, marker="o", markersize=3.5, capsize=1.5, zorder=3)
    fz = np.array([np.nanmean(frozen[c][metric].values) for c in conditions])
    ax.plot(x, fz, color="#555555", linestyle="--", linewidth=1.1, marker="o", markersize=3.5,
            markerfacecolor="white", zorder=4)
    top = np.nanmax(np.concatenate([vals.ravel(), fz]))
    for i, c in enumerate(conditions):
        p = p_by_cond.get(c, np.nan)
        if np.isfinite(p) and p < 0.05:
            ax.text(i, top, "*", ha="center", va="bottom", fontsize=FONTSIZE + 1)
    ax.set_xticks(x)
    ax.set_xticklabels(conditions, fontsize=FONTSIZE - 1)
    ax.set_xlim(-0.35, len(conditions) - 0.65)
    ax.tick_params(labelsize=FONTSIZE - 1)
    clean_axes(ax)


def plot_kmeans_condition_shift(real, frozen, profiles, p_values, beyond, out_path, state_colors,
                                animal_colors=None, conditions=("80-20", "90-10", "100-0"), title=None):
    """PAPER-response candidate (Section 7, 2026-10-23): Fig 6's fixed K-Means clusters across
    80-20, 90-10 and 100-0, each condition compared with what the animal's own frozen 80-20 policy
    produces on that condition's real schedule.

    real / frozen: {condition: DataFrame animals x metric}; frozen[base] equals real[base].
    profiles: cluster centroids (clusters x features, real units), used to name each cluster.
    p_values: {condition: {metric: p_two_sided}}.
    beyond: list of (metric, panel title, y label) for the bottom row, which plots per animal the
    real change minus the frozen-policy change (both relative to 80-20).

    A: occupancy of each cluster. B: behaviour inside each cluster (bout length; win-stay and
    lose-switch on trials that follow a trial in that cluster). C: what the animals change beyond
    the frozen policy."""
    conditions = list(conditions)
    clusters = list(profiles.index)
    rows = [("occupancy", "fraction of trials"), ("bout length", "bout length (trials)"),
            ("win-stay", "win-stay"), ("lose-switch", "lose-switch")]
    n_col = len(clusters)
    fig = plt.figure(figsize=(1.75 * n_col + 0.4, 2.0 * (len(rows) + 1) + 0.5))
    gs = fig.add_gridspec(len(rows) + 1, n_col, hspace=0.75, wspace=0.45)
    for r, (measure, ylabel) in enumerate(rows):
        for k, cl in enumerate(clusters):
            ax = fig.add_subplot(gs[r, k])
            metric = f"{measure} | {cl}"
            color = state_colors.get(cl, "#444444")
            _real_vs_frozen_panel(ax, real, frozen, metric, conditions, color,
                                  {c: p_values.get(c, {}).get(metric, np.nan) for c in conditions})
            if r == 0:
                pr = profiles.loc[cl]
                ax.set_title(f"{cl}\naccuracy {pr['Rolling_Accuracy']:.2f}, switch rate {pr['Rolling_Switch_Rate']:.2f}\n"
                             f"side bias {pr['Signed_Deviation']:+.2f}".replace("-0.00", "0.00"), fontsize=FONTSIZE - 0.5, color=color)
            if k == 0:
                ax.set_ylabel(ylabel, fontsize=FONTSIZE)
            if r == 0 and k == 0:
                ax.text(-0.55, 1.45, "A  cluster occupancy", transform=ax.transAxes, fontsize=FONTSIZE + 1, fontweight="bold")
            if r == 1 and k == 0:
                ax.text(-0.55, 1.18, "B  behaviour inside each cluster", transform=ax.transAxes, fontsize=FONTSIZE + 1, fontweight="bold")
    base, targets = conditions[0], conditions[1:]
    for k, (metric, ttl, ylabel) in enumerate(beyond):
        ax = fig.add_subplot(gs[len(rows), k])
        animals = list(real[base].index)
        added = np.vstack([(real[c][metric] - frozen[c][metric]).reindex(animals).values for c in targets])  # targets x animals
        x = np.arange(len(targets))
        for j, a in enumerate(animals):
            col = (animal_colors or {}).get(a, "#777777")
            ax.plot(x, added[:, j], color=col, linewidth=0.8, marker="o", markersize=3, alpha=0.8, label=a)
        ax.bar(x, np.nanmean(added, axis=1), width=0.5, color="none", edgecolor="black", linewidth=1.0, zorder=3)
        ax.axhline(0, color="#999999", linestyle="--", linewidth=0.7)
        lo, hi = np.nanmin(added), np.nanmax(added)
        for i, c in enumerate(targets):
            n_same = int(np.sum(np.sign(added[i]) == np.sign(np.nanmean(added[i]))))
            p = p_values.get(c, {}).get(metric, np.nan)
            ax.text(i, 0.97, f"{n_same}/{len(animals)}" + (" *" if np.isfinite(p) and p < 0.05 else ""),
                    ha="center", va="top", fontsize=FONTSIZE - 1.5, transform=ax.get_xaxis_transform())
        lo, hi = min(lo, 0), max(hi, 0)
        ax.set_ylim(lo - 0.1 * (hi - lo), hi + 0.3 * (hi - lo))
        ax.set_xticks(x)
        ax.set_xticklabels(targets, fontsize=FONTSIZE - 1)
        ax.set_xlim(-0.5, len(targets) - 0.5)
        ax.set_title(ttl, fontsize=FONTSIZE - 0.5)
        ax.set_ylabel(ylabel, fontsize=FONTSIZE - 1)
        ax.tick_params(labelsize=FONTSIZE - 1)
        clean_axes(ax)
        if k == 0:
            ax.text(-0.55, 1.3, "C  beyond the frozen policy: real change minus frozen-policy change, vs 80-20",
                    transform=ax.transAxes, fontsize=FONTSIZE + 1, fontweight="bold")
    if len(beyond) < n_col:
        ax = fig.add_subplot(gs[len(rows), n_col - 1]); ax.axis("off")
        ax.plot([], [], color="#444444", marker="o", linewidth=1.6, label="real, mean ± SEM")
        ax.plot([], [], color="#444444", alpha=0.35, marker="o", markersize=2, linewidth=0.7, label="real, one animal")
        ax.plot([], [], color="#555555", linestyle="--", marker="o", markerfacecolor="white", label="frozen 80-20 policy, mean")
        for a in real[base].index:
            ax.plot([], [], color=(animal_colors or {}).get(a, "#777777"), marker="o", markersize=3, linewidth=0.8, label=a)
        ax.legend(fontsize=FONTSIZE - 1.5, frameon=False, loc="center left", bbox_to_anchor=(0.25, 0.5),
                  title="* real ≠ frozen (p < 0.05)\nC: one line per animal;\nn/5 = animals in the\nmean's direction", title_fontsize=FONTSIZE - 1.5)
    if title:
        fig.suptitle(title, fontsize=FONTSIZE + 1, y=0.955)
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
