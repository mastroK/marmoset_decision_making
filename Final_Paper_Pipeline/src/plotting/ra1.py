"""Reviewer-response addition (RA1_exploration_states.ipynb, R1-C1/R2-1/R1-s).

PAPER-candidate panel (psychometric slope by state) follows this
project's established paired-comparison style exactly
(`fig8.py::plot_panel_a`'s per-animal scatter: grey connecting lines,
state-colored endpoints, significance label from `_sig_label`) since the
same 5 animals contribute a value to both states, same as Fig 8's
same-subject condition comparisons. LETTER-ONLY panels (reclassification
crosstab, sensitivity sweep) are simpler diagnostic renderings, not
manuscript-styled.

Consistency fix (2026-09-18): every function that colors by behavioral
state now takes a `state_colors` dict as an explicit, required argument
-- the project's own canonical `config["plotting"]["state_colors_v7"]`,
the same dict `fig7.py`/`fig8.py` use -- rather than this module's own
ad hoc hex constants (which did not match the paper's palette, and in
one case had Left/Right Bias's colors backwards relative to it). There is
no module-level color default; the caller (the notebook) is responsible
for passing the canonical palette, so a mismatch can't silently creep
back in. `GREY`/`FONTSIZE` remain module constants since they are not
state-semantic. Psychometric-curve panels also now share a fixed x-axis
range (`QDIFF_XLIM`) across every variant (unrestricted, circularity-band,
overlap-decomposition, |ΔQ|-matched, exploit, bias) so panels are visually
comparable, instead of each auto-ranging to its own subset's data.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .style import clean_axes, add_animal_legend

GREY = "#AAAAAA"
FONTSIZE = 8

QDIFF_XLIM = (-1.05, 1.05)
PCHOICE_YLIM = (-0.02, 1.02)
OCCUPANCY_YLIM = (0.0, 1.0)


def _sig_label(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "n.d."
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def plot_paired_slope_comparison(animal_df, states, paired_ttest_p, out_path, state_colors, animal_colors,
                                  state_col="Behavioral_State", xtick_labels=None,
                                  ylabel="choice-vs-ΔQ psychometric slope"):
    """General paired per-animal comparison (per-animal-colored connecting
    lines + state/tier-colored dots, plus mean +/- 95% CI horizontal bar)
    -- same visual grammar as `fig8.py::plot_panel_a`'s paired accuracy
    scatter, extended with per-animal line coloring (canonical
    `config["plotting"]["animal_colors"]`) so individual animals can be
    traced across the two conditions, not just grey lines. Takes any
    two-level `state_col` (state or tier label), not just
    Behavioral_State, so the same figure grammar covers e.g. the
    accuracy-tier overlap-decomposition check. `state_colors`/
    `animal_colors` are both required -- no ad hoc defaults.
    """
    state_a, state_b = states
    wide = animal_df.pivot(index="Animal_Name", columns=state_col, values="slope").dropna(
        subset=[state_a, state_b]
    )

    fig, ax = plt.subplots(figsize=(2.6, 2.6))
    x = np.array([0, 1])
    point_colors = [state_colors.get(state_a, GREY), state_colors.get(state_b, GREY)]
    for animal in wide.index:
        y = [wide.loc[animal, state_a], wide.loc[animal, state_b]]
        ax.plot(x, y, color=animal_colors.get(animal, GREY), linewidth=1.0, zorder=1)
        ax.scatter(x, y, color=point_colors, s=24, zorder=2, edgecolor="black", linewidth=0.4)
    add_animal_legend(ax, list(wide.index), animal_colors)

    means = [wide[state_a].mean(), wide[state_b].mean()]
    sems = [wide[state_a].sem(), wide[state_b].sem()]
    ax.errorbar(x, means, yerr=[1.96 * s for s in sems], fmt="none", ecolor="black", elinewidth=1.2, capsize=3, zorder=3)
    ax.scatter(x, means, color="black", marker="_", s=200, zorder=4)

    ax.axhline(0, color="black", linewidth=0.6, linestyle=":", alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(xtick_labels or [state_a, state_b], fontsize=FONTSIZE)
    ax.set_ylabel(ylabel, fontsize=FONTSIZE)
    ax.set_title(_sig_label(paired_ttest_p), fontsize=FONTSIZE + 1)
    ax.set_xlim(-0.4, 1.4)
    clean_axes(ax)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_psychometric_slope_by_state(animal_df, states, paired_ttest_p, out_path, state_colors, animal_colors):
    """PAPER candidate. Per-animal paired psychometric slope, Random vs.
    Directed Exploration -- thin wrapper over `plot_paired_slope_comparison`
    with this pair's original tick labels."""
    plot_paired_slope_comparison(
        animal_df, states, paired_ttest_p, out_path, state_colors, animal_colors,
        xtick_labels=["Random\nExploration", "Directed\nExploration"],
    )


def plot_psychometric_curves(curve_data, states, out_path, state_colors):
    """Empirical P(choice) vs. Q_diff, binned (per-animal bin means
    averaged across animals, mean +/- SEM markers), with a smooth logistic
    curve overlay (mean +/- SEM band across each animal's own fitted
    curve) -- one or more states overlaid on one axis. Takes
    `state_taxonomy_v7.psychometric_curve_by_state`'s output dict directly.
    `state_colors` is required (canonical palette or tier mapping, see
    `plot_paired_slope_comparison`). x-axis is fixed to `QDIFF_XLIM` and
    y-axis to `PCHOICE_YLIM` for every caller, so this and every other
    psychometric-curve panel in this notebook are directly comparable by
    eye rather than each auto-ranging to its own data.
    """
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    for state in states:
        color = state_colors.get(state, GREY)
        curve = curve_data[state]["curve"]
        if curve["x"]:
            x = np.array(curve["x"])
            y = np.array(curve["y_mean"])
            sem = np.array(curve["y_sem"])
            ax.plot(x, y, color=color, linewidth=1.4, zorder=2, label=state)
            if np.isfinite(sem).any():
                ax.fill_between(x, y - np.nan_to_num(sem), y + np.nan_to_num(sem), color=color, alpha=0.15,
                                 linewidth=0, zorder=1)
        binned = curve_data[state]["binned"]
        if not binned.empty:
            ax.errorbar(binned["bin_center"], binned["p_mean"], yerr=binned["p_sem"], fmt="o", color=color,
                         markersize=4, markeredgecolor="black", markeredgewidth=0.4, elinewidth=0.9, capsize=2,
                         zorder=3)

    ax.axhline(0.5, color="black", linewidth=0.6, linestyle=":", alpha=0.6)
    ax.axvline(0, color="black", linewidth=0.6, linestyle=":", alpha=0.6)
    ax.set_xlabel("ΔQ (Q_right − Q_left)", fontsize=FONTSIZE)
    ax.set_ylabel("P(choice = right)", fontsize=FONTSIZE)
    ax.set_xlim(*QDIFF_XLIM)
    ax.set_ylim(*PCHOICE_YLIM)
    ax.legend(fontsize=6.5, frameon=False, loc="best")
    clean_axes(ax)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_rolling_window_sensitivity(window_sweep_results, default_window, out_path, state_colors):
    """LETTER-ONLY. Random/Directed Exploration occupancy across rolling
    window sizes (window_3/5/7/10 keys), `default_window` marked with a
    dotted vertical line. y-axis fixed to `OCCUPANCY_YLIM` (occupancy is a
    proportion, so 0-1 is the natural, comparable range)."""
    windows = sorted(int(k.split("_")[1]) for k in window_sweep_results)
    fig, ax = plt.subplots(figsize=(3.0, 2.6))
    for state in ("Random Exploration", "Directed Exploration"):
        ys = [window_sweep_results[f"window_{w}"][state] for w in windows]
        ax.plot(windows, ys, "o-", color=state_colors.get(state, GREY), markersize=5, label=state)
    ax.axvline(default_window, color="black", linewidth=0.6, linestyle=":", alpha=0.6)
    ax.set_xticks(windows)
    ax.set_xlabel("rolling window (trials)", fontsize=FONTSIZE)
    ax.set_ylabel("occupancy (proportion)", fontsize=FONTSIZE)
    ax.set_ylim(*OCCUPANCY_YLIM)
    ax.legend(fontsize=6.5, frameon=False)
    clean_axes(ax)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_threshold_sensitivity_tornado(threshold_sweep_results, out_path, state_colors):
    """LETTER-ONLY. Ranks each swept threshold by how much it moves
    Directed Exploration occupancy away from baseline (max of the +/-25%
    perturbations' absolute change), horizontal bars sorted by magnitude --
    the summary view of `plot_threshold_sensitivity`'s per-threshold line
    panels."""
    keys = sorted({k.rsplit("__", 1)[0] for k in threshold_sweep_results if k != "baseline"})
    baseline = threshold_sweep_results["baseline"]["Directed Exploration"]

    rows = []
    for key in keys:
        minus = threshold_sweep_results[f"{key}__minus25pct"]["Directed Exploration"]
        plus = threshold_sweep_results[f"{key}__plus25pct"]["Directed Exploration"]
        max_abs_delta = max(abs(minus - baseline), abs(plus - baseline))
        rows.append((key, max_abs_delta))
    rows.sort(key=lambda r: r[1])

    fig, ax = plt.subplots(figsize=(3.6, 0.5 * len(rows) + 1.2))
    y = np.arange(len(rows))
    ax.barh(y, [r[1] for r in rows], color=state_colors.get("Directed Exploration", GREY),
             edgecolor="black", linewidth=0.6, height=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0].replace("_", " ") for r in rows], fontsize=FONTSIZE - 1)
    ax.set_xlabel("max |Δ Directed Exploration occupancy|\nunder ±25% perturbation", fontsize=FONTSIZE - 1)
    ax.set_xlim(0, OCCUPANCY_YLIM[1])
    clean_axes(ax)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_episode_length_histogram(episodes_df, states, out_path, state_colors, max_length=40):
    """PAPER candidate. Histogram of contiguous same-state episode
    lengths, one panel per state, capped at `max_length` (longer
    episodes pooled into the final bin) so a handful of very long
    episodes don't compress the rest of the histogram. Median marked
    with a dotted line."""
    fig, axes = plt.subplots(1, len(states), figsize=(3.0 * len(states), 2.6), sharey=True)
    if len(states) == 1:
        axes = [axes]
    bins = np.arange(1, max_length + 2)
    for ax, state in zip(axes, states):
        lengths = episodes_df.loc[episodes_df["state"] == state, "length"].to_numpy()
        capped = np.minimum(lengths, max_length)
        ax.hist(capped, bins=bins, color=state_colors.get(state, GREY), edgecolor="black", linewidth=0.4)
        ax.axvline(np.median(lengths), color="black", linewidth=0.8, linestyle=":")
        ax.set_title(f"{state}\nn={len(lengths):,} episodes, median={np.median(lengths):.0f}", fontsize=6.5)
        ax.set_xlabel(f"episode length (trials, capped {max_length})", fontsize=FONTSIZE - 1)
        clean_axes(ax)
    axes[0].set_ylabel("n episodes", fontsize=FONTSIZE)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_reclassification_crosstab(crosstab, out_path):
    """LETTER-ONLY. Heatmap of the original-vs-reordered state crosstab.
    `crosstab` should already have Unknown excluded (filtered by the
    caller before computing the crosstab) -- Unknown is a data-quality
    fallback (NaN accuracy/deviation), not a behavioral state, and
    contributes no informative content here (Unknown trials remain
    Unknown under both orderings)."""
    fig, ax = plt.subplots(figsize=(4.5, 4.0))
    mat = crosstab.values.astype(float)
    im = ax.imshow(mat, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(crosstab.columns)))
    ax.set_xticklabels(crosstab.columns, rotation=45, ha="right", fontsize=FONTSIZE - 1)
    ax.set_yticks(range(len(crosstab.index)))
    ax.set_yticklabels(crosstab.index, fontsize=FONTSIZE - 1)
    ax.set_xlabel("Reordered (Directed-before-Random)", fontsize=FONTSIZE)
    ax.set_ylabel("Original ordering", fontsize=FONTSIZE)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if mat[i, j] > 0:
                ax.text(j, i, f"{int(mat[i, j])}", ha="center", va="center", fontsize=6,
                        color="white" if mat[i, j] > mat.max() * 0.5 else "black")
    fig.colorbar(im, ax=ax, shrink=0.8, label="n trials")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_threshold_sensitivity(threshold_sweep_results, out_path, state_colors):
    """LETTER-ONLY. Random/Directed Exploration occupancy at baseline vs.
    +/-25% perturbation, one small panel per swept threshold key. y-axis
    fixed to `OCCUPANCY_YLIM`."""
    keys = sorted({k.rsplit("__", 1)[0] for k in threshold_sweep_results if k != "baseline"})
    fig, axes = plt.subplots(1, len(keys), figsize=(2.2 * len(keys), 2.4), sharey=True)
    if len(keys) == 1:
        axes = [axes]

    baseline = threshold_sweep_results["baseline"]
    for ax, key in zip(axes, keys):
        minus = threshold_sweep_results[f"{key}__minus25pct"]
        plus = threshold_sweep_results[f"{key}__plus25pct"]
        for state in ("Random Exploration", "Directed Exploration"):
            ys = [minus[state], baseline[state], plus[state]]
            ax.plot([0, 1, 2], ys, "o-", color=state_colors.get(state, GREY), markersize=4, label=state)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["-25%", "base", "+25%"], fontsize=6)
        ax.set_title(key.replace("_", " "), fontsize=6)
        ax.set_ylim(*OCCUPANCY_YLIM)
        clean_axes(ax)
    axes[0].set_ylabel("occupancy (proportion)", fontsize=FONTSIZE)
    axes[0].legend(fontsize=6, frameon=False)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_slope_dissociation_across_sweep(sweep_slope_results, setting_order, out_path, state_colors):
    """PAPER candidate. Random/Directed choice-vs-ΔQ slope (mean +/- 95%
    CI ribbon) at every sensitivity-sweep setting in `setting_order`.
    Settings where `sweep_slope_results[setting]["estimable"]` is False
    (e.g. window=3, where Directed Exploration occupancy is 0 and the
    criterion cannot fire) are shown as a gap with a "n.e." (not
    estimable) annotation, distinct from a real zero/overlapping slope.
    """
    x = np.arange(len(setting_order))
    fig, ax = plt.subplots(figsize=(0.55 * len(setting_order) + 1.5, 3.0))

    for state, key_prefix in (("Random Exploration", "random"), ("Directed Exploration", "directed")):
        color = state_colors.get(state, GREY)
        xs_est, means, los, his = [], [], [], []
        for xi, setting in zip(x, setting_order):
            row = sweep_slope_results[setting]
            if not row.get("estimable", False):
                continue
            xs_est.append(xi)
            means.append(row[f"{key_prefix}_slope"])
            los.append(row[f"{key_prefix}_ci_low"])
            his.append(row[f"{key_prefix}_ci_high"])
        xs_est, means, los, his = map(np.array, (xs_est, means, los, his))
        ax.plot(xs_est, means, "o-", color=color, markersize=4, linewidth=1.2, label=state, zorder=2)
        ax.fill_between(xs_est, los, his, color=color, alpha=0.2, linewidth=0, zorder=1)

    for xi, setting in zip(x, setting_order):
        if not sweep_slope_results[setting].get("estimable", False):
            ax.annotate("n.e.", (xi, 0), ha="center", va="center", fontsize=6, color="#888888", rotation=90)

    ax.axhline(0, color="black", linewidth=0.6, linestyle=":", alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(setting_order, rotation=60, ha="right", fontsize=6)
    ax.set_ylabel("choice-vs-ΔQ psychometric slope", fontsize=FONTSIZE)
    ax.legend(fontsize=6.5, frameon=False)
    clean_axes(ax)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
