"""Panel rendering for Figure 1, stage 2 (panels e-f: ITI distributions,
performance vs. ITI; plus the long-break check, not a submitted panel).

Restyled 2026-11-20 (panels e, f) to reproduce the SUBMITTED Figure 1 (v11 forSUB
page 1): source drawing code from _source_archive/by_figure/Fig1/04_LocationBasedShifting.ipynb
plus the Illustrator edits, axes at the submitted sizes (config fig1.panel_axes_in).

- plot_iti_ridge <- the standalone ridge-plot cell (In[18], 'ITI_Distributions_ridge.svg').
- plot_iti_performance <- the standalone "Performance vs ITI - Standalone with
  Individual Animals" cell (In[19], 'Performance_vs_ITI_All_Animals.svg'): grey
  bars +/- SEM over all trials and one 'o-' line per animal (lines restored
  2026-11-19 per the legend; the submitted page showed the animal dots only).
- plot_long_break_performance <- CELL 11's Panel D. Not a panel of the submitted
  figure; left as it was (not restyled).

Only the drawing changed; values and Source Data tables are unchanged.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .style import clean_axes, mean_with_error, fixed_axes
from .fig1 import CHANCE_GREY, CHANCE_DASHES
from ..io.source_data import record
from ..features.history_encoding import sort_animals


def plot_iti_ridge(df_timing_filtered, config, out_path):
    """Panel e as submitted (standalone ridge-plot cell, In[18], + Illustrator):
    one density ridge per animal (alpha 0.5, thin black outline), its median as a
    vertical line in the animal colour; y label 'ITI density per animal', no left
    spine, x 0-15 s. Ridges are stacked bottom-up in config animal_order."""
    p = config["plotting"]
    fontsize = p["fontsize"]
    animal_colors = p["animal_colors"]
    w, h = config["fig1"]["panel_axes_in"]["e"]
    fig, ax = fixed_axes(w, h, left=0.4)
    offset_scale = 0.15
    animals = sort_animals(df_timing_filtered["Animal_Name"].unique(), p["animal_order"])

    ridge_frames = []
    for idx, animal in enumerate(animals):
        data = df_timing_filtered[df_timing_filtered["Animal_Name"] == animal]["ITI"].values
        counts, bins = np.histogram(data, bins=50, range=(0, 50), density=True)
        bin_centers = (bins[:-1] + bins[1:]) / 2
        baseline = idx * offset_scale
        ax.fill_between(bin_centers, baseline, baseline + counts, color=animal_colors.get(animal, "#888"),
                        alpha=0.5, edgecolor="black", linewidth=0.3)
        median_iti = np.median(data)
        ax.plot([median_iti, median_iti], [baseline, baseline + counts.max()],
                color=animal_colors.get(animal, "#888"), linestyle="-", linewidth=2, alpha=0.8)
        ridge_frames.append(pd.DataFrame({
            "animal": animal, "bin_center_s": bin_centers, "density": counts,
            "baseline_offset": baseline, "median_iti_s": median_iti, "n_trials": len(data),
        }))

    record(out_path, pd.concat(ridge_frames, ignore_index=True) if ridge_frames else None,
           note="One row per animal x 1-s ITI bin (0-50 s); density is the normalised histogram height drawn above baseline_offset, median_iti_s the animal's median ITI (vertical line)")
    ax.set_xlabel("intertrial interval (secs)", fontsize=fontsize, labelpad=1)
    ax.set_ylabel("ITI density per animal", fontsize=fontsize)
    ax.set_xlim(0, 15)
    ax.set_xticks(range(0, 15, 2))
    ax.set_yticks([])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="x", labelsize=fontsize, length=p["tick_length"])
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_iti_performance(iti_performance, animal_iti_performance, config, out_path):
    """Panel f in the submitted style (standalone "Performance vs ITI" cell, In[19]):
    grey bars = accuracy over all trials in each ITI bin (alpha 0.5, black edge)
    with black SEM bars, and one line with dots per animal ('o-', animal colour,
    alpha 0.7). The per-animal lines are drawn as in the source code (restored
    2026-11-19; the submitted page showed the dots only)."""
    p = config["plotting"]
    fontsize = p["fontsize"]
    lw = p["line_width"]
    animal_colors = p["animal_colors"]
    iti_labels = list(iti_performance["ITI_bin"])
    w, h = config["fig1"]["panel_axes_in"]["f"]
    fig, ax = fixed_axes(w, h)
    x_pos = np.arange(len(iti_performance))

    ax.bar(x_pos, iti_performance["accuracy"], 0.8, color="gray", alpha=0.5, edgecolor="black", linewidth=lw,
           zorder=1)
    ax.errorbar(x_pos, iti_performance["accuracy"], yerr=iti_performance["sem"], fmt="none", color="black",
                linewidth=lw, capsize=3, capthick=lw, zorder=2)

    plotted_animals = []
    for animal in sort_animals(animal_iti_performance["animal"].unique(), p["animal_order"]):
        animal_data = animal_iti_performance[animal_iti_performance["animal"] == animal]
        if len(animal_data) >= 3:
            x_positions = [iti_labels.index(b) for b in animal_data["ITI_bin"] if b in iti_labels]
            y_values = animal_data["accuracy"].values[:len(x_positions)]
            ax.plot(x_positions, y_values, "o-", color=animal_colors.get(animal, "#888"),
                    linewidth=1.5, markersize=5, alpha=0.7, zorder=3)
            plotted_animals.append(animal)

    record(out_path, iti_performance, suffix="group_mean",
           note="One row per ITI bin; accuracy/sem/n are the trial-level mean, SEM and trial count (grey bar +/- SEM)")
    record(out_path, animal_iti_performance[animal_iti_performance["animal"].isin(plotted_animals)], suffix="animals",
           note="One row per animal x ITI bin (coloured lines and dots); accuracy is that animal's mean accuracy on trials in the bin")
    ax.axhline(0.5, color=CHANCE_GREY, linestyle=(0, CHANCE_DASHES), linewidth=1.2, zorder=4)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(iti_performance["ITI_bin"], rotation=30, ha="right", rotation_mode="anchor")
    ax.set_ylabel("accuracy", fontsize=fontsize)
    ax.set_xlabel("intertrial interval", fontsize=fontsize, labelpad=1)
    ax.set_ylim(0.4, 1.0)
    ax.set_yticks([0.4, 0.6, 0.8, 1.0])
    ax.set_xlim(-0.6, len(x_pos) - 0.4)
    clean_axes(ax)
    ax.tick_params(axis="both", labelsize=fontsize, length=p["tick_length"])
    ax.grid(axis="y", alpha=0.3, linestyle=":", linewidth=lw)
    ax.set_axisbelow(True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_long_break_performance(break_result, long_break_threshold, config, out_path):
    """Ported from CELL 11's Panel D, lines 1310-1364."""
    fontsize = config["plotting"]["fontsize"]
    lw = config["plotting"]["line_width"]
    tick_length = config["plotting"]["tick_length"]
    trial_level = break_result["trial_level"]

    fig, ax = plt.subplots(figsize=(5, 4))
    labels = [f"Short ITI\n(<{long_break_threshold}s)", f"Long ITI\n(≥{long_break_threshold}s)"]
    row_false = trial_level[trial_level["Long_Break"] == False].iloc[0]
    row_true = trial_level[trial_level["Long_Break"] == True].iloc[0]
    accs = [row_false["accuracy"], row_true["accuracy"]]
    sems = [row_false["sem"], row_true["sem"]]
    ns = [row_false["n"], row_true["n"]]

    x_pos = np.arange(2)
    # ED-7: mean line +/- SEM in place of the bar. `break_result` carries
    # only the trial-level mean/SEM per condition (the individual
    # observations are binary trial outcomes), so no points are overlaid.
    for i, color in enumerate(["steelblue", "coral"]):
        mean_with_error(ax, [x_pos[i]], [accs[i]], [sems[i]], colors=color, lw=lw, width=0.6)
    record(out_path, pd.DataFrame({"condition": ["short_break", "long_break"], "long_break": [False, True],
                                   "accuracy": accs, "sem": sems, "n_trials": ns}),
           note=f"One row per break condition (ITI below / at or above {long_break_threshold} s); accuracy/sem are the trial-level mean and SEM, n_trials the trial count")

    for i in range(2):
        ax.text(i, accs[i] + sems[i] + 0.02, f"n={ns[i]:,}", ha="center", fontsize=fontsize - 1)

    ax.text(0.5, 0.95, f"t={break_result['t_stat_trial_level']:.2f}, p={break_result['p_trial_level']:.3f}",
            transform=ax.transAxes, ha="center", va="top", fontsize=fontsize - 1,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8, linewidth=lw))

    ax.axhline(0.5, color="gray", linestyle="--", linewidth=lw, alpha=0.5)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Accuracy", fontsize=fontsize)
    ax.set_xlabel("Break Duration", fontsize=fontsize)
    ax.set_title("Performance After Breaks", fontsize=fontsize + 1, fontweight="bold")
    ax.set_ylim(0.4, 1.0)
    clean_axes(ax)
    ax.tick_params(axis="both", labelsize=fontsize, length=tick_length)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
