"""Panel rendering for Supplementary Figure 1 (pipeline panels c-e).

Restyled 2026-11-24 to reproduce the SUBMITTED panels (v11 forSUB-09.png,
"Supplementary Figure 1"): same axes size and shape (config
suppfig1.panel_axes_in, measured from the page at 300 dpi, panels placed 1:1),
fonts, wording, colours and marks. Computations are unchanged; only drawing.
Panels a (photographs) and b (acquisition schematic) are Illustrator-only.

Source: _source_archive/by_figure/Fig1/04_LocationBasedShifting.ipynb
(FONTSIZE 8 / LINE_WIDTH 0.5 / TICK_LENGTH 2; axis labels FONTSIZE+1), plus
the Illustrator edits visible on the submitted page.

- `plot_engaged_across_transitions` (panel c): "Block Transition Aligned
  Analysis" cell -- animal lines alpha 0.8 / lw 1.5, black mean lw 1.5 with
  SEM shading (alpha 0.2), xlim -5..10, ylim 0.3..1.0, 'block position' /
  'p(high prob choice)' (9 pt), italic title 'Engaged across block
  transitions' (8 pt, Illustrator). The red transition line and grey chance
  line of the notebook were removed in Illustrator and are not drawn.
- `plot_p_break_comparison` (panel d, left and right): "Break Analysis - Per
  Animal with Error Bars" cell -- bars (width 0.6, alpha 0.7, black edge)
  +/- SEM with the animals as jittered dots (s=40, alpha 0.7), dotted y-grid,
  ylim 0..0.5, x labels rotated 45 deg (Illustrator); significance as a
  bracket with stars (Illustrator) instead of the notebook's boxed p text.
- `plot_p_break_heatmap` (panel e): same cell's 2x2 heatmap, YlOrRd, vmin 0 /
  vmax 0.5, cell values to 3 decimals, colourbar 'p(Break)'.
- `plot_pre_block_change_accuracy`: in no legend; unchanged.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .style import clean_axes, mean_with_error, fixed_axes
from ..io.source_data import record
from ..features.history_encoding import sort_animals


def _stars(p):
    """Paper-wide convention (e.g. fig9_cross_species.py, fig6_kmeans.py)."""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def _sig_bracket(ax, x0, x1, p, fontsize):
    """Bracket with stars above the axes, as drawn on the submitted panel d:
    horizontal line ~0.08 in above the axes top with short downward ends."""
    trans = ax.get_xaxis_transform()   # x in data, y in axes fraction
    y, drop = 1.058, 0.045
    ax.plot([x0, x0, x1, x1], [y - drop, y, y, y - drop], color="black", linewidth=0.6,
            transform=trans, clip_on=False)
    label = _stars(p)
    ax.text((x0 + x1) / 2, y + (0.005 if label != "ns" else 0.02), label, transform=trans,
            ha="center", va="bottom", fontsize=fontsize + (2 if label != "ns" else 0), clip_on=False)


def _fill_cap_markers(ax):
    """Give error-bar cap markers their own edge colour as face colour.
    matplotlib leaves the (invisible) face of the '_' cap markers drawn by
    `style.mean_with_error` at the default cycle blue (#1f77b4), which then
    shows up in the SVG source as a stray default-blue fill."""
    for line in ax.lines:
        if line.get_marker() == "_":
            line.set_markerfacecolor(line.get_markeredgecolor())


def plot_engaged_across_transitions(per_animal_summary, overall_summary, config, out_path):
    """Panel c: p(high-prob choice) at each trial position aligned to a block
    transition, one coloured line per marmoset and the across-animal mean
    (black) +/- SEM (grey shading), drawn as the submitted panel."""
    p = config["plotting"]
    fs = p["fontsize"]
    animal_colors = p["animal_colors"]
    animals = sort_animals(per_animal_summary["animal"].unique(), p["animal_order"])

    w, h = config["suppfig1"]["panel_axes_in"]["c"]
    fig, ax = fixed_axes(w, h, left=0.6, bottom=0.5, right=0.15, top=0.35)
    for animal in animals:
        d = per_animal_summary[per_animal_summary["animal"] == animal].sort_values("position")
        ax.plot(d["position"], d["accuracy"], color=animal_colors.get(animal, "#888"),
                alpha=0.8, linewidth=1.5, zorder=1)

    d = overall_summary.sort_values("position")
    ax.plot(d["position"], d["mean"], color="black", linewidth=1.5, zorder=10)
    ax.fill_between(d["position"], d["mean"] - d["sem"], d["mean"] + d["sem"],
                    color="black", alpha=0.2, linewidth=0, zorder=9)

    ax.set_xlim(-5, 10)
    ax.set_ylim(0.3, 1.0)
    ax.set_xticks(np.arange(-5, 10.01, 2.5))
    ax.set_xticklabels([f"{v:.1f}" for v in np.arange(-5, 10.01, 2.5)])
    ax.set_yticks([0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("block position", fontsize=fs + 1)
    ax.set_ylabel("p(high prob choice)", fontsize=fs + 1)
    ax.annotate("Engaged across block transitions", xy=(0, 1), xycoords="axes fraction",
                xytext=(-15.5, 7.5), textcoords="offset points", ha="left", va="bottom",
                fontsize=fs, fontstyle="italic")
    clean_axes(ax)
    ax.tick_params(axis="both", labelsize=fs, length=p["tick_length"])
    record(out_path, per_animal_summary[per_animal_summary["animal"].isin(animals)].sort_values(["animal", "position"]),
           suffix="animals",
           note="One row per animal x trial position relative to the block transition (coloured lines); accuracy is that animal's mean p(high-prob choice) at the position")
    record(out_path, d, suffix="group_mean",
           note="One row per trial position relative to the block transition; mean/sem are the across-animal mean and SEM (black line and shading)")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_p_break_heatmap(result, config, out_path):
    """Panel e: 2x2 heatmap of p(break) by previous outcome (rows:
    Unrewarded/Rewarded) x block status (columns: Same Block/Transition),
    drawn as the submitted panel (YlOrRd, 0-0.5 colourbar)."""
    p = config["plotting"]
    fs = p["fontsize"]
    sf = config["suppfig1"]
    cells = result["cells"]

    row_labels = ["unrewarded", "rewarded"]
    col_labels = ["same_block", "transition"]
    row_display = ["Unrewarded", "Rewarded"]
    col_display = ["Same Block", "Transition"]

    grid = np.array([
        [cells[f"{row}_{col}"]["mean"] for col in col_labels]
        for row in row_labels
    ])

    w, h = sf["panel_axes_in"]["e"]
    cw, gap = sf["panel_axes_in"]["e_colorbar_width"], sf["panel_axes_in"]["e_colorbar_gap"]
    left, bottom, right, top = 1.0, 0.5, gap + cw + 0.55, 0.15
    fig, ax = fixed_axes(w, h, left=left, bottom=bottom, right=right, top=top)
    W, H = fig.get_size_inches()
    vmin, vmax = sf["heatmap_vrange"]
    im = ax.imshow(grid, cmap="YlOrRd", aspect="auto", vmin=vmin, vmax=vmax)
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            ax.text(j, i, f"{grid[i, j]:.3f}", ha="center", va="center", color="black", fontsize=fs)

    ax.set_xticks(range(len(col_display)))
    ax.set_xticklabels(col_display, fontsize=fs)
    ax.set_yticks(range(len(row_display)))
    ax.set_yticklabels(row_display, fontsize=fs)
    ax.set_xlabel("block status", fontsize=fs)
    ax.set_ylabel("previous outcome", fontsize=fs + 1)
    ax.tick_params(axis="both", length=p["tick_length"])
    cax = fig.add_axes([(left + w + gap) / W, bottom / H, cw / W, h / H])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("p(Break)", fontsize=fs)
    cbar.set_ticks(np.round(np.arange(vmin, vmax + 1e-9, 0.1), 1))
    cbar.ax.tick_params(labelsize=fs, length=p["tick_length"])
    cbar.outline.set_linewidth(p["line_width"])

    record(out_path, pd.DataFrame([
        {"previous_outcome": rd, "block_status": cd, "p_break": grid[i, j],
         **{k: v for k, v in cells[f"{row}_{col}"].items() if k != "mean"}}
        for i, (row, rd) in enumerate(zip(row_labels, row_display))
        for j, (col, cd) in enumerate(zip(col_labels, col_display))
    ]), note="One row per heatmap cell (previous outcome x block status); p_break is the plotted cell value (across-animal mean)")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)



def plot_pre_block_change_accuracy(pre_result, config, out_path):
    fontsize = config["plotting"]["fontsize"]
    lw = config["plotting"]["line_width"]
    tick_length = config["plotting"]["tick_length"]
    animal_colors = config["plotting"]["animal_colors"]

    mean = pre_result["mean"]
    sem = pre_result["sem"]
    per_animal = pre_result["per_animal_accuracy"]

    fig, ax = plt.subplots(figsize=(2, 3))

    # ED-7: mean line +/- SEM in place of the bar; per-animal points overlaid.
    mean_with_error(ax, [0], [mean], [sem], colors="slategray", lw=lw, width=0.6)
    _fill_cap_markers(ax)

    animals = list(per_animal.keys())
    values = [per_animal[a] for a in animals]
    x_jitter = 0 + np.random.uniform(-0.15, 0.15, size=len(animals))
    ax.scatter(x_jitter, values, s=15, color=[animal_colors.get(a, "gray") for a in animals],
               alpha=0.6, edgecolor="black", linewidth=0.3, zorder=5)

    ax.axhline(0.5, color="gray", linestyle="--", linewidth=lw, alpha=0.5)
    ax.set_xticks([0])
    ax.set_xticklabels(["Pre-transition"], fontsize=fontsize)
    ax.set_ylabel("Accuracy", fontsize=fontsize)
    ax.set_ylim(0, 1.0)
    clean_axes(ax)
    ax.grid(axis="y", alpha=0.3, linestyle=":", linewidth=lw)
    ax.tick_params(axis="both", labelsize=fontsize, length=tick_length)

    record(out_path, pd.DataFrame({"condition": ["Pre-transition"], "mean": [mean], "sem": [sem],
                                   "n_animals": [len(animals)]}), suffix="summary",
           note="One row; mean/sem are the across-animal mean and SEM of pre-transition accuracy (mean line +/- SEM)")
    record(out_path, pd.DataFrame({"animal": animals, "accuracy": values}), suffix="animals",
           note="One row per animal (points); accuracy is that animal's mean accuracy on the trials just before a block change")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)




def plot_p_break_comparison(categories, xlabel, p_value, config, out_path):
    """Panel d (left: block transition vs same block; right: previous outcome),
    drawn as the submitted panel: bars (across-animal mean, alpha 0.7, black
    edge) +/- SEM, the animals as jittered dots in their colours, and the
    animal-paired Wilcoxon result as a bracket with stars.

    categories: list of dicts in left-to-right order, each with keys "label",
    "color", "mean", "sem", "per_animal" (dict animal -> value).
    xlabel: axis label under the tick labels, or None (the submitted left panel
    has none)."""
    p = config["plotting"]
    fs = p["fontsize"]
    lw = p["line_width"]
    animal_colors = p["animal_colors"]
    sf = config["suppfig1"]

    x_pos = np.arange(len(categories))
    width = 0.6
    means = [c["mean"] for c in categories]
    sems = [c["sem"] for c in categories]
    colors = [c["color"] for c in categories]
    labels = [c["label"] for c in categories]

    w, h = sf["panel_axes_in"]["d"]
    fig, ax = fixed_axes(w, h, left=0.55, bottom=0.75, right=0.1, top=0.35)
    ax.bar(x_pos, means, width, color=colors, alpha=sf["d_bar_alpha"], edgecolor="black",
           linewidth=lw, zorder=2)
    ax.errorbar(x_pos, means, yerr=sems, fmt="none", color="black", ecolor="black", elinewidth=lw,
                capsize=3, capthick=lw, zorder=10)
    _fill_cap_markers(ax)   # no stray matplotlib-default blue in the SVG

    rng = np.random.default_rng(config["random_seed"])
    point_rows = []
    for idx, cat in enumerate(categories):
        animals = list(cat["per_animal"].keys())
        values = [cat["per_animal"][a] for a in animals]
        x_jitter = idx + rng.uniform(-0.15, 0.15, size=len(animals))
        ax.scatter(x_jitter, values, s=40, color=[animal_colors.get(a, "gray") for a in animals],
                   alpha=0.7, edgecolor="black", linewidth=0.5, zorder=5)
        point_rows.append(pd.DataFrame({"category": cat["label"], "animal": animals, "p_break": values}))

    record(out_path, pd.DataFrame({"category": labels, "mean": means, "sem": sems,
                                   "n_animals": [len(c["per_animal"]) for c in categories]}), suffix="summary",
           note=f"One row per category ({xlabel or 'block status'}); mean/sem are the across-animal mean and SEM of P(break) "
                f"(bar +/- SEM); animal-paired Wilcoxon p={p_value:.3e} (bracket: {_stars(p_value)}; * <0.05, ** <0.01, *** <0.001)")
    record(out_path, pd.concat(point_rows, ignore_index=True) if point_rows else None, suffix="animals",
           note="One row per animal x category (points); p_break is that animal's probability of a break after trials of that category")
    ax.set_xlim(-0.38, len(categories) - 1 + 0.38)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontsize=fs, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_ylabel("p(Break)", fontsize=fs + 1)
    if xlabel:
        # tucked up under the rotated tick labels, as placed on the submitted panel
        ax.set_xlabel(xlabel, fontsize=fs + 1, labelpad=-3)
    clean_axes(ax)
    ax.grid(axis="y", alpha=0.3, linestyle=":", linewidth=lw)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", labelsize=fs, length=p["tick_length"])
    ax.set_ylim(0, 0.5)
    ax.set_yticks(np.round(np.arange(0, 0.51, 0.1), 1))
    _sig_bracket(ax, x_pos[0], x_pos[-1], p_value, fs)

    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
