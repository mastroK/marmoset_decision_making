"""Shared matplotlib style setup, from config.yaml's `plotting` section."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# Colour-vision-safe pair for rewarded / unrewarded trial markers (Okabe-Ito
# blue and vermilion), replacing the green/red pair used at submission
# (editorial request ED-4). Rewarded markers are drawn filled, unrewarded
# open, so the distinction does not rely on colour at all.
REWARDED_COLOR = "#0072B2"
UNREWARDED_COLOR = "#D55E00"

# One grey for every fixed-strategy / agent / null band (Figs 7-9, Supp Fig 5).
# Before 2026-11-19 Fig 7 used #9a9a9a and Figs 8-9 #B0B0B0; the lighter value
# is kept so animal dots drawn over or beside a band stay visible.
NULL_GREY = "#B0B0B0"


def apply_style(config):
    p = config["plotting"]
    plt.rcParams["font.family"] = p["font_family"]
    plt.rcParams["font.size"] = p["fontsize"]
    plt.rcParams["axes.linewidth"] = p["line_width"]
    plt.rcParams["xtick.major.width"] = p["line_width"]
    plt.rcParams["ytick.major.width"] = p["line_width"]
    plt.rcParams["xtick.major.size"] = p["tick_length"]
    plt.rcParams["ytick.major.size"] = p["tick_length"]
    plt.rcParams["lines.linewidth"] = p["line_width"]
    plt.rcParams["svg.fonttype"] = p["svg_fonttype"]


def clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def fixed_axes(ax_w, ax_h, left=0.65, bottom=0.55, right=0.2, top=0.3):
    """Figure with one axes of exactly ax_w x ax_h inches (margins in inches
    around it for labels). Used to reproduce the submitted panels' sizes;
    save with bbox_inches='tight' (crops the canvas, never rescales the axes)
    and do not call tight_layout (it would move the axes)."""
    W, H = left + ax_w + right, bottom + ax_h + top
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([left / W, bottom / H, ax_w / W, ax_h / H])
    return fig, ax


def abbrev(animals, config):
    """Two-letter animal labels used on the submitted figures (config plotting.animal_abbrev)."""
    m = config["plotting"].get("animal_abbrev", {})
    return [m.get(a, a[:2]) for a in animals]


def add_animal_legend(ax, animals, animal_colors, fontsize=5.5, loc="best"):
    """Compact line-swatch legend mapping animal name to its canonical
    color (config.yaml's `plotting.animal_colors`) -- for paired
    per-animal comparison figures where each animal's connecting line is
    colored individually (e.g. `ra1.py::plot_paired_slope_comparison`),
    so the color coding is interpretable without relying on a reader
    already knowing the palette from elsewhere in the paper. Meant to be
    called once per figure (on one panel of a multi-panel figure), not
    once per panel.
    """
    handles = [Line2D([0], [0], color=animal_colors.get(a, "#888888"), linewidth=1.6, label=a) for a in animals]
    ax.legend(handles=handles, fontsize=fontsize, frameon=False, loc=loc, handlelength=1.2, labelspacing=0.3)


def mean_with_error(ax, x, means, sems=None, colors="black", lw=1.0, width=0.6, zorder=10,
                    capsize=3, alpha=1.0, label=None):
    """Draw a mean as a short horizontal line with a vertical SEM bar, in
    place of a bar (editorial request ED-7: bar graphs replaced by plots
    that show the distribution; the calling function overlays the
    individual points). `x`, `means`, `sems` are array-likes of equal
    length; `colors` a single colour or a list per position; `width` is
    the full length of the mean line in x units.
    """
    x = np.asarray(x, dtype=float)
    means = np.asarray(means, dtype=float)
    if isinstance(colors, str):
        colors = [colors] * len(x)
    for i, (xi, mi) in enumerate(zip(x, means)):
        ax.hlines(mi, xi - width / 2, xi + width / 2, color=colors[i], linewidth=lw * 1.8,
                  zorder=zorder, alpha=alpha, label=label if i == 0 else None)
    if sems is not None:
        sems = np.asarray(sems, dtype=float)
        # one errorbar call per position: matplotlib's cap lines reject a
        # per-position colour list passed as `ecolor`. `color=ci` also sets the
        # (invisible) fill of the cap markers, which otherwise defaults to
        # matplotlib's C0 blue (#1f77b4) in the SVG; nothing visible changes.
        for xi, mi, si, ci in zip(x, means, sems, colors):
            ax.errorbar([xi], [mi], yerr=[si], fmt="none", color=ci, ecolor=ci, elinewidth=lw,
                        capsize=capsize, capthick=lw, zorder=zorder - 1, alpha=alpha)
    return ax


def jitter(rng, n, half_width=0.15):
    """Uniform horizontal jitter for overlaid points."""
    return rng.uniform(-half_width, half_width, size=n)
