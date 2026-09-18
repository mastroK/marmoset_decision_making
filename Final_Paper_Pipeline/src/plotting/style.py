"""Shared matplotlib style setup, from config.yaml's `plotting` section."""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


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
