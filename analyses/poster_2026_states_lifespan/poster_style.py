"""Shared poster style for the 2026 states-across-species-and-lifespan poster.

Every figure in this directory imports this module and calls ``apply()`` before
plotting and ``save(fig, path)`` to write the SVG.  Text is kept as real text
(``svg.fonttype = "none"``) so labels stay editable in Illustrator/PowerPoint.

Sizes are *poster-native*: place the SVGs at 100 % on a 48 x 36 in poster and the
smallest text is ~18 pt.  Scale any figure by up to +/-30 % without re-exporting.

Palette = the manuscript's canonical palette (Final_Paper_Pipeline/config.yaml,
``plotting.state_colors_v7``), used for every section so the same state has the
same color in marmoset, mouse and lifespan panels.
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------
# Type scale (points).  Poster-native: minimum legible text at ~1 m is ~18 pt.
# ----------------------------------------------------------------------------
FONT_FAMILY = "Arial"
FS_TICK = 18
FS_LABEL = 22
FS_TITLE = 24
FS_LEGEND = 18
FS_ANNOT = 18
FS_PANEL_LETTER = 28
LW_AXES = 1.5
LW_LINE = 2.5
LW_THIN = 1.5
TICK_LEN = 6
MS = 10  # default marker size (points)

# ----------------------------------------------------------------------------
# Canonical state palette (Final_Paper_Pipeline/config.yaml plotting.state_colors_v7)
# ----------------------------------------------------------------------------
STATE_COLORS = {
    "Exploitation": "#1abc9c",
    "Exploit": "#1abc9c",  # Fig 7 internal key
    "Engaged": "#1abc9c",  # Fig 6 internal key
    "Directed Exploration": "#f39c12",
    "Exploration": "#f39c12",  # Fig 6 merged exploration
    "Random Exploration": "#7f8c8d",
    "Left Bias": "#2980b9",
    "Right Bias": "#e74c3c",
    "Adapting (fast)": "#8e44ad",
    "Fast Adaptation": "#8e44ad",
    "Adapting (slow)": "#c39bd3",
    "Slow Adaptation": "#c39bd3",
    "Bias": "#8e44ad",  # Fig 6 HMM merged bias (only used there)
    "Unknown": "#dddddd",
}
STATES_5 = ["Exploitation", "Directed Exploration", "Random Exploration", "Left Bias", "Right Bias"]
STATES_7 = ["Exploitation", "Directed Exploration", "Random Exploration", "Left Bias", "Right Bias",
            "Fast Adaptation", "Slow Adaptation"]
STATE_SHORT = {
    "Exploitation": "Exploit",
    "Directed Exploration": "Directed\nexplore",
    "Random Exploration": "Random\nexplore",
    "Left Bias": "Left\nbias",
    "Right Bias": "Right\nbias",
    "Fast Adaptation": "Fast\nadapt",
    "Slow Adaptation": "Slow\nadapt",
}

# Reward-probability conditions (Fig 8 / Fig8_3cond colors + a 70-30 extension)
COND_COLORS = {
    "100-0": "#D65F5F",
    "90-10": "#9B59B6",
    "80-20": "#4878CF",
    "70-30": "#1F618D",
}
COND_ORDER_MARMOSET = ["100-0", "90-10", "80-20"]
COND_ORDER_MOUSE = ["90-10", "80-20", "70-30"]

# Species
SPECIES_COLORS = {"marmoset": "#5B2C6F", "mouse": "#0E6655"}
SPECIES_MARKERS = {"marmoset": "o", "mouse": "s"}

# Sex (lifespan section)
SEX_COLORS = {"M": "#2C3E50", "F": "#C0392B"}

# Animal palettes (config.yaml plotting.animal_colors; make_figures.py MOUSE_COLORS)
MARMOSET_COLORS = {
    "Coral": "#e74c3c", "Raven": "#2ecc71", "Tuna": "#8b7355", "Sonic": "#34495e",
    "Griffin": "#9b59b6", "Sunflower": "#1abc9c", "Zazu": "#3498db", "Salmon": "#f39c12",
    "Fiona": "#e91e63", "Knuckles": "#e67e22",
}
MARMOSET_COHORT = ["Fiona", "Knuckles", "Sonic", "Sunflower", "Zazu"]
BERON_MOUSE_COLORS = {"m1": "#e74c3c", "m2": "#2ecc71", "m3": "#3498db", "m4": "#f39c12",
                      "m5": "#9b59b6", "m6": "#1abc9c"}

GREY = "#7f8c8d"
DARK = "#2c3e50"
LIGHT_GREY = "#bdc3c7"

ROOT = Path(__file__).resolve().parent


def apply() -> None:
    """Set matplotlib rcParams for poster-native SVG output."""
    mpl.rcParams.update({
        "font.family": FONT_FAMILY,
        "font.sans-serif": [FONT_FAMILY, "Helvetica", "DejaVu Sans"],
        "font.size": FS_ANNOT,
        "axes.titlesize": FS_TITLE,
        "axes.titleweight": "bold",
        "axes.labelsize": FS_LABEL,
        "xtick.labelsize": FS_TICK,
        "ytick.labelsize": FS_TICK,
        "legend.fontsize": FS_LEGEND,
        "legend.title_fontsize": FS_LEGEND,
        "legend.frameon": False,
        "axes.linewidth": LW_AXES,
        "xtick.major.width": LW_AXES,
        "ytick.major.width": LW_AXES,
        "xtick.major.size": TICK_LEN,
        "ytick.major.size": TICK_LEN,
        "xtick.minor.size": TICK_LEN * 0.6,
        "ytick.minor.size": TICK_LEN * 0.6,
        "lines.linewidth": LW_LINE,
        "lines.markersize": MS,
        "patch.linewidth": LW_THIN,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.unicode_minus": False,
        "svg.fonttype": "none",          # text stays text
        "svg.hashsalt": "poster2026",     # deterministic ids
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.15,
        "savefig.transparent": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def despine(ax, left=False, bottom=False):
    for side, hide in (("top", True), ("right", True), ("left", left), ("bottom", bottom)):
        ax.spines[side].set_visible(not hide)


def panel_letter(ax, letter, x=-0.12, y=1.06):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=FS_PANEL_LETTER,
            fontweight="bold", va="bottom", ha="right")


def save(fig, path, also_png=True, dpi=200):
    """Save an SVG (and a PNG preview for QA).  Creates parent dirs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg")
    if also_png:
        fig.savefig(path.with_suffix(".png"), format="png", dpi=dpi)
    return path


def assert_text_is_text(svg_path) -> None:
    """Fail loudly if an SVG was written with glyphs converted to paths."""
    txt = Path(svg_path).read_text(errors="ignore")
    if "<text" not in txt:
        raise RuntimeError(f"{svg_path}: no <text> elements -- svg.fonttype is not 'none'")
