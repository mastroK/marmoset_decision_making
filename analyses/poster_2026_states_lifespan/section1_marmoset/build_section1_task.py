"""Section 1 (marmoset) -- task figures S1_01, S1_02, S1_04.

S1_01  Task progression schematic (VDT -> VDT with reversals -> 2-ABT), drawn
       from the Methods text ("Task Design" / "Task Progression") and the Fig 1-3
       panel-a legends; matplotlib patches/lines only.
S1_02  Trials per session per animal + total trials per task, restyled from
       analyses/task_overview/{per_animal_trials_by_task,task_totals}.csv
       (content identical to analyses/task_overview/build_task_overview.py).
S1_04  How the 7 states are defined: rolling accuracy x switch-rate map, side
       bias rule, and the 5-trial post-reversal Adaptation rule. Thresholds are
       read from Final_Paper_Pipeline/config.yaml (state_taxonomy) and the
       branch order from src/behavior_metrics/state_classifier.py
       (classify_state_v7).

Run:  python build_section1_task.py [--task-overview-dir DIR] [--config PATH]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import yaml
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

POSTER_DIR = "/Users/kevinmastro/Documents/Github/marmoset_decision_making/analyses/poster_2026_states_lifespan"
sys.path.insert(0, POSTER_DIR)
import poster_style as ps  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures")
REPO = "/Users/kevinmastro/Documents/Github/marmoset_decision_making"
DEFAULT_TASK_OVERVIEW = os.path.join(REPO, "analyses", "task_overview")
DEFAULT_CONFIG = os.path.join(REPO, "Final_Paper_Pipeline", "config.yaml")


def tint(color, frac=0.55):
    """Blend `color` toward white by `frac` (0 = unchanged, 1 = white)."""
    r, g, b = mcolors.to_rgb(color)
    return (r + (1 - r) * frac, g + (1 - g) * frac, b + (1 - b) * frac)


# =============================================================================
# S1_01 -- task progression schematic
# =============================================================================
STAGES = [
    {
        "name": "1. Visual discrimination",
        "sub": "VDT: 100-0, cued block changes",
        "cond": "100-0",
        "pA": [1.0, 1.0, 1.0, 1.0],
        "pB": [0.0, 0.0, 0.0, 0.0],
        # new stimulus pair and new quadrant positions every block
        "shapes": [("o", "^"), ("s", "*"), ("D", "p"), ("v", "h")],
        "positions": [((0, 1), (1, 0)), ((0, 0), (1, 1)), ((1, 0), (0, 0)), ((1, 1), (0, 1))],
        "cued": True,
        "labels": ("rewarded stimulus", "unrewarded stimulus"),
        "yticks": [0, 1],
        "ytick_labels": ["0", "1"],
    },
    {
        "name": "2. VDT with reversals",
        "sub": "100-0, uncued reversals",
        "cond": "100-0",
        "pA": [1.0, 0.0, 1.0, 0.0],
        "pB": [0.0, 1.0, 0.0, 1.0],
        "shapes": [("o", "^")] * 4,
        "positions": [((0, 0.5), (1, 0.5))] * 4,  # fixed left/right centre
        "cued": False,
        "labels": ("stimulus A", "stimulus B"),
        "yticks": [0, 1],
        "ytick_labels": ["0", "1"],
    },
    {
        "name": "3. Two-armed bandit",
        "sub": "2-ABT: 80-20, uncued reversals",
        "cond": "80-20",
        "pA": [0.8, 0.2, 0.8, 0.2],
        "pB": [0.2, 0.8, 0.2, 0.8],
        "shapes": [("s", "s")] * 4,  # identical stimuli
        "positions": [((0, 0.5), (1, 0.5))] * 4,
        "cued": False,
        "labels": ("left option", "right option"),
        "yticks": [0, 0.2, 0.8, 1],
        "ytick_labels": ["0", "0.2", "0.8", "1"],
    },
]
N_BLOCKS = 4
BLOCK_LEN = 20


def _draw_screen(ax, x0, width, height, shapes, positions, y0=0.08):
    """A touchscreen icon (rounded box, 2x2 quadrant grid) with two stimuli.
    positions are (col, row) in quadrant units: col 0 = left, 1 = right;
    row 0 = bottom, 1 = top, 0.5 = vertical centre."""
    box = FancyBboxPatch((x0, y0), width, height, boxstyle="round,pad=0.0,rounding_size=1.2",
                         linewidth=ps.LW_THIN, edgecolor=ps.DARK, facecolor="#f7f7f7", zorder=1)
    ax.add_patch(box)
    # quadrant guides
    ax.plot([x0 + width / 2] * 2, [y0 + 0.05 * height, y0 + 0.95 * height], color=ps.LIGHT_GREY,
            lw=1.0, ls=":", zorder=2)
    ax.plot([x0 + 0.05 * width, x0 + 0.95 * width], [y0 + height / 2] * 2, color=ps.LIGHT_GREY,
            lw=1.0, ls=":", zorder=2)
    for marker, (col, row) in zip(shapes, positions):
        cx = x0 + width * (0.25 + 0.5 * col)
        cy = y0 + height * (0.25 + 0.5 * row)
        ax.plot(cx, cy, marker=marker, ms=11, color=ps.DARK, markeredgecolor=ps.DARK,
                markeredgewidth=1.2, linestyle="none", zorder=3, clip_on=False)


def build_s1_01(out_path):
    fig = plt.figure(figsize=(12.0, 6.4))
    gs = fig.add_gridspec(
        2, 3, height_ratios=[0.95, 2.4], width_ratios=[1, 1, 1],
        left=0.07, right=0.985, top=0.85, bottom=0.25, wspace=0.42, hspace=0.32,
    )
    screen_axes = []
    total = N_BLOCKS * BLOCK_LEN
    edges = np.arange(0, total + 1, BLOCK_LEN)

    for j, st in enumerate(STAGES):
        col = ps.COND_COLORS[st["cond"]]
        col_b = tint(col, 0.55)
        ax_s = fig.add_subplot(gs[0, j])
        screen_axes.append(ax_s)
        ax = fig.add_subplot(gs[1, j])

        # ---- screens row
        ax_s.set_xlim(0, total)
        ax_s.set_ylim(0, 1)
        ax_s.axis("off")
        screen_w = BLOCK_LEN * 0.78
        for b in range(N_BLOCKS):
            x0 = edges[b] + (BLOCK_LEN - screen_w) / 2
            _draw_screen(ax_s, x0, screen_w, 0.8, st["shapes"][b], st["positions"][b])
        ax_s.set_title(st["name"], fontsize=ps.FS_TITLE, fontweight="bold", color=ps.DARK, pad=30)
        ax_s.text(0.5, 1.08, st["sub"], transform=ax_s.transAxes, ha="center", va="bottom",
                  fontsize=ps.FS_ANNOT, color=ps.GREY)

        # ---- P(reward) timeline
        for b in range(N_BLOCKS):
            if b % 2 == 1:
                ax.add_patch(Rectangle((edges[b], -0.1), BLOCK_LEN, 1.2, facecolor="#f0f0f0",
                                       edgecolor="none", zorder=0))
        xs = edges  # 5 block edges; y repeated for the last block (where="post")
        ya = np.append(st["pA"], st["pA"][-1])
        yb = np.append(st["pB"], st["pB"][-1])
        ax.step(xs, yb, where="post", color=col_b, lw=4.0, zorder=2, solid_capstyle="butt")
        ax.step(xs, ya, where="post", color=col, lw=4.0, zorder=3, solid_capstyle="butt")
        # stimulus markers at block centres
        for b in range(N_BLOCKS):
            xc = edges[b] + BLOCK_LEN / 2
            mA, mB = st["shapes"][b]
            ax.plot(xc, st["pA"][b], marker=mA, ms=15, color=col, markeredgecolor="white",
                    markeredgewidth=1.5, linestyle="none", zorder=5)
            ax.plot(xc, st["pB"][b], marker=mB, ms=15, color=col_b, markeredgecolor="white",
                    markeredgewidth=1.5, linestyle="none", zorder=4)
        # block transitions
        for k, e in enumerate(edges[1:-1]):
            if st["cued"]:
                ax.axvline(e, color=ps.DARK, lw=2.5, ls="-", zorder=6)
            else:
                ax.axvline(e, color=ps.GREY, lw=2.5, ls=(0, (4, 3)), zorder=6)
        lab = "cue" if st["cued"] else "reversal"
        ax.text(edges[1], 1.16, lab, ha="center", va="bottom", fontsize=ps.FS_ANNOT,
                color=ps.DARK if st["cued"] else ps.GREY, clip_on=False)

        ax.set_xlim(0, total)
        ax.set_ylim(-0.1, 1.1)
        ax.set_xticks(edges)
        ax.set_xticklabels([str(int(e)) for e in edges])
        ax.set_yticks(st["yticks"])
        ax.set_yticklabels(st["ytick_labels"])
        ax.set_xlabel("Trial")
        if j == 0:
            ax.set_ylabel("P(reward)")
        ps.despine(ax)

        # legend (below the axis)
        if st["cued"]:
            handles = [
                Line2D([0], [0], color=col, lw=4, label=st["labels"][0]),
                Line2D([0], [0], color=col_b, lw=4, label=st["labels"][1]),
                Line2D([0], [0], color=ps.DARK, lw=2.5, label="cued change:\nnew stimuli, new places"),
            ]
        else:
            mA, mB = st["shapes"][0]
            handles = [
                Line2D([0], [0], color=col, lw=4, marker=mA, ms=12, markeredgecolor="white",
                       label=st["labels"][0]),
                Line2D([0], [0], color=col_b, lw=4, marker=mB, ms=12, markeredgecolor="white",
                       label=st["labels"][1]),
                Line2D([0], [0], color=ps.GREY, lw=2.5, ls=(0, (4, 3)), label="uncued reversal"),
            ]
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=1,
                  frameon=False, fontsize=ps.FS_LEGEND, handlelength=2.2, labelspacing=0.45,
                  borderaxespad=0.0)

    # progression arrows between the screen rows of consecutive stages
    for a0, a1 in zip(screen_axes[:-1], screen_axes[1:]):
        b0, b1 = a0.get_position(), a1.get_position()
        y = (b0.y0 + b0.y1) / 2
        xm = (b0.x1 + b1.x0) / 2
        arr = FancyArrowPatch((xm - 0.02, y), (xm + 0.02, y), transform=fig.transFigure,
                              arrowstyle="-|>", mutation_scale=30, lw=3, color=ps.DARK)
        fig.add_artist(arr)

    ps.save(fig, out_path)
    plt.close(fig)
    ps.assert_text_is_text(out_path)


# =============================================================================
# S1_02 -- trials per session + total trials per task
# =============================================================================
TASKS = ["VDT", "VDT-reversal", "2ABT"]
TASK_LABELS = {"VDT": "VDT", "VDT-reversal": "VDT with\nreversals", "2ABT": "2-ABT"}
TASK_COND = {"VDT": "100-0", "VDT-reversal": "100-0", "2ABT": "80-20"}
MIN_SESSIONS_STABLE = 5  # same convention as build_task_overview.py


def build_s1_02(per_animal_csv, totals_csv, out_path, seed=42):
    per_animal = pd.read_csv(per_animal_csv)
    totals = pd.read_csv(totals_csv)
    rng = np.random.default_rng(seed)

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(12.0, 7.2), width_ratios=[1.25, 1.0])
    fig.subplots_adjust(left=0.09, right=0.985, top=0.91, bottom=0.34, wspace=0.42)
    x = np.arange(len(TASKS))

    animals_seen = []
    key_numbers = {}
    for xi, task in zip(x, TASKS):
        d = per_animal[per_animal["task"] == task].sort_values("Animal_Name")
        vals = d["mean_trials_per_session"].values
        mean = vals.mean()
        sem = vals.std(ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else 0.0
        col = ps.COND_COLORS[TASK_COND[task]]
        axL.bar(xi, mean, width=0.6, color=tint(col, 0.75), edgecolor=col, linewidth=ps.LW_THIN, zorder=1)
        axL.errorbar(xi, mean, yerr=sem, color=col, capsize=7, elinewidth=2.2, capthick=2.2, zorder=2)
        jitter = rng.normal(0, 0.07, len(vals))
        for jj, (_, row) in enumerate(d.iterrows()):
            acol = ps.MARMOSET_COLORS.get(row["Animal_Name"], ps.GREY)
            if row["Animal_Name"] not in animals_seen:
                animals_seen.append(row["Animal_Name"])
            unstable = bool(row["n_sessions"] < MIN_SESSIONS_STABLE)
            if unstable:
                axL.scatter(xi + jitter[jj], row["mean_trials_per_session"], s=170, facecolors="white",
                            edgecolors=acol, linewidths=2.5, zorder=4)
            else:
                axL.scatter(xi + jitter[jj], row["mean_trials_per_session"], s=170, color=acol,
                            edgecolors="black", linewidths=0.8, zorder=4)
        key_numbers[task] = {
            "mean_trials_per_session_across_animals": float(mean),
            "sem": float(sem),
            "n_animals": int(len(vals)),
            "n_unstable": int((d["n_sessions"] < MIN_SESSIONS_STABLE).sum()),
        }

    axL.set_xticks(x)
    axL.set_xticklabels([TASK_LABELS[t] for t in TASKS])
    axL.set_ylabel("Trials per session\n(mean per animal)")
    axL.set_title("Trials per session", pad=12)
    axL.set_xlim(-0.6, len(TASKS) - 0.4)
    axL.set_ylim(0, 560)
    ps.despine(axL)

    # ---- right: totals
    for xi, task in zip(x, TASKS):
        row = totals.loc[totals["task"] == task].iloc[0]
        col = ps.COND_COLORS[TASK_COND[task]]
        axR.bar(xi, row["n_trials"], width=0.6, color=col, edgecolor="black", linewidth=0.8, zorder=2)
        axR.text(xi, row["n_trials"] + 3500,
                 f"{int(row['n_trials']):,} trials\n{int(row['n_sessions'])} sessions\n{int(row['n_animals'])} animals",
                 ha="center", va="bottom", fontsize=ps.FS_ANNOT, linespacing=1.15)
    axR.set_xticks(x)
    axR.set_xticklabels([TASK_LABELS[t] for t in TASKS])
    axR.set_ylabel("Total trials")
    axR.set_title("Total trials collected", pad=12)
    ymax = totals["n_trials"].max() * 1.42
    axR.set_ylim(0, ymax)
    axR.set_yticks(np.arange(0, ymax, 50_000))
    axR.set_yticklabels([f"{int(v / 1000)}k" if v else "0" for v in axR.get_yticks()])
    axR.set_xlim(-0.6, len(TASKS) - 0.4)
    ps.despine(axR)

    # ---- legends: reward schedule (right panel) + animals (below)
    sched_handles = [
        Line2D([0], [0], marker="s", ms=14, color="none", markerfacecolor=ps.COND_COLORS["100-0"],
               markeredgecolor="black", label="deterministic (100-0)"),
        Line2D([0], [0], marker="s", ms=14, color="none", markerfacecolor=ps.COND_COLORS["80-20"],
               markeredgecolor="black", label="probabilistic (80-20 / 90-10)"),
    ]
    fig.legend(handles=sched_handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2,
               frameon=False, fontsize=ps.FS_LEGEND, handletextpad=0.4, columnspacing=2.0)

    order = [a for a in ps.MARMOSET_COLORS if a in animals_seen]
    animal_handles = [
        Line2D([0], [0], marker="o", ms=12, color="none", markerfacecolor=ps.MARMOSET_COLORS[a],
               markeredgecolor="black", markeredgewidth=0.8, label=a) for a in order
    ]
    animal_handles.append(Line2D([0], [0], marker="o", ms=12, color="none", markerfacecolor="white",
                                 markeredgecolor=ps.DARK, markeredgewidth=2.2,
                                 label=f"open: < {MIN_SESSIONS_STABLE} sessions"))
    fig.legend(handles=animal_handles, loc="lower center", bbox_to_anchor=(0.5, 0.075), ncol=6,
               frameon=False, fontsize=ps.FS_LEGEND, columnspacing=1.2, handletextpad=0.3,
               title="One dot per animal", title_fontsize=ps.FS_LEGEND)

    ps.save(fig, out_path)
    plt.close(fig)
    ps.assert_text_is_text(out_path)
    return key_numbers, totals


# =============================================================================
# S1_04 -- how states are defined
# =============================================================================
def build_s1_04(config_path, out_path):
    config = yaml.safe_load(open(config_path))
    st = config["state_taxonomy"]
    cu = st["classify_updated"]
    W = st["rolling_window"]
    acc_rand = cu["random_exploration_accuracy_threshold"]      # Random: acc <  this (checked first)
    acc_dir = cu["directed_exploration_accuracy_threshold"]     # Directed: acc <= this ...
    sw_dir = cu["directed_exploration_switch_threshold"]        # ... and switch >= this
    dev_thr = cu["bias_deviation_threshold"]                    # |P(right) - expected| > this
    pr_lo = cu["bias_prright_threshold_low"]                    # Left Bias:  P(right) < this
    pr_hi = cu["bias_prright_threshold_high"]                   # Right Bias: P(right) > this
    adapt_win = st["adaptation_window"]
    fast_thr = st["adaptation_fast_accuracy_threshold"]
    assert adapt_win == W == 5

    C = ps.STATE_COLORS
    fig = plt.figure(figsize=(12.0, 7.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[0.9, 1.3], height_ratios=[0.9, 1.1],
                          left=0.075, right=0.985, top=0.92, bottom=0.12, wspace=0.18, hspace=0.55)
    ax = fig.add_subplot(gs[:, 0])
    ax.set_anchor("N")
    ax_b = fig.add_subplot(gs[0, 1])
    ax_a = fig.add_subplot(gs[1, 1])

    # ---------------- left: accuracy x switch-rate map ----------------
    alpha = 0.55
    ax.add_patch(Rectangle((0, 0), acc_rand, 1, facecolor=C["Random Exploration"], alpha=alpha, lw=0))
    ax.add_patch(Rectangle((acc_rand, sw_dir), acc_dir - acc_rand, 1 - sw_dir,
                           facecolor=C["Directed Exploration"], alpha=alpha, lw=0))
    ax.add_patch(Rectangle((acc_dir, 0), 1 - acc_dir, 1, facecolor=C["Exploitation"], alpha=alpha, lw=0))
    ax.add_patch(Rectangle((acc_rand, 0), acc_dir - acc_rand, sw_dir, facecolor=C["Exploitation"],
                           alpha=alpha, lw=0))
    # threshold lines
    ax.plot([acc_rand, acc_rand], [0, 1], color="white", lw=3, zorder=3)
    ax.plot([acc_dir, acc_dir], [0, 1], color="white", lw=3, zorder=3)
    ax.plot([acc_rand, acc_dir], [sw_dir, sw_dir], color="white", lw=3, zorder=3)
    # attainable values with a full 5-trial window, colored by assigned state
    grid = np.arange(0, 1.0001, 1.0 / W)
    for a in grid:
        for s in grid:
            if a < acc_rand:
                c = C["Random Exploration"]
            elif s >= sw_dir and a <= acc_dir:
                c = C["Directed Exploration"]
            else:
                c = C["Exploitation"]
            ax.scatter(a, s, s=70, color=c, edgecolors="white", linewidths=1.0, zorder=4)
    ax.text(acc_rand / 2, 0.5, f"Random\nexploration\nacc < {acc_rand}", ha="center", va="center",
            fontsize=ps.FS_ANNOT, fontweight="bold", color=ps.DARK, zorder=5, linespacing=1.15)
    ax.text((acc_rand + acc_dir) / 2, (sw_dir + 1) / 2, f"Directed exploration\nswitch ≥ {sw_dir}, acc ≤ {acc_dir}",
            ha="center", va="center", fontsize=ps.FS_ANNOT, fontweight="bold", color=ps.DARK, zorder=5,
            rotation=90, linespacing=1.1)
    ax.text((acc_dir + 1) / 2, 0.5, f"Exploitation\nacc > {acc_dir}\nor switch < {sw_dir}", ha="center",
            va="center", fontsize=ps.FS_ANNOT, fontweight="bold", color=ps.DARK, zorder=5, linespacing=1.15)
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-0.04, 1.04)
    ax.set_xticks(grid)
    ax.set_yticks(grid)
    ax.set_xticklabels([f"{v:.1f}" for v in grid])
    ax.set_yticklabels([f"{v:.1f}" for v in grid])
    ax.set_xlabel(f"Rolling accuracy (reward rate, last {W} trials)")
    ax.set_ylabel(f"Rolling switch rate (last {W} trials)")
    ax.set_title("Exploration vs. exploitation", pad=12)
    ax.set_aspect("equal")
    ps.despine(ax)
    ax.text(0.5, -0.21, "Order: Random → Directed → Exploitation,\n"
            "unless a Bias or Adaptation label fires",
            transform=ax.transAxes, ha="center", va="top", fontsize=ps.FS_ANNOT, color=ps.GREY,
            linespacing=1.2)

    # ---------------- right top: side-bias rule ----------------
    ax_b.set_xlim(-0.03, 1.03)
    ax_b.set_ylim(0, 1)
    ax_b.set_yticks([])
    ps.despine(ax_b, left=True)
    bar_y, bar_h = 0.16, 0.16
    ax_b.add_patch(Rectangle((0, bar_y), pr_lo, bar_h, facecolor=C["Left Bias"], lw=0))
    ax_b.add_patch(Rectangle((pr_lo, bar_y), pr_hi - pr_lo, bar_h, facecolor="#e6e6e6", lw=0))
    ax_b.add_patch(Rectangle((pr_hi, bar_y), 1 - pr_hi, bar_h, facecolor=C["Right Bias"], lw=0))
    ax_b.text(pr_lo / 2, bar_y + bar_h / 2, "Left bias", ha="center", va="center", color="white",
              fontsize=ps.FS_ANNOT, fontweight="bold")
    ax_b.text((pr_hi + 1) / 2, bar_y + bar_h / 2, "Right bias", ha="center", va="center", color="white",
              fontsize=ps.FS_ANNOT, fontweight="bold")
    ax_b.text(0.5, bar_y + bar_h / 2, "no bias", ha="center", va="center", color=ps.GREY, fontsize=ps.FS_ANNOT)
    # expected P(right) (reward probability of the right option) and the > 0.4 deviation
    # that lands in each bias zone; one arrow per level so they do not cross
    exp_hi, exp_lo = 0.8, 0.2
    y_lab = 0.60
    for ex, target, lab, y_arr, zone_col in (
        (exp_hi, pr_lo, "better side = right", bar_y + bar_h + 0.10, C["Left Bias"]),
        (exp_lo, pr_hi, "better side = left", bar_y + bar_h + 0.24, C["Right Bias"]),
    ):
        ax_b.annotate("", xy=(target, y_arr), xytext=(ex, y_arr),
                      arrowprops=dict(arrowstyle="-|>", lw=2.5, color=zone_col, mutation_scale=22,
                                      shrinkA=0, shrinkB=0))
        ax_b.plot(ex, y_arr, marker="o", ms=10, color=ps.DARK, linestyle="none", zorder=5, clip_on=False)
        ax_b.plot([ex, ex], [y_arr + 0.02, y_lab - 0.02], color=ps.LIGHT_GREY, lw=1.2, ls=":", zorder=1)
        ax_b.text(ex, y_lab, f"expected P(right) = {ex}\n({lab})", ha="center", va="bottom",
                  fontsize=ps.FS_ANNOT, color=ps.DARK, linespacing=1.15)
    ax_b.set_xticks([0, pr_lo, pr_hi, 1])
    ax_b.set_xticklabels(["0", f"{pr_lo}", f"{pr_hi}", "1"])
    ax_b.set_xlabel(f"Rolling P(right), last {W} trials")
    ax_b.set_title(f"Side bias: |P(right) − expected| > {dev_thr}", pad=12)

    # ---------------- right bottom: adaptation window ----------------
    ax_a.set_xlim(-3.6, 11.5)
    ax_a.set_ylim(-1.45, 3.35)
    ax_a.axis("off")
    ax_a.set_title(f"Adaptation: first {adapt_win} trials after a reversal", pad=12)
    sq = 0.8
    row_y = 2.0
    for t in range(-3, 5):
        if t < 0:
            fc, ec = "#e6e6e6", ps.LIGHT_GREY
        else:
            fc, ec = tint(C["Fast Adaptation"], 0.65), C["Fast Adaptation"]
        ax_a.add_patch(Rectangle((t - sq / 2, row_y), sq, sq, facecolor=fc, edgecolor=ec, lw=1.5))
        ax_a.text(t, row_y + sq / 2, f"{t:+d}" if t < 0 else f"{t}", ha="center", va="center",
                  fontsize=ps.FS_ANNOT, color=ps.DARK)
    ax_a.plot([-0.5, -0.5], [row_y - 0.15, row_y + sq + 0.15], color=ps.GREY, lw=2.5, ls=(0, (4, 3)))
    ax_a.text(-0.5, row_y + sq + 0.22, "reversal", ha="center", va="bottom", fontsize=ps.FS_ANNOT, color=ps.GREY)
    ax_a.text(4.8, row_y + sq / 2, "trials after reversal", ha="left", va="center", fontsize=ps.FS_ANNOT,
              color=ps.DARK)
    # fast / slow examples (reward on each of the 5 trials)
    examples = [
        ("Fast Adaptation", [1, 0, 1, 1, 1], "Fast adaptation", f"accuracy ≥ {fast_thr}", 0.75),
        ("Slow Adaptation", [0, 0, 1, 0, 0], "Slow adaptation", f"accuracy < {fast_thr}", -0.65),
    ]
    for key, outcomes, name, rule, yy in examples:
        c = C[key]
        for t, o in enumerate(outcomes):
            ax_a.add_patch(Rectangle((t - sq / 2, yy), sq, sq, facecolor=c if o else "white",
                                     edgecolor=c, lw=1.8))
        ax_a.text(4.8, yy + sq / 2 + 0.05, name, ha="left", va="bottom", fontsize=ps.FS_ANNOT, color=c,
                  fontweight="bold")
        ax_a.text(4.8, yy + sq / 2 - 0.05, rule, ha="left", va="top", fontsize=ps.FS_ANNOT, color=ps.DARK)
    ax_a.text(-3.4, 0.75 + sq / 2, "e.g.", ha="left", va="center", fontsize=ps.FS_ANNOT, color=ps.GREY)
    ax_a.text(-3.4, -0.65 + sq / 2, "filled =\nrewarded", ha="left", va="center", fontsize=ps.FS_ANNOT,
              color=ps.GREY, linespacing=1.1)

    ps.save(fig, out_path)
    plt.close(fig)
    ps.assert_text_is_text(out_path)
    return {
        "random_exploration_accuracy_threshold": acc_rand,
        "directed_exploration_accuracy_threshold": acc_dir,
        "directed_exploration_switch_threshold": sw_dir,
        "bias_deviation_threshold": dev_thr,
        "bias_prright_threshold_low": pr_lo,
        "bias_prright_threshold_high": pr_hi,
        "rolling_window": W,
        "adaptation_window": adapt_win,
        "adaptation_fast_accuracy_threshold": fast_thr,
    }


# =============================================================================
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task-overview-dir", default=DEFAULT_TASK_OVERVIEW)
    p.add_argument("--config", default=DEFAULT_CONFIG)
    p.add_argument("--only", nargs="*", default=None, help="subset of {S1_01,S1_02,S1_04}")
    args = p.parse_args()
    ps.apply()
    os.makedirs(FIG_DIR, exist_ok=True)
    only = set(args.only) if args.only else {"S1_01", "S1_02", "S1_04"}

    manifest = {"figures": [], "scripts": [os.path.abspath(__file__)], "not_built": [], "notes": ""}

    if "S1_01" in only:
        out = os.path.join(FIG_DIR, "S1_01_task_progression.svg")
        build_s1_01(out)
        manifest["figures"].append({
            "id": "S1_01",
            "file": out,
            "title": "Task progression: VDT → VDT with reversals → 2-ABT",
            "description": ("Schematic of the three touchscreen stages drawn side by side. For each stage a "
                            "timeline of P(reward) for the two options across 4 blocks of 20 trials: VDT = 1/0 with "
                            "cued block changes (new stimulus pair in new quadrants, solid vertical line); VDT with "
                            "reversals = the same two stimuli at fixed positions, 1/0 reversing at uncued points "
                            "(dashed); 2-ABT = two identical stimuli at fixed positions, 0.8/0.2 reversing at uncued "
                            "points. Mini screens above each block show the stimuli and their positions. "
                            "Deterministic stages use COND_COLORS['100-0'], the 2-ABT uses COND_COLORS['80-20']."),
            "data_sources": [
                "manuscript_full.txt (Methods: Task Design, Task Progression; scratchpad extract)",
                os.path.join(REPO, "Final_Paper_Pipeline/notebooks/Fig1.ipynb") + " (panel a legend)",
                os.path.join(REPO, "Final_Paper_Pipeline/notebooks/Fig2.ipynb") + " (panel a legend)",
                os.path.join(REPO, "Final_Paper_Pipeline/notebooks/Fig3.ipynb") + " (panel a legend)",
            ],
            "key_numbers": [
                "P(reward) 1 / 0 in VDT and VDT with reversals; 0.8 / 0.2 in the 2-ABT (Methods, Fig 1-3 legends)",
                "Block length drawn as 20 trials x 4 blocks for illustration only (Methods: blocks are of variable length)",
            ],
            "caveats": [
                "Schematic, not data: block lengths and the number of blocks are illustrative; real blocks were of variable length.",
                "The Fig 2 legend notes that in the reversal stage a reversal block was followed by a cued transition to two new stimuli in new locations; the schematic shows only the uncued reversals, as specified.",
                "Stimulus shapes/positions are placeholders chosen to convey 'new pair, new quadrants' (VDT), 'same pair, fixed positions' (reversals) and 'identical stimuli, fixed positions' (2-ABT); they are not the actual stimuli.",
            ],
            "size_in": "12.0 x 6.4",
        })

    if "S1_02" in only:
        out = os.path.join(FIG_DIR, "S1_02_trials_per_task.svg")
        pa = os.path.join(args.task_overview_dir, "per_animal_trials_by_task.csv")
        tt = os.path.join(args.task_overview_dir, "task_totals.csv")
        kn, totals = build_s1_02(pa, tt, out)
        key = []
        for t in TASKS:
            row = totals.loc[totals["task"] == t].iloc[0]
            key.append(f"{t}: {int(row['n_trials']):,} trials, {int(row['n_sessions'])} sessions, "
                       f"{int(row['n_animals'])} animals; mean trials/session across animals = "
                       f"{kn[t]['mean_trials_per_session_across_animals']:.1f} ± {kn[t]['sem']:.1f} SEM "
                       f"(task_totals.csv / per_animal_trials_by_task.csv)")
        manifest["figures"].append({
            "id": "S1_02",
            "file": out,
            "title": "Trials per session and total trials per task",
            "description": ("Left: trials per session (mean across that animal's sessions), one dot per animal in the "
                            "marmoset animal colours, with the across-animal mean ± SEM as a bar; animals with < 5 "
                            "sessions are open circles (same convention as analyses/task_overview). Right: total trials "
                            "per task with n sessions and n animals annotated. Bars are tinted by reward schedule "
                            "(deterministic 100-0 vs probabilistic). Task order VDT, VDT with reversals, 2-ABT. "
                            "Colony-wide (10 animals across tasks), not restricted to the 5-animal 2-ABT cohort."),
            "data_sources": [pa, tt, os.path.join(args.task_overview_dir, "build_task_overview.py")],
            "key_numbers": key + [
                f"Unstable (< 5 sessions) animals: VDT {kn['VDT']['n_unstable']} (Tuna, 1 session), "
                f"2ABT {kn['2ABT']['n_unstable']} (Coral, 1 session, 3 trials) (per_animal_trials_by_task.csv)",
            ],
            "caveats": [
                "Values are read directly from the task_overview CSVs (computed 2026-09-23 from the Drive merge preprocessed_master_merged_data_with_metadata_20260918.csv); not recomputed here.",
                "The '2ABT' slice in task_overview includes both 80-20 and 90-10 sessions (Task_Type == 'Reversal'); 'VDT-reversal' is WhereTask at 100-0; 'VDT' is WhatTask at any probability.",
                "Dots are now coloured by animal (the source figure coloured them by task); the mean ± SEM bar and open-circle convention are unchanged.",
            ],
            "size_in": "12.0 x 7.2",
        })

    if "S1_04" in only:
        out = os.path.join(FIG_DIR, "S1_04_state_definitions.svg")
        thr = build_s1_04(args.config, out)
        manifest["figures"].append({
            "id": "S1_04",
            "file": out,
            "title": "How states are defined",
            "description": ("Left: the rolling-accuracy x rolling-switch-rate plane with the regions classify_state_v7 "
                            "assigns when no Bias or Adaptation label applies: Random Exploration (accuracy < 0.4, "
                            "checked first), Directed Exploration (0.4 ≤ accuracy ≤ 0.6 and switch rate ≥ 0.2), "
                            "Exploitation otherwise. Dots mark the values attainable with a full 5-trial window, "
                            "coloured by assigned state. Right top: the side-bias rule on a rolling-P(right) number "
                            "line (fires when |P(right) − expected P(right)| > 0.4; P(right) < 0.4 → Left Bias, "
                            "> 0.6 → Right Bias; expected P(right) = 0.8 or 0.2 in the 2-ABT). Right bottom: the "
                            "Adaptation window (first 5 trials after a reversal), labelled Fast if ≥ 3 of the 5 "
                            "trials were rewarded (accuracy ≥ 0.6), else Slow."),
            "data_sources": [
                args.config + " (state_taxonomy.classify_updated, adaptation_window, adaptation_fast_accuracy_threshold)",
                os.path.join(REPO, "Final_Paper_Pipeline/src/behavior_metrics/state_classifier.py") + " (classify_state_v7 branch order)",
            ],
            "key_numbers": [f"{k} = {v} (config.yaml)" for k, v in thr.items()],
            "caveats": [
                "Rolling accuracy is reward-based (rolling mean of Outcome_Binary), per state_features.py; in the 80-20 task this is the reward rate, not P(high-prob choice).",
                "Bias branch exactness: in classify_state_v7 the sub-branch is 'Left Bias if P(right) < 0.4 else Right Bias' when the better side is right, and 'Right Bias if P(right) > 0.6 else Left Bias' when it is left. With expected P(right) = 0.8/0.2 (2-ABT) a deviation > 0.4 always lands in the drawn zones, so the number line is exact for the 80-20 task; for the 100-0 reconstruction (expected 1.0/0.0) the else-branches can fire for P(right) in [0.4, 0.6] -- not shown.",
                "Rolling features use min_periods = 3, so the first trials of a session can take values other than multiples of 0.2; the dots show the full-window values only.",
                "Adaptation labels are assigned only to blocks entered via a detected block transition (a session's opening block is never Adaptation), and the fast/slow label is a block-level property shared by all 5 trials of the window (state_classifier.py docstring).",
                "The Bias rule is evaluated before the exploration/exploitation rule; Adaptation labels pre-empt both.",
            ],
            "size_in": "12.0 x 7.2",
        })

    manifest["notes"] = ("S1_01 is a drawn schematic; S1_02 restyles existing CSV content; S1_04 encodes the "
                         "config.yaml thresholds and classify_state_v7 branch order without recomputation.")
    manifest_path = os.path.join(HERE, "manifest_task.json")
    if os.path.exists(manifest_path):  # --only: keep entries for figures not rebuilt in this run
        prev = json.load(open(manifest_path))
        built = {f["id"] for f in manifest["figures"]}
        manifest["figures"] += [f for f in prev.get("figures", []) if f["id"] not in built]
        manifest["figures"].sort(key=lambda f: f["id"])
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
