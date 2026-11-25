"""Panel rendering for Figure 1, stage 3 (panels g, h, i: representative
session, re-engagement within block, re-engagement across block transitions).

Restyled 2026-11-20 to reproduce the SUBMITTED Figure 1 (v11 forSUB page 1):
source drawing code from _source_archive/by_figure/Fig1/04_LocationBasedShifting.ipynb
(CELL 16 In[43] for g; In[47] 'Bout_Length_Distribution.svg' for the h/i
sub-panels) plus the Illustrator edits (block ID row, blue 'break across blocks'
lines, lower-case labels, italic panel titles, 7 pt sub-panel type). Axes at the
submitted sizes (config fig1.panel_axes_in).

Values come from behavior_metrics/reengagement.py, which since 2026-11-20
uses the bout definition of the cells that drew the submitted panels (bouts of
>= 10 trials; see that module). Kept from the revision: the h/i start/end bars
carry per-animal dots (editorial checklist).

plot_disengagement_accuracy is not used by any notebook and was not restyled.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgba
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats as scipy_stats

from .style import clean_axes, mean_with_error, jitter
from ..io.source_data import record
from ..features.history_encoding import sort_animals


def plot_disengagement_accuracy(df_high_iti_outcome, config, out_path):
    """No dedicated source cell exists for this panel (see module
    docstring) -- rendered as a per-animal bar + jittered-scatter plot in
    the notebook's own established style for single summary statistics
    (CELL 7 / CELL 8's template), using the same "coral" color the source
    uses for the long-ITI/disengaged condition in CELL 11's Panel D.

    `df_high_iti_outcome` here is the trial-level Series as before (no
    animal breakdown available at that call site), so unlike the CELL 7/8
    template this remains a single bar; n= is still annotated to match the
    source's own sample-size-labeling convention (CELL 11, lines 1294-1296).
    """
    fontsize = config["plotting"]["fontsize"]
    lw = config["plotting"]["line_width"]
    data = df_high_iti_outcome

    fig, ax = plt.subplots(figsize=(2, 3))
    mean, sem = data.mean(), scipy_stats.sem(data)
    # ED-7: mean line +/- SEM in place of the bar. The input is the
    # trial-level outcome Series (binary), with no per-animal breakdown at
    # this call site, so no individual points are overlaid.
    mean_with_error(ax, [0], [mean], [sem], colors="coral", lw=lw, width=0.6)
    ax.text(0, mean + sem + 0.02, f"n={len(data):,}", ha="center", fontsize=fontsize - 1)
    record(out_path, pd.DataFrame({"condition": ["ITI > 60s"], "accuracy": [mean], "sem": [sem], "n_trials": [len(data)]}),
           note="One row; accuracy/sem are the trial-level mean and SEM of outcome on trials following an ITI > 60 s, n_trials the trial count")
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=lw, alpha=0.5)
    ax.set_xticks([0])
    ax.set_xticklabels(["ITI > 60s"], fontsize=fontsize)
    ax.set_ylabel("Accuracy", fontsize=fontsize)
    ax.set_ylim(0, 1.0)
    clean_axes(ax)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# Bout-rank colours of the submitted panels g-i (source cells In[43]/In[47]:
# blue, orange, red). The pipeline had recoloured bout 3 reddish purple (#CC79A7)
# on the grounds that a green bout 3 sat next to red bars; the submitted bout 3
# is red and no green is used in these panels, so the submitted colours are kept.
_BOUT_RANK_COLORS = {1: "#3498db", 2: "#f39c12", 3: "#e74c3c"}
_SECOND_BAR_GREY = "#9b9c9c"   # 'last 3+ trials' bars, sampled from the submitted page


def _composite_axes(config, key):
    """Figure with the three sub-axes of panel h or i at the submitted sizes and
    horizontal positions (config fig1.panel_axes_in[key]: [w, h, x_bar, x_box],
    inches; x_* are the left edges of the bar and box axes relative to the line
    axes). Leaves room above for the italic panel title."""
    w, h, x_bar, x_box = config["fig1"]["panel_axes_in"][key]
    left, right, bottom, top = 0.42, 0.1, 0.42, 0.3
    W, H = left + x_box + w + right, bottom + h + top
    fig = plt.figure(figsize=(W, H))
    axes = [fig.add_axes([(left + x) / W, bottom / H, w / W, h / H]) for x in (0.0, x_bar, x_box)]
    return fig, axes, (left, bottom, h, W, H)


def _accuracy_ylim(lo_values, hi_values, submitted_lo):
    """The submitted lower limit if every drawn value fits, else the next 0.1 below."""
    lo = float(np.nanmin(lo_values))
    ymin = submitted_lo if lo >= submitted_lo else np.floor(lo * 10) / 10
    ymax = 1.0 if float(np.nanmax(hi_values)) <= 1.0 else 1.05
    return ymin, ymax


def plot_reengagement_composite(position_df, start_end_df, bout_df, bout_ranks, title, config, out_path,
                                panel="h", mean_legend_loc="lower right"):
    """Panels h/i as submitted (source In[47] 'Bout_Length_Distribution.svg' +
    Illustrator): italic title; (left) accuracy across the first trials of a bout,
    'o-' line per bout rank with SEM shading, legend 'bout 1-3'; (middle) bars of
    start (first 3 trials, bout colour) and end (last 3+ trials, grey with a bout-
    colour edge) accuracy +/- SEM joined by a bout-colour line, with the individual
    observations as dots (editorial checklist; per-animal means); (right) bout-length boxplots in the
    bout colours, black median, white diamond = mean. `panel` selects the
    submitted axes geometry (config fig1.panel_axes_in.h / .i)."""
    p = config["plotting"]
    fs = p["fontsize"] - 1          # the submitted h/i sub-panels use 7 pt type
    lw = p["line_width"]
    animal_colors = p["animal_colors"]
    rng = np.random.default_rng(config["random_seed"])
    colors = {r: _BOUT_RANK_COLORS.get(r, "gray") for r in bout_ranks}

    fig, (ax_line, ax_bar, ax_box), (left, bottom, h, W, H) = _composite_axes(config, panel)
    fig.text((left - 0.05) / W, (bottom + h + 0.1) / H, title, fontsize=p["fontsize"], style="italic",
             ha="left", va="bottom")

    # Left: performance across the first N trials, one line per bout rank
    lows, highs = [], []
    for rank in bout_ranks:
        d = position_df[position_df["bout_rank"] == rank]
        ax_line.plot(d["trial_in_bout"], d["mean"], "o-", color=colors[rank], linewidth=2, markersize=5,
                     alpha=0.9, label=f"bout {rank}")
        ax_line.fill_between(d["trial_in_bout"], d["mean"] - d["sem"], d["mean"] + d["sem"], color=colors[rank],
                             alpha=0.2, linewidth=0)
        lows.append((d["mean"] - d["sem"].fillna(0)).min())
        highs.append((d["mean"] + d["sem"].fillna(0)).max())
    ax_line.axhline(0.5, color="gray", linestyle="--", linewidth=1, alpha=0.5)
    ax_line.set_xlabel("trial within bout", fontsize=fs, labelpad=1)
    ax_line.set_ylabel("accuracy", fontsize=fs, labelpad=2)
    max_t = int(position_df["trial_in_bout"].max())
    ax_line.set_xlim(-0.5, max_t + 0.5)
    ax_line.set_xticks(range(0, max_t + 1, 5))
    ax_line.legend(fontsize=fs, frameon=False, loc="lower right", handlelength=2.2, labelspacing=0.1,
                   borderaxespad=0.1, handletextpad=0.4)

    # Middle: start vs end accuracy per bout rank (bars +/- SEM) with the
    # individual observations. Panel h's points are per-animal means of the
    # per-bout start/end accuracy (bout_df carries start_acc/end_acc); panel i's
    # start_end_df is built in the notebook from the per-position trace, so its
    # points are the per-position means inside each window.
    x_pos = np.arange(len(start_end_df))
    width = 0.35
    ranks = list(start_end_df["bout_rank"])
    first_c = [colors.get(r, "gray") for r in ranks]
    ax_bar.bar(x_pos - width / 2, start_end_df["start_mean"], width, color=first_c, alpha=0.7, edgecolor="black",
               linewidth=lw, zorder=2)
    ax_bar.bar(x_pos + width / 2, start_end_df["end_mean"], width, color=_SECOND_BAR_GREY,
               edgecolor=[to_rgba(c, 0.5) for c in first_c], linewidth=lw * 2, zorder=2)
    for xs, m, e in ((x_pos - width / 2, start_end_df["start_mean"], start_end_df["start_sem"]),
                     (x_pos + width / 2, start_end_df["end_mean"], start_end_df["end_sem"])):
        ax_bar.errorbar(xs, m, yerr=e, fmt="none", color="black", linewidth=lw, capsize=3, capthick=lw, zorder=10)
    for i, c in enumerate(first_c):
        ax_bar.plot([i - width / 2, i + width / 2], [start_end_df["start_mean"].iloc[i], start_end_df["end_mean"].iloc[i]],
                    color=c, linewidth=2, alpha=0.8, zorder=6)
    # Dots: per-animal means of the bouts' start/end accuracy (editorial
    # checklist; the bars are the submitted mean +/- SEM over sessions' bouts).
    point_rows = []
    bar_lows = list(start_end_df["start_mean"] - start_end_df["start_sem"]) + \
        list(start_end_df["end_mean"] - start_end_df["end_sem"])
    for i, rank in enumerate(ranks):
        bd = bout_df[bout_df["bout_rank"] == rank]
        for col, offset, window in (("start_acc", -width / 2, "start"), ("end_acc", width / 2, "end")):
            per_animal = bd.groupby("animal")[col].mean().dropna()
            xs = i + offset + jitter(rng, len(per_animal), half_width=0.07)
            ax_bar.scatter(xs, per_animal.values, s=8,
                           color=[animal_colors.get(a, "#888") for a in per_animal.index],
                           edgecolor="black", linewidth=0.3, alpha=0.7, zorder=5)
            bar_lows += list(per_animal.values)
            point_rows.append(pd.DataFrame({"bout_rank": rank, "window": window, "animal": per_animal.index,
                                            "accuracy": per_animal.values}))
    ax_bar.axhline(0.5, color="gray", linestyle="--", linewidth=1, alpha=0.5, zorder=1)
    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels([f"bout {r}" for r in ranks])
    ax_bar.set_ylabel("accuracy", fontsize=fs, labelpad=2)
    ax_bar.set_xlim(-0.6, len(x_pos) - 0.4)
    k = len(ranks)
    first_h = tuple(Patch(facecolor=to_rgba(c, 0.7), edgecolor="black", linewidth=lw) for c in first_c)
    last_h = tuple(Patch(facecolor=_SECOND_BAR_GREY, edgecolor=to_rgba(c, 0.5), linewidth=lw * 2) for c in first_c)
    ax_bar.legend([first_h, last_h], [f"first {config['fig1']['bout_start_end_window']} trials",
                                      f"last {config['fig1']['bout_start_end_window']}+ trials"],
                  handler_map={tuple: HandlerTuple(ndivide=None, pad=0.35)}, fontsize=fs, frameon=False,
                  loc="upper left", bbox_to_anchor=(0.05, 1.04), handlelength=0.9 * k + 0.35 * (k - 1),
                  handleheight=0.9, labelspacing=0.05, handletextpad=0.35, borderaxespad=0.0)

    # Both accuracy axes share one range: the submitted lower limit (0.5 for h,
    # 0.3 for i) unless a drawn value falls below it.
    # The line keeps the submitted range (0.5 for h, 0.3 for i) unless a value
    # falls below it. The bars' axis extends down to the lowest animal dot, and
    # runs above 1.0 (spine and ticks stop at 1.0) so the legend clears the dots.
    submitted_lo = config["fig1"]["reengagement_ylim_low"][panel]
    ylo, yhi = _accuracy_ylim(lows, highs, submitted_lo)
    ax_line.set_ylim(ylo, yhi)
    ax_line.yaxis.set_major_locator(plt.MultipleLocator(0.1 if ylo >= 0.5 else 0.2))
    blo, _ = _accuracy_ylim(bar_lows, [1.0], submitted_lo)
    step = 0.1 if blo >= 0.5 else 0.2
    ax_bar.set_ylim(blo, 1.0 + 0.28 * (1.0 - blo))
    ax_bar.set_yticks(np.round(np.arange(blo, 1.0 + 1e-9, step), 2))
    ax_bar.spines["left"].set_bounds(blo, 1.0)

    # Right: boxplot of bout lengths (n_trials) per rank
    box_data = [bout_df[bout_df["bout_rank"] == r]["n_trials"].values for r in bout_ranks]
    bp = ax_box.boxplot(box_data, positions=range(len(bout_ranks)), patch_artist=True, widths=0.6,
                        showfliers=False,   # the submitted panels show no outliers
                        medianprops=dict(color="black", linewidth=1.5), boxprops=dict(linewidth=lw),
                        whiskerprops=dict(linewidth=lw), capprops=dict(linewidth=lw),
                        flierprops=dict(marker="o", markersize=2, markerfacecolor="none",
                                        markeredgecolor="#505152", markeredgewidth=0.4))
    for patch, rank in zip(bp["boxes"], bout_ranks):
        patch.set_facecolor(colors[rank])
        patch.set_alpha(0.7)
        patch.set_edgecolor("black")
    for i, vals in enumerate(box_data):
        ax_box.scatter(i, np.mean(vals), s=10, color="white", marker="D", edgecolor="black", linewidth=1,
                       zorder=10, label="mean" if i == 0 else None)
    ax_box.set_xticks(range(len(bout_ranks)))
    ax_box.set_xticklabels([f"bout {r}" for r in bout_ranks])
    ax_box.set_ylabel("bout length (# trials)", fontsize=fs, labelpad=2)
    box_ylim = config["fig1"].get("bout_box_ylim", {}).get(panel)
    if box_ylim:
        ax_box.set_ylim(*box_ylim)
    else:
        ax_box.set_ylim(bottom=0)
    ax_box.yaxis.set_major_locator(plt.MultipleLocator(20))
    ax_box.legend(fontsize=fs, frameon=False, loc=mean_legend_loc, handletextpad=0.1, borderaxespad=0.0,
                  handlelength=1.0)

    for ax in (ax_line, ax_bar, ax_box):
        clean_axes(ax)
        ax.grid(axis="y", alpha=0.3, linestyle=":", linewidth=lw)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", labelsize=fs, length=p["tick_length"])

    record(out_path, position_df[position_df["bout_rank"].isin(bout_ranks)], suffix="position_curves",
           note="One row per bout rank x trial-in-bout bin (left panel; bin labelled by its first trial, 0-indexed); mean/sem/n are the accuracy pooled over all trials of all bouts in that bin, its SEM and trial count")
    record(out_path, start_end_df, suffix="start_end_means",
           note="One row per bout rank (middle panel bars); start_mean/start_sem = mean and SEM over bouts of accuracy on trials 1-3, end_mean/end_sem = the same for trial 8 onward; Wilcoxon p values paired over bouts (sessions) and over animal means")
    if point_rows:
        record(out_path, pd.concat(point_rows, ignore_index=True), suffix="start_end_points",
               note="One row per plotted point in the middle panel: per-animal mean of the bouts' start (trials 1-3) or end (trial 8 onward) accuracy")
    box_cols = [c for c in ("session_id", "animal", "bout_rank", "n_trials") if c in bout_df.columns]
    record(out_path, bout_df[bout_df["bout_rank"].isin(bout_ranks)][box_cols], suffix="bout_lengths",
           note="One row per bout (right panel boxplot; diamond = mean); n_trials is the bout length in trials")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


_BLOCK_GREYS = ["#bdbec0", "#939598", "#6d6e71", "#3a3a3c"]   # block ID row, sampled from the submitted page
_WITHIN_BLOCK_BREAK = "#f26265"                                 # red dashed bout breaks (ITI row), sampled
_WITHIN_BLOCK_BREAK_ACC = "#f69779"                             # same lines in the accuracy row, sampled
_THRESHOLD_LINE = "#f68f91"                                     # 15 s break threshold, sampled
_ACROSS_BLOCK_BREAK = "#3498db"                                 # blue solid block changes (submitted)


def plot_representative_session(session_df, bout_iti_threshold, config, out_path):
    """Panel g as submitted (CELL 16, In[43], + Illustrator): block ID row (grey
    bars 'Bl.1' ...), bout ID row (bars on a blue-to-red gradient, 'B1' ...),
    legend 'break across blocks' (solid blue) / 'break within block' (dashed red),
    ITI per trial ('o-', bout colour) with the break threshold as a light red
    dashed line, and the centred 5-trial rolling accuracy. Vertical lines: solid
    blue where a bout starts at a block change, dashed red where it starts after
    an ITI break within a block. Axes at the submitted sizes (fig1.panel_axes_in)."""
    p = config["plotting"]
    fs = p["fontsize"]
    lw = p["line_width"]
    tl = p["tick_length"]
    sz = config["fig1"]["panel_axes_in"]
    d = session_df.reset_index(drop=True).copy()
    d["continuous_trial"] = range(len(d))
    d["rolling_accuracy"] = d["Outcome"].rolling(window=5, min_periods=1, center=True).mean()

    # Local 1-indexed bout rank for this session only (gradient position).
    bout_order = {b: i + 1 for i, b in enumerate(d["bout_num"].unique())}
    d["Bout_Number"] = d["bout_num"].map(bout_order)
    n_bouts = d["Bout_Number"].max()
    d["block_segment"] = d["block_change"].astype(int).cumsum()
    bout_cmap = LinearSegmentedColormap.from_list("bout_gradient", ["#3498db", "#e74c3c"])

    def bout_color(b):
        return bout_cmap((b - 1) / max(n_bouts - 1, 1))

    # Vertical layout (inches) measured from the submitted page: block row, gap,
    # bout row, legend gap, ITI, gap, accuracy.
    W_ax = sz["g_iti"][0]
    left, right, bottom, top = 0.75, 0.1, 0.4, 0.05
    heights = [sz["g_block"][1], sz["g_bout"][1], sz["g_iti"][1], sz["g_accuracy"][1]]
    gaps = sz["g_gaps"]
    H = bottom + sum(heights) + sum(gaps) + top
    W = left + W_ax + right
    fig = plt.figure(figsize=(W, H))
    y = H - top
    axes = []
    for i, hgt in enumerate(heights):
        y -= hgt
        axes.append(fig.add_axes([left / W, y / H, W_ax / W, hgt / H], sharex=axes[0] if axes else None))
        if i < len(gaps):
            y -= gaps[i]
    ax_blk, ax_bout, ax_iti, ax_acc = axes
    in_per_trial = W_ax / (len(d) + 1)

    for ax, groups, label_fn, color_fn, tcolor, ylabel in (
            (ax_blk, d.groupby("block_segment"), lambda k, i: f"Bl.{i + 1}",
             lambda k, i: _BLOCK_GREYS[min(i, len(_BLOCK_GREYS) - 1)], "white", "block ID"),
            (ax_bout, d.groupby("Bout_Number"), lambda k, i: f"B{k}", lambda k, i: bout_color(k), "black", "bout ID")):
        for i, (k, g) in enumerate(groups):
            s, e = g["continuous_trial"].min(), g["continuous_trial"].max()
            ax.barh(0, e - s + 1, left=s - 0.5, height=1.0, color=color_fn(k, i), edgecolor="black", linewidth=lw)
            label = label_fn(k, i)
            # label a bar only if it fits (about 0.055 in per bold 8 pt character; the submitted
            # page labels every bar of the example, down to 'B5' and 'Bl.3')
            if (e - s + 1) * in_per_trial >= 0.055 * len(label) + 0.01:
                ax.text((s + e) / 2, 0, label, ha="center", va="center", fontsize=fs, fontweight="bold",
                        color=tcolor)
        ax.set_ylim(-0.5, 0.5)
        ax.set_yticks([])
        ax.set_ylabel(ylabel, fontsize=fs, rotation=0, ha="right", va="center", labelpad=2)
        for s_ in ("top", "right", "left", "bottom"):
            ax.spines[s_].set_visible(False)
        ax.tick_params(axis="x", bottom=False, labelbottom=False)

    starts = d.groupby("Bout_Number")["continuous_trial"].min()
    block_starts = set(d.loc[d["block_change"], "continuous_trial"])
    for ax, c_within in ((ax_iti, _WITHIN_BLOCK_BREAK), (ax_acc, _WITHIN_BLOCK_BREAK_ACC)):
        for b, st in starts.items():
            if b == 1:
                continue
            if st in block_starts:
                ax.axvline(st - 0.5, color=_ACROSS_BLOCK_BREAK, linestyle="-", linewidth=2, zorder=10)
            else:
                ax.axvline(st - 0.5, color=c_within, linestyle="--", linewidth=1.5,
                           zorder=10 if ax is ax_iti else 1)
    for b in sorted(d["Bout_Number"].unique()):
        g = d[d["Bout_Number"] == b]
        ax_iti.plot(g["continuous_trial"], g["ITI"], "o-", color=bout_color(b), linewidth=1.5, markersize=4, alpha=0.7)
        ax_acc.plot(g["continuous_trial"], g["rolling_accuracy"], "o-", color=bout_color(b), linewidth=2,
                    markersize=4, alpha=0.8)
    ax_iti.axhline(bout_iti_threshold, color=_THRESHOLD_LINE, linestyle="--", linewidth=1)
    finite_iti = d["ITI"].dropna()
    ax_iti.set_ylim(0, min(finite_iti.max() * 1.2, 60) if len(finite_iti) else 30)
    ax_iti.yaxis.set_major_locator(plt.MultipleLocator(20))
    ax_iti.set_ylabel("ITI (seconds)", fontsize=fs)
    handles = [Line2D([0], [0], color=_ACROSS_BLOCK_BREAK, linewidth=2.5, label="break across blocks"),
               Line2D([0], [0], color=_WITHIN_BLOCK_BREAK, linestyle="--", linewidth=1.5, alpha=0.7,
                      label="break within block")]
    ax_iti.legend(handles=handles, fontsize=fs - 1, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.98),
                  ncol=2, handlelength=2.6, columnspacing=1.8, handletextpad=0.4, borderaxespad=0.0)
    ax_acc.axhline(0.5, color="gray", linestyle="--", linewidth=lw, alpha=0.5)
    ax_acc.set_ylabel("accuracy", fontsize=fs)
    ax_acc.set_xlabel("Trial Number", fontsize=fs)
    ax_acc.set_ylim(0, 1.05)
    ax_acc.set_yticks([0, 0.5, 1.0])
    ax_acc.set_xlim(-1, len(d))
    for ax in (ax_iti, ax_acc):
        clean_axes(ax)
        ax.grid(axis="y", alpha=0.3, linestyle=":", linewidth=lw)
        ax.tick_params(axis="both", labelsize=fs, length=tl, labelbottom=True)
    fig.align_ylabels([ax_iti, ax_acc])

    trial_cols = [c for c in ("Session_ID", "Animal_Name", "Trial", "continuous_trial", "Block", "block_change",
                              "bout_num", "Bout_Number", "ITI", "Outcome", "rolling_accuracy") if c in d.columns]
    record(out_path, d[trial_cols],
           note="One row per plotted trial of the example session: only trials in bouts of >= 10 trials, placed end to end (continuous_trial), as on the submitted panel; Bout_Number is the within-session bout rank, ITI the inter-trial interval (s), rolling_accuracy the centred 5-trial mean of Outcome over the plotted trials; block_change marks a block change from the previous plotted trial (solid blue line), other bout starts follow an ITI break (dashed red line)")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
