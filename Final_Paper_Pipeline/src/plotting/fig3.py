"""Panel rendering for Figure 3 (two-armed bandit, 80/20, uncued reversals).

Restyled 2026-11-20 to reproduce the SUBMITTED Figure 3 exactly (v11 forSUB page 3,
ForBernardo/After_Lab_review/Figures_For_Submit_BioRXiv): the source notebook's
drawing code (06_Fig3_2ABT_v2.ipynb) plus the edits made afterwards in Illustrator
(lower-case labels, two-letter animal names, grey lose-switch bars, 'Bl.1'/'Bl.2'
block labels, orange dashed reversal lines, legend wording). Every axes is drawn at
the size measured from the submitted page (config fig3.panel_axes_in, inches) with the
type sizes measured there (config fig3.panel_font_pt), so the panels drop into the
submitted layout unchanged. Unlike Figure 2, the Figure 3 panels were rescaled in
Illustrator (c smaller, d larger), so the type is not 8 pt throughout.

Only the drawing changed. Every computed value, returned dict and Source Data table
is the same as in the previous version of this module (kept at
outputs/figures/Fig3/_previous_2026-11-20_pipeline_style/ for the SVGs). Panels a and
b used to be drawn by src/plotting/reversal_alignment.py; they are drawn here now
(that module is left unchanged for its other users).

Content kept from the revision (reviewer-driven, not style):
* every bar has its individual points overlaid (editorial checklist);
* panel a in true trial order (sorted by Trial = time order; see plot_exemplar_session).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats as scipy_stats

from .style import clean_axes, fixed_axes, abbrev
from ..io.source_data import record
from ..features.history_encoding import sort_animals
from ..behavior_metrics.wsls import summarize_by_animal

LINE_BLUE = "#3498db"          # 06, In[22]: cued colour, used for the single 2-ABT curve in b
REVERSAL_ORANGE = "#f39c12"    # uncued reversal (dashed), as in Figure 2
REWARDED_FILL = "#4aba6f"      # sampled from the submitted panel a (alpha 0.7 on white = #80cf9a)
UNREWARDED_EDGE = "#e74c3c"    # 06, In[23]; open circle in the submitted panel (alpha 0.7 = #ef8277)
TRACE_COLORS = ["#e91e63", "#9b59b6"]   # 06, In[23] BLOCK_COLORS: block 1 pink, block 2 purple


def _p(config):
    return config["plotting"]


def _fonts(config, panel):
    """(tick, y label, x label) sizes in pt measured from the submitted panel."""
    return config["fig3"]["panel_font_pt"][panel]


def _ticks(ax, config, size, axis="both"):
    ax.tick_params(axis=axis, labelsize=size, length=_p(config)["tick_length"], width=_p(config)["line_width"])


def _single_bars(ax, animals, data, config, rng, dot_size, width=0.35):
    """One bar per animal as in the submitted panel c (06, In[29]/In[39]): animal
    colour at alpha 0.7 with a black edge, black SEM bar with caps, sessions as
    jittered dots. `data`: dict animal -> (mean, sem, points)."""
    lw = _p(config)["line_width"]
    colors = [_p(config)["animal_colors"][a] for a in animals]
    x = np.arange(len(animals))
    m = [data[a][0] for a in animals]
    e = [data[a][1] for a in animals]
    ax.bar(x, m, width, color=colors, alpha=0.7, edgecolor="black", linewidth=lw, zorder=2)
    ax.errorbar(x, m, yerr=e, fmt="none", color="black", linewidth=lw, capsize=3, capthick=lw, zorder=10)
    for i, a in enumerate(animals):
        pts = np.asarray(data[a][2], dtype=float)
        if len(pts):
            ax.scatter(x[i] + rng.uniform(-0.15, 0.15, size=len(pts)), pts, s=dot_size, color=colors[i],
                       alpha=0.6, edgecolor="black", linewidth=0.3, zorder=5)
    return x


def _animal_x(ax, x, animals, config, fs_tick, fs_xlabel):
    ax.set_xticks(x)
    ax.set_xticklabels(abbrev(animals, config), rotation=45, ha="right", rotation_mode="anchor")
    ax.set_xlabel("animal", fontsize=fs_xlabel)


def _per_animal(df, col, animals):
    """dict animal -> (mean, sem, points) over that animal's sessions (same
    mean/sem as the Source Data animal_means table)."""
    out = {}
    for a in animals:
        v = df[df["animal"] == a][col].dropna()
        out[a] = (v.mean(), scipy_stats.sem(v), v.to_numpy())
    return out


def plot_trials_to_criterion(ttc_clean, config, out_path):
    """Panel c (top): trials to criterion per animal as the submitted panel (06,
    In[29]): bar = mean across the animal's sessions, SEM bar, sessions as dots;
    no x labels (the late-accuracy panel below carries them)."""
    fs_t, fs_y, _ = _fonts(config, "c")
    animals = sort_animals(ttc_clean["animal"].unique().tolist(), _p(config)["animal_order"])
    summary = {}
    for animal in animals:
        animal_data = ttc_clean[ttc_clean["animal"] == animal]["trials_to_criterion"]
        summary[animal] = {"mean": animal_data.mean(), "sem": scipy_stats.sem(animal_data), "n": len(animal_data)}
    data = ttc_clean["trials_to_criterion"]

    rng = np.random.default_rng(config["random_seed"])
    w, h = config["fig3"]["panel_axes_in"]["c_top"]
    fig, ax = fixed_axes(w, h, bottom=0.15, top=0.1)
    x = _single_bars(ax, animals, _per_animal(ttc_clean, "trials_to_criterion", animals), config, rng,
                     config["fig3"]["dot_size"]["c"])
    ax.set_xticks(x)
    ax.set_xticklabels([])
    ax.set_xlim(-0.4, len(animals) - 0.6)
    lo, hi = config["fig3"]["ttc_ylim"]
    ax.set_ylim(lo, max(hi, float(ttc_clean["trials_to_criterion"].max()) * 1.05))
    ax.set_yticks([0, 5, 10, 15])
    ax.set_ylabel("trials to criterion", fontsize=fs_y)
    clean_axes(ax)
    ax.grid(axis="y", alpha=0.3, linestyle=":", linewidth=_p(config)["line_width"])
    _ticks(ax, config, fs_t)

    record(out_path, pd.DataFrame([{"animal": a, **summary[a]} for a in animals]), suffix="animal_means",
           note="one row per animal: mean trials to criterion (bar), SEM (error bar), n sessions")
    record(out_path, ttc_clean, suffix="sessions",
           note="one row per session (jittered dots); columns: session_id, animal, trials_to_criterion",
           columns=["session_id", "animal", "trials_to_criterion"])
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {"mean": data.mean(), "sem": scipy_stats.sem(data), "n": len(data)}


def plot_late_accuracy(late_acc_df, config, out_path):
    """Panel c (bottom): late accuracy per animal as the submitted panel (06,
    In[39]): bars with session dots, grey dashed reference line at
    fig3.late_accuracy_ref_line (0.9 on the submitted panel; the notebook drew 0.8)."""
    fs_t, fs_y, fs_x = _fonts(config, "c")
    lw = _p(config)["line_width"]
    data = late_acc_df["late_accuracy"].dropna()
    animals = sort_animals(late_acc_df["animal"].unique().tolist(), _p(config)["animal_order"])
    summary = {}
    for animal in animals:
        animal_data = late_acc_df[late_acc_df["animal"] == animal]["late_accuracy"].dropna()
        summary[animal] = {"mean": animal_data.mean(), "sem": scipy_stats.sem(animal_data), "n": len(animal_data)}

    rng = np.random.default_rng(config["random_seed"])
    w, h = config["fig3"]["panel_axes_in"]["c_bottom"]
    fig, ax = fixed_axes(w, h, top=0.1)
    x = _single_bars(ax, animals, _per_animal(late_acc_df, "late_accuracy", animals), config, rng,
                     config["fig3"]["dot_size"]["c"])
    ax.axhline(config["fig3"]["late_accuracy_ref_line"], color="gray", linestyle="--", linewidth=lw, alpha=0.5)
    _animal_x(ax, x, animals, config, fs_t, fs_x)
    ax.set_xlim(-0.4, len(animals) - 0.6)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_ylabel("late accuracy", fontsize=fs_y)
    clean_axes(ax)
    ax.grid(axis="y", alpha=0.3, linestyle=":", linewidth=lw)
    _ticks(ax, config, fs_t)

    record(out_path, pd.DataFrame([{"animal": a, **summary[a]} for a in animals]), suffix="animal_means",
           note="one row per animal: mean late accuracy (bar), SEM (error bar), n sessions")
    record(out_path, late_acc_df, suffix="sessions",
           note="one row per session (jittered dots); columns: session_id, animal, late_accuracy",
           columns=["session_id", "animal", "late_accuracy"])
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {"mean": data.mean(), "sem": scipy_stats.sem(data), "n": len(data)}


def plot_wsls(wsls_sessions, pooled_wsls, config, out_path):
    """Panel d: win-stay / lose-switch per animal as the submitted panel (06, In[27]
    + Illustrator edits): paired bars (win-stay in the animal colour, lose-switch grey
    with a light animal-colour edge), SEM bars, every session as a dot (the source
    does not filter the dots here), legend 'win-stay' / 'lose-switch' at the top right.
    The notebook's red dashed line at 1 is not on the submitted panel.

    `pooled_wsls` still drives the values manifest and is untouched."""
    p = _p(config)
    lw = p["line_width"]
    fs_t, fs_y, fs_x = _fonts(config, "d")
    per_animal = summarize_by_animal(wsls_sessions).set_index("animal")
    animals = sort_animals(per_animal.index.tolist(), p["animal_order"])
    colors = [p["animal_colors"][a] for a in animals]
    grey = config["fig3"]["second_bar_grey_d"]
    dot = config["fig3"]["dot_size"]["d"]

    rng = np.random.default_rng(config["random_seed"])
    w, h = config["fig3"]["panel_axes_in"]["d"]
    fig, ax = fixed_axes(w, h)
    x = np.arange(len(animals))
    width = 0.35
    for side, mcol, scol, kw, alpha in [
            (-1, "win_stay_mean", "win_stay_sem", dict(color=colors, alpha=0.7, edgecolor="black"), 0.6),
            (+1, "lose_shift_mean", "lose_shift_sem",
             dict(color=grey, edgecolor=[to_rgba(c, 0.5) for c in colors]), 0.4)]:
        xs = x + side * width / 2
        m = per_animal.loc[animals, mcol].to_numpy()
        e = per_animal.loc[animals, scol].to_numpy()
        ax.bar(xs, m, width, linewidth=lw * (1 if side < 0 else 1.2), zorder=2, **kw)
        ax.errorbar(xs, m, yerr=e, fmt="none", color="black", linewidth=lw * 1.5, capsize=4,
                    capthick=lw * 1.5, zorder=10)
        col = "win_stay" if side < 0 else "lose_shift"
        for i, a in enumerate(animals):
            pts = wsls_sessions.loc[wsls_sessions["animal"] == a, col].to_numpy()
            if len(pts):
                ax.scatter(xs[i] + rng.uniform(-0.1, 0.1, size=len(pts)), pts, s=dot, color=colors[i],
                           alpha=alpha, edgecolor="black", linewidth=0.3, zorder=5)
    _animal_x(ax, x, animals, config, fs_t, fs_x)
    ax.set_ylabel("probability", fontsize=fs_y)
    ax.set_ylim(0, 1.1)
    ax.set_yticks([0, 0.5, 1.0])
    handles = [Patch(facecolor=config["fig3"]["wsls_legend_first_color"], edgecolor="black", linewidth=lw,
                     label="win-stay"),
               Patch(facecolor=grey, edgecolor=to_rgba(colors[0], 0.5), linewidth=lw * 1.2, label="lose-switch")]
    ax.legend(handles=handles, fontsize=config["fig3"]["legend_font_pt"]["d"], frameon=False, loc="lower right",
              bbox_to_anchor=(0.97, 0.94), ncol=2, handlelength=1.2, handleheight=1.2, handletextpad=0.4,
              columnspacing=1.0, borderaxespad=0.0)
    clean_axes(ax)
    ax.grid(axis="y", alpha=0.3, linestyle=":", linewidth=lw)
    _ticks(ax, config, fs_t)

    record(out_path, per_animal.loc[animals].reset_index(), suffix="animal_means",
           note="one row per animal: win-stay / lose-shift mean (bar) and SEM (error bar) "
                "across that animal's sessions, n_sessions")
    record(out_path, wsls_sessions, suffix="sessions",
           note="one row per session (jittered dots); columns: session_id, animal, win_stay, lose_shift, "
                "n_win, n_lose",
           columns=["session_id", "animal", "win_stay", "lose_shift", "n_win", "n_lose"])
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_switch_by_history(per_animal, overall, config, out_path):
    """Panel e: p(switch) by the last three outcomes as the submitted panel (06,
    In[24] + Illustrator edits): one line per animal (no animal legend), the mean
    across animals in black with dots, legend 'mean', key '1 = rewarded / 0 = unrewarded'."""
    p = _p(config)
    lw = p["line_width"]
    fs_t, fs_y, fs_x = _fonts(config, "e")
    history_n = config["fig3"]["history_n"]
    sorted_seqs = overall["reward_seq"].values
    w, h = config["fig3"]["panel_axes_in"]["e"]
    fig, ax = fixed_axes(w, h)
    animals = sort_animals(per_animal["Animal_Name"].unique().tolist(), p["animal_order"])
    for animal in animals:
        d = per_animal[per_animal["Animal_Name"] == animal].set_index("reward_seq").reindex(sorted_seqs).reset_index()
        ax.plot(range(len(sorted_seqs)), d["p_switch"], "-", color=p["animal_colors"].get(animal, "#888888"),
                alpha=0.6, linewidth=1.4)
    overall_sorted = overall.set_index("reward_seq").reindex(sorted_seqs).reset_index()
    ax.plot(range(len(sorted_seqs)), overall_sorted["p_switch"], "o-", color="black", linewidth=1.2,
            markersize=2.6, markeredgewidth=0.5, zorder=10)
    ax.set_xticks(range(len(sorted_seqs)))
    ax.set_xticklabels(sorted_seqs, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_xlabel(f"reward history (last {history_n} trials)", fontsize=fs_x)
    ax.set_ylabel("p(switch)", fontsize=fs_y)
    ax.set_ylim(0, 1)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=lw, alpha=0.5)
    ax.text(0.02, 1.0, "1 = rewarded\n0 = unrewarded", transform=ax.transAxes, ha="left", va="top",
            fontsize=fs_y, linespacing=0.95)
    ax.legend(handles=[Line2D([0], [0], color="black", marker="o", linewidth=0.8, markersize=2.6,
                              markeredgewidth=0.5, label="mean")],
              fontsize=config["fig3"]["legend_font_pt"]["e"], frameon=False, loc="upper right",
              handlelength=1.8, borderaxespad=0.1)
    clean_axes(ax)
    ax.grid(axis="y", alpha=0.3, linestyle=":", linewidth=lw)
    _ticks(ax, config, fs_t)

    seq_rank = {s: i for i, s in enumerate(sorted_seqs)}
    per_animal_sorted = per_animal.assign(x_position=per_animal["reward_seq"].map(seq_rank)).sort_values(
        ["Animal_Name", "x_position"])
    record(out_path, per_animal_sorted, suffix="per_animal",
           note="one row per animal x reward history (coloured lines); p_switch = that animal's P(switch), "
                "sem = within-animal across-trial SEM, n_trials; x_position = plotted x index",
           columns=["Animal_Name", "reward_seq", "x_position", "p_switch", "sem", "n_trials"])
    record(out_path, overall_sorted.assign(x_position=range(len(sorted_seqs))), suffix="group_average",
           note="one row per reward history (black line): p_switch = mean of animal means, "
                "sem = across-animal SEM, n_animals, n_trials",
           columns=["reward_seq", "x_position", "p_switch", "sem", "n_animals", "n_trials"])
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_reversal_alignment(summary_df, config, out_path):
    """Panel b: p(high-prob choice) around an uncued reversal as the submitted panel
    (06, In[22] + Illustrator edits): one blue line with SEM shading, no markers,
    x from -fig3.reversal_window_before to +reversal_window_after, ticks every 2
    (labelled every 4)."""
    p = _p(config)
    fs_t, fs_y, fs_x = _fonts(config, "b")
    w, h = config["fig3"]["panel_axes_in"]["b"]
    fig, ax = fixed_axes(w, h)
    d = summary_df.sort_values("position")
    ax.fill_between(d["position"], d["mean"] - d["sem"], d["mean"] + d["sem"], color=LINE_BLUE, alpha=0.2,
                    linewidth=0, zorder=1)
    ax.plot(d["position"], d["mean"], color=LINE_BLUE, alpha=0.9, linewidth=2.0, zorder=3)
    ax.set_xlim(-config["fig3"]["reversal_window_before"], config["fig3"]["reversal_window_after"])
    ax.set_xticks([-4, 0, 4, 8, 12])
    ax.set_xticks(range(-4, 13, 2), minor=True)
    ax.tick_params(axis="x", which="minor", length=p["tick_length"], width=p["line_width"])
    ax.set_ylim(*config["fig3"]["reversal_ylim"])
    ax.set_yticks([0.2, 0.4, 0.6, 0.8])
    ax.set_xlabel("trial relative to reversal", fontsize=fs_x)
    ax.set_ylabel("p(high-prob choice)", fontsize=fs_y)
    clean_axes(ax)
    _ticks(ax, config, fs_t)
    record(out_path, summary_df.sort_values(["position"]),
           note="One row per trial position relative to the reversal; mean/sem/n are the mean, SEM and count "
                "of p(high-prob choice) at that position (line and shading)")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_exemplar_session(session_data, accuracy_col, config, out_path, outcome_col="Outcome"):
    """Panel a (data part) as the submitted panel (06, In[23] + Illustrator edits):
    block bar ('Bl.1' / 'Bl.2'), location chosen (filled green rewarded, open red
    unrewarded), ITI and 5-trial centred accuracy coloured by block, uncued reversals
    as orange dashed lines; the first fig3.exemplar_n_trials trials. The task schematic
    above it is drawn in Illustrator.

    Trials are in true time order (sorted by Trial, which follows
    AbsoluteTrialStartTime in this session), as in the source. Each block (BlockCount)
    is drawn as its own segment; the source joined all trials with the same block
    LABEL into one line (labels alternate 5, 6, 5, ...), so its ITI/accuracy lines also
    ran across the intervening block. Block colours: block 1 pink, block 2 purple in
    every row (the submitted bar had them the other way round from the traces).
    `accuracy_col` is the rolling-accuracy column (the notebook passes 'Outcome', as
    the source did)."""
    p = _p(config)
    lw = p["line_width"]
    tl = p["tick_length"]
    fs_t, fs_y, fs_x = _fonts(config, "a")
    cfg = config["fig3"]
    win = cfg["representative_session_rolling_window"]
    sz = cfg["panel_axes_in"]

    d = session_data.sort_values("Trial").reset_index(drop=True).copy()
    d["continuous_trial"] = range(len(d))
    if d[outcome_col].isna().any():
        d[outcome_col] = d["Reward"].map({"Rewarded": 1, "Unrewarded": 0})
    # 26 Nov 2026: the interval is scored on the choice that ends it (outcome of t-1 to outcome of t =
    # start(t+1) - start(t); iti_analysis.pause_before_choice), as in Figure 1. It was start(t) - start(t-1),
    # which drew each pause one trial late. No value on the session's first trial.
    d["ITI_calc"] = (d["AbsoluteTrialStartTime"].shift(-1) - d["AbsoluteTrialStartTime"]) / 1000
    d.loc[d.index[0], "ITI_calc"] = np.nan
    d["rolling_accuracy"] = d[accuracy_col].rolling(window=win, min_periods=1, center=True).mean()

    n_show = cfg["exemplar_n_trials"]
    v = d[d["continuous_trial"] < n_show]
    labels = sorted(d["Block"].unique())
    ident = {b: i for i, b in enumerate(labels)}           # block label -> 0 (Bl.1), 1 (Bl.2)
    segs = v.groupby("BlockCount").agg(s=("continuous_trial", "min"), e=("continuous_trial", "max"),
                                       label=("Block", "first")).reset_index()

    # Vertical layout in inches, from the submitted page.
    left, right, bottom, top = 1.0, 0.15, 0.45, 0.05
    aw = sz["a_choice"][0]
    gaps = cfg["exemplar_gaps_in"]
    heights = [sz["a_block"][1], sz["a_choice"][1], sz["a_iti"][1], sz["a_accuracy"][1]]
    W = left + aw + right
    H = bottom + sum(heights) + sum(gaps) + top
    fig = plt.figure(figsize=(W, H))
    y = H - top
    axes = []
    for i, hgt in enumerate(heights):
        y -= hgt
        axes.append(fig.add_axes([left / W, y / H, aw / W, hgt / H], sharex=axes[0] if axes else None))
        if i < len(gaps):
            y -= gaps[i]
    ax1, ax2, ax3, ax4 = axes

    bar_cols = cfg["exemplar_block_bar_colors"]
    for _, r in segs.iterrows():
        k = ident[r["label"]]
        ax1.barh(0, r["e"] - r["s"] + 1, left=r["s"], height=0.82, color=bar_cols[k % 2], edgecolor="none")
        ax1.text((r["s"] + r["e"] + 1) / 2, 0, f"Bl.{k + 1}", ha="center", va="center", fontsize=fs_y,
                 fontweight="bold")
    ax1.set_ylim(-0.5, 0.5)
    ax1.set_yticks([])
    ax1.set_ylabel("Block", fontsize=fs_y, rotation=0, ha="right", va="center")
    for s_ in ["top", "right", "left", "bottom"]:
        ax1.spines[s_].set_visible(False)

    def _reversals(ax):
        for x0 in segs["s"].iloc[1:]:
            ax.axvline(x0 - 0.5, color=REVERSAL_ORANGE, linestyle=(0, (4, 2.2)), linewidth=2.2, alpha=0.95,
                       zorder=10)

    locs = sorted(d["PhysicalChoice"].dropna().unique())
    loc_y = {l: i for i, l in enumerate(locs)}
    ms = cfg["dot_size"]["a"]
    for _, r in v[v["PhysicalChoice"].notna()].iterrows():     # time order, as in the source
        yy = loc_y[r["PhysicalChoice"]]
        if r[outcome_col] == 1:
            ax2.scatter(r["continuous_trial"], yy, s=ms, color=REWARDED_FILL, alpha=0.7, edgecolor="black",
                        linewidth=0.4, zorder=5)
        else:
            ax2.scatter(r["continuous_trial"], yy, s=ms, facecolor=(1, 1, 1, 0.7),
                        edgecolor=to_rgba(UNREWARDED_EDGE, 0.7), linewidth=0.6, zorder=5)
    _reversals(ax2)
    ax2.set_yticks(range(len(locs)))
    ax2.set_yticklabels([l.replace("Bottom", "").replace("Top", "") for l in locs])
    ax2.set_ylim(-0.5, len(locs) - 0.5)
    ax2.set_ylabel("choice", fontsize=fs_y)
    msz = np.sqrt(ms)
    key = [Line2D([0], [0], marker="o", ls="none", markerfacecolor=to_rgba(REWARDED_FILL, 0.7),
                  markeredgecolor="black", markeredgewidth=0.4, markersize=msz, label="Rewarded"),
           Line2D([0], [0], marker="o", ls="none", markerfacecolor="none",
                  markeredgecolor=to_rgba(UNREWARDED_EDGE, 0.7), markeredgewidth=0.8, markersize=msz,
                  label="Unrewarded")]
    ax2.legend(handles=key, fontsize=fs_y, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=2,
               handletextpad=0.15, columnspacing=0.8, borderaxespad=0.0, borderpad=0.0)

    _reversals(ax3)
    for _, r in segs.iterrows():
        bt = v[v["BlockCount"] == r["BlockCount"]]
        ax3.plot(bt["continuous_trial"], bt["ITI_calc"], "o-", color=TRACE_COLORS[ident[r["label"]] % 2],
                 linewidth=1.5, markersize=3.8, alpha=0.7)
    ax3.set_ylim(*cfg["exemplar_iti_ylim"])
    ax3.set_yticks([0, 20, 40])
    ax3.set_ylabel("ITI (secs)", fontsize=fs_y)
    ax3.grid(axis="y", alpha=0.3, linestyle=":", linewidth=lw)

    _reversals(ax4)
    for _, r in segs.iterrows():
        bt = v[v["BlockCount"] == r["BlockCount"]]
        ax4.plot(bt["continuous_trial"], bt["rolling_accuracy"], "o-", color=TRACE_COLORS[ident[r["label"]] % 2],
                 linewidth=1.8, markersize=3.8, alpha=0.8, zorder=5)
    ax4.axhline(0.5, color="gray", linestyle="--", linewidth=lw, alpha=0.5)
    ax4.axhline(0.8, color="gray", linestyle=":", linewidth=lw, alpha=0.5)
    ax4.set_ylim(0, 1.05)
    ax4.set_yticks([0, 1])
    ax4.set_ylabel(f"accuracy\n({win}-trial avg)", fontsize=fs_y)
    ax4.set_xlabel("trial number", fontsize=fs_x)
    ax4.grid(axis="y", alpha=0.3, linestyle=":", linewidth=lw)
    ax4.set_xlim(-1, n_show)
    ax4.set_xticks(range(0, n_show + 1, 20))
    ax1.tick_params(axis="x", labelbottom=False, length=tl, width=lw)
    for ax in (ax2, ax3):
        ax.tick_params(axis="x", labelbottom=False)
    for ax in (ax2, ax3, ax4):
        clean_axes(ax)
        _ticks(ax, config, fs_t)

    trial_cols = [c for c in ("Session_ID", "Animal_Name", "Trial", "continuous_trial", "Block", "PhysicalChoice",
                              outcome_col, accuracy_col, "ITI_calc", "rolling_accuracy") if c in d.columns]
    trial_cols = list(dict.fromkeys(trial_cols))
    record(out_path, d[trial_cols],
           note=f"One row per trial of the exemplar session in time order (first {n_show} shown); PhysicalChoice "
                f"is the chosen location, {outcome_col} the reward outcome (marker fill), ITI_calc the interval from "
                f"the previous outcome to this choice's outcome (s; axis clipped at {cfg['exemplar_iti_ylim'][1]} s), rolling_accuracy the centred "
                f"{win}-trial mean of {accuracy_col}")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
