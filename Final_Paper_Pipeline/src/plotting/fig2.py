"""Panel rendering for Figure 2 (reversal learning: cued vs. uncued).

Restyled 2026-11-20 to reproduce the SUBMITTED Figure 2 exactly (v11 forSUB page 2,
ForBernardo/After_Lab_review/Figures_For_Submit_BioRXiv): the source notebook's
drawing code (05_Fig2_Reversal_v2.ipynb) plus the edits made afterwards in Illustrator
(lower-case labels, two-letter animal names, grey second bars, legend wording).
Every axes is drawn at the size measured from the submitted page
(config fig2.panel_axes_in, inches, 8 pt type), so the panels drop into the
submitted layout unchanged.

Only the drawing changed. Every computed value, test and Source Data table is the
same as in the previous version of this module (kept at
outputs/figures/Fig2/_previous_2026-11-20_pipeline_style/ for the SVGs).

Content changes kept from the revision (reviewer-driven, not style):
* c: dots are sessions and bars are the mean +/- SEM across an animal's sessions
  (the animal is the unit of analysis; R1-e); the significance bracket is gone.
* every bar has its individual points overlaid (editorial checklist).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats as scipy_stats
from scipy.stats import mannwhitneyu

from .style import clean_axes, fixed_axes, abbrev
from ..io.source_data import record
from ..features.history_encoding import sort_animals
from ..behavior_metrics.wsls import summarize_by_animal
from ..behavior_metrics.criterion import paired_by_animal

CUED_COLOR = "#3498db"
UNCUED_COLOR = "#f39c12"
UNCUED_MARKER = "#e74c3c"
REWARDED = "#2ecc71"
UNREWARDED = "#e74c3c"
BLOCK_COLORS = ["#e91e63", "#c2185b", "#8e24aa", "#6a1b9a"]   # 05, In[25]


def _p(config):
    return config["plotting"]


def _ticks(ax, config, size=None):
    ax.tick_params(axis="both", labelsize=size or _p(config)["fontsize"], length=_p(config)["tick_length"])


def _paired_bars(ax, animals, first, second, config, grey, rng, width=0.35):
    """Side-by-side bars per animal as in the submitted panels (05, In[23], In[24],
    In[127]): first bar in the animal colour (alpha 0.7, black edge), second bar
    grey with a light animal-colour edge; black SEM bars; individual points
    jittered over each bar. `first`/`second`: dicts animal -> (mean, sem, points)."""
    lw = _p(config)["line_width"]
    colors = [_p(config)["animal_colors"][a] for a in animals]
    x = np.arange(len(animals))
    for side, data, kw in [(-1, first, dict(color=colors, alpha=0.7, edgecolor="black")),
                           (+1, second, dict(color=grey, edgecolor=[to_rgba(c, 0.5) for c in colors]))]:
        xs = x + side * width / 2
        m = [data[a][0] for a in animals]
        e = [data[a][1] for a in animals]
        ax.bar(xs, m, width, linewidth=lw * (1 if side < 0 else 1.2), zorder=2, **kw)
        ax.errorbar(xs, m, yerr=e, fmt="none", color="black", linewidth=lw, capsize=3, capthick=lw, zorder=10)
        for i, a in enumerate(animals):
            pts = np.asarray(data[a][2], dtype=float)
            if len(pts):
                ax.scatter(xs[i] + rng.uniform(-0.1, 0.1, size=len(pts)), pts, s=15, color=colors[i],
                           alpha=0.6 if side < 0 else 0.45, edgecolor="black", linewidth=0.3, zorder=5)
    return x, colors


def _pair_legend(ax, labels, first_color, grey, config, loc, ncol=1, anchor=None):
    lw = _p(config)["line_width"]
    h = [Patch(facecolor=to_rgba(first_color, 0.7), edgecolor="black", linewidth=lw, label=labels[0]),
         Patch(facecolor=grey, edgecolor=to_rgba(first_color, 0.5), linewidth=lw * 1.2, label=labels[1])]
    kw = dict(bbox_to_anchor=anchor) if anchor else {}
    ax.legend(handles=h, fontsize=_p(config)["fontsize"] - 3, frameon=False, loc=loc, ncol=ncol,
              handlelength=1.2, handleheight=1.2, handletextpad=0.4, columnspacing=1.2, borderaxespad=0.15, **kw)


def plot_trials_to_criterion(ttc_clean, config, out_path):
    """Panel c (top): trials to criterion per animal, cued vs uncued, as the
    submitted panel: paired bars (mean +/- SEM across the animal's sessions) with
    the session values as dots; no x labels (the late-accuracy panel below carries
    them). Returned statistics unchanged: session-level means for the text, the
    animal-paired Wilcoxon as the test."""
    p = _p(config)
    fs = p["fontsize"]
    cued = ttc_clean[ttc_clean["transition_type"] == "CUED"]["trials_to_criterion"]
    uncued = ttc_clean[ttc_clean["transition_type"] == "UNCUED"]["trials_to_criterion"]
    animal_test = paired_by_animal(ttc_clean, "trials_to_criterion")
    u_stat_session, p_session_one_sided = mannwhitneyu(cued, uncued, alternative="less")

    animals = sort_animals(ttc_clean["animal"].unique().tolist(), p["animal_order"])
    rows, first, second = [], {}, {}
    for animal in animals:
        d = ttc_clean[ttc_clean["animal"] == animal]
        c = d[d["transition_type"] == "CUED"]["trials_to_criterion"]
        u = d[d["transition_type"] == "UNCUED"]["trials_to_criterion"]
        rows.append({"animal": animal,
                     "cued_mean": c.mean() if len(c) > 0 else np.nan, "cued_sem": scipy_stats.sem(c) if len(c) > 1 else 0,
                     "cued_n_sessions": len(c),
                     "uncued_mean": u.mean() if len(u) > 0 else np.nan, "uncued_sem": scipy_stats.sem(u) if len(u) > 1 else 0,
                     "uncued_n_sessions": len(u)})
        first[animal] = (rows[-1]["cued_mean"], rows[-1]["cued_sem"], c.to_numpy())
        second[animal] = (rows[-1]["uncued_mean"], rows[-1]["uncued_sem"], u.to_numpy())

    rng = np.random.default_rng(config["random_seed"])
    w, h = config["fig2"]["panel_axes_in"]["c"]
    fig, ax = fixed_axes(w, h, bottom=0.15, top=0.1)
    grey = config["fig2"]["second_bar_grey_c"]
    x, colors = _paired_bars(ax, animals, first, second, config, grey, rng)
    ax.set_xticks(x)
    ax.set_xticklabels([])
    ax.set_ylabel("trials to criterion", fontsize=fs)
    ax.set_ylim(0, max(24, float(ttc_clean["trials_to_criterion"].max()) * 1.05))
    ax.set_yticks([0, 10, 20])
    _pair_legend(ax, ["cued transition", "uncued reversal"], colors[0], grey, config, loc="upper left")
    clean_axes(ax)
    ax.grid(axis="y", alpha=0.3, linestyle=":", linewidth=p["line_width"])
    _ticks(ax, config)

    record(out_path, pd.DataFrame(rows), suffix="animal_means",
           note="one row per animal: cued/uncued mean trials to criterion (bar) and SEM (error bar) "
                "across that animal's sessions, n sessions")
    record(out_path, ttc_clean, suffix="sessions",
           note="one row per session x transition type (jittered dots); "
                "columns: session_id, animal, transition_type, trials_to_criterion",
           columns=["session_id", "animal", "transition_type", "trials_to_criterion"])
    record(out_path, pd.DataFrame({"transition_type": ["CUED", "UNCUED"], "mean": [cued.mean(), uncued.mean()],
                                   "median": [cued.median(), uncued.median()],
                                   "n_sessions": [len(cued), len(uncued)]}),
           suffix="group_means",
           note="one row per transition type: mean and median over sessions and n sessions "
                "(values quoted in the text; not drawn -- the panel shows per-animal means)")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {"per_animal_test": animal_test,
            "session_level_mannwhitney_one_sided_for_comparison_only": {"U": float(u_stat_session), "p": float(p_session_one_sided)},
            "cued_mean": cued.mean(), "cued_median": cued.median(), "cued_n": len(cued),
            "uncued_mean": uncued.mean(), "uncued_median": uncued.median(), "uncued_n": len(uncued)}


def plot_late_accuracy(late_acc_df, config, out_path):
    """Panel c (bottom): late accuracy per animal, cued vs uncued, as the submitted
    panel (05, In[24]): paired bars with dots, two-letter animal labels. Returned
    statistics unchanged (pooled means; animal-paired Wilcoxon)."""
    p = _p(config)
    fs = p["fontsize"]
    cued = late_acc_df[late_acc_df["transition_type"] == "CUED"]["late_accuracy"].dropna()
    uncued = late_acc_df[late_acc_df["transition_type"] == "UNCUED"]["late_accuracy"].dropna()
    per_animal_paired = late_acc_df.groupby(["animal", "transition_type"])["late_accuracy"].mean().unstack()
    paired = (per_animal_paired.dropna(subset=["CUED", "UNCUED"])
              if {"CUED", "UNCUED"}.issubset(per_animal_paired.columns) else per_animal_paired.iloc[0:0])
    if len(paired) > 0:
        w_stat, p_val = scipy_stats.wilcoxon(paired["CUED"], paired["UNCUED"])
    else:
        w_stat, p_val = np.nan, np.nan

    animals = sort_animals(late_acc_df["animal"].unique().tolist(), p["animal_order"])
    rows, first, second = [], {}, {}
    for animal in animals:
        d = late_acc_df[late_acc_df["animal"] == animal]
        c = d[d["transition_type"] == "CUED"]["late_accuracy"]
        u = d[d["transition_type"] == "UNCUED"]["late_accuracy"]
        rows.append({"animal": animal,
                     "cued_mean": c.mean() if len(c) > 0 else np.nan, "cued_sem": scipy_stats.sem(c) if len(c) > 1 else 0,
                     "uncued_mean": u.mean() if len(u) > 0 else np.nan, "uncued_sem": scipy_stats.sem(u) if len(u) > 1 else 0})
        first[animal] = (rows[-1]["cued_mean"], rows[-1]["cued_sem"], c.dropna().to_numpy())
        second[animal] = (rows[-1]["uncued_mean"], rows[-1]["uncued_sem"], u.dropna().to_numpy())

    rng = np.random.default_rng(config["random_seed"])
    w, h = config["fig2"]["panel_axes_in"]["c"]
    fig, ax = fixed_axes(w, h, top=0.1)
    x, _ = _paired_bars(ax, animals, first, second, config, config["fig2"]["second_bar_grey_c"], rng)
    ax.set_xticks(x)
    ax.set_xticklabels(abbrev(animals, config), rotation=45, ha="right", rotation_mode="anchor")
    ax.set_ylabel("late accuracy", fontsize=fs)
    ax.set_xlabel("animal", fontsize=fs)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.5, 1.0])
    clean_axes(ax)
    ax.grid(axis="y", alpha=0.3, linestyle=":", linewidth=p["line_width"])
    _ticks(ax, config)

    record(out_path, pd.DataFrame(rows), suffix="animal_means",
           note="one row per animal: cued/uncued mean late accuracy (bar) and SEM (error bar) "
                "across that animal's sessions")
    record(out_path, late_acc_df, suffix="sessions",
           note="one row per session x transition type (jittered dots); "
                "columns: session_id, animal, transition_type, late_accuracy",
           columns=["session_id", "animal", "transition_type", "late_accuracy"])
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {"cued_mean": cued.mean(), "cued_sem": scipy_stats.sem(cued), "cued_n": len(cued),
            "uncued_mean": uncued.mean(), "uncued_sem": scipy_stats.sem(uncued), "uncued_n": len(uncued),
            "wilcoxon_stat": w_stat, "p_value": p_val}


def plot_wsls(wsls_sessions, pooled_wsls, config, out_path):
    """Panel d: win-stay / lose-switch per animal as the submitted panel (05,
    In[127]): paired bars (mean +/- SEM across sessions) with the session values
    as dots, red dashed line at 1, legend 'win-stay' / 'lose-switch'. The dots
    exclude sessions with fewer than fig2.wsls_scatter_min_trials win or lose
    trials (display only, as in the source); bars and the manifest use all."""
    p = _p(config)
    fs = p["fontsize"]
    lw = p["line_width"]
    min_trials = config["fig2"]["wsls_scatter_min_trials"]
    per_animal = summarize_by_animal(wsls_sessions).set_index("animal")
    animals = sort_animals(per_animal.index.tolist(), p["animal_order"])
    sessions_filtered = wsls_sessions[(wsls_sessions["n_win"] >= min_trials) & (wsls_sessions["n_lose"] >= min_trials)]
    first = {a: (per_animal.loc[a, "win_stay_mean"], per_animal.loc[a, "win_stay_sem"],
                 sessions_filtered.loc[sessions_filtered["animal"] == a, "win_stay"].to_numpy()) for a in animals}
    second = {a: (per_animal.loc[a, "lose_shift_mean"], per_animal.loc[a, "lose_shift_sem"],
                  sessions_filtered.loc[sessions_filtered["animal"] == a, "lose_shift"].to_numpy()) for a in animals}

    rng = np.random.default_rng(config["random_seed"])
    w, h = config["fig2"]["panel_axes_in"]["d"]
    fig, ax = fixed_axes(w, h)
    grey = config["fig2"]["second_bar_grey_d"]
    x, colors = _paired_bars(ax, animals, first, second, config, grey, rng)
    ax.axhline(1.0, color="red", linestyle="--", linewidth=lw, alpha=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(abbrev(animals, config), rotation=45, ha="right", rotation_mode="anchor")
    ax.set_ylabel("probability", fontsize=fs)
    ax.set_xlabel("animal", fontsize=fs)
    ax.set_ylim(0, 1.1)
    ax.set_yticks([0, 0.5, 1.0])
    _pair_legend(ax, ["win-stay", "lose-switch"], colors[0], grey, config, loc="upper right", ncol=2)
    clean_axes(ax)
    ax.grid(axis="y", alpha=0.3, linestyle=":", linewidth=lw)
    _ticks(ax, config)

    record(out_path, per_animal.loc[animals].reset_index(), suffix="animal_means",
           note="one row per animal: win-stay / lose-shift mean (bar) and SEM (error bar) "
                "across all of that animal's sessions, n_sessions")
    record(out_path, sessions_filtered, suffix="sessions",
           note=f"one row per session (jittered dots; sessions with >= {min_trials} win and lose trials); "
                "columns: session_id, animal, win_stay, lose_shift, n_win, n_lose",
           columns=["session_id", "animal", "win_stay", "lose_shift", "n_win", "n_lose"])
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_switch_by_history(per_animal, overall, config, out_path):
    """Panel e: p(switch) by the last three outcomes as the submitted panel (05,
    In[103] + Illustrator edits): one line per animal (no animal legend), the mean
    across animals in black with dots, legend 'mean', key '1 = rewarded /
    0 = unrewarded'."""
    p = _p(config)
    fs = p["fontsize"]
    lw = p["line_width"]
    history_n = config["fig2"]["history_n"]
    sorted_seqs = overall["reward_seq"].values
    w, h = config["fig2"]["panel_axes_in"]["e"]
    fig, ax = fixed_axes(w, h)
    animals = sort_animals(per_animal["Animal_Name"].unique().tolist(), p["animal_order"])
    for animal in animals:
        d = per_animal[per_animal["Animal_Name"] == animal].set_index("reward_seq").reindex(sorted_seqs).reset_index()
        ax.plot(range(len(sorted_seqs)), d["p_switch"], "-", color=p["animal_colors"].get(animal, "#888888"),
                alpha=0.6, linewidth=1.5)
    overall_sorted = overall.set_index("reward_seq").reindex(sorted_seqs).reset_index()
    ax.plot(range(len(sorted_seqs)), overall_sorted["p_switch"], "o-", color="black", linewidth=1.2,
            markersize=2.5, label="mean", zorder=10)
    ax.set_xticks(range(len(sorted_seqs)))
    ax.set_xticklabels(sorted_seqs, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_xlabel(f"reward history (last {history_n} trials)", fontsize=fs)
    ax.set_ylabel("p(switch)", fontsize=fs)
    ax.set_ylim(0, 1)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=lw, alpha=0.5)
    ax.text(0.03, 0.98, "1 = rewarded\n0 = unrewarded", transform=ax.transAxes, ha="left", va="top",
            fontsize=fs - 1, linespacing=0.95)
    ax.legend(fontsize=fs - 2, frameon=False, loc="upper right", handlelength=1.8, borderaxespad=0.1)
    clean_axes(ax)
    ax.grid(axis="y", alpha=0.3, linestyle=":", linewidth=lw)
    _ticks(ax, config)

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
    """Panel b: p(high-prob choice) around cued transitions and uncued reversals
    as the submitted panel: cued solid blue with blue dots, uncued dashed orange
    with red dots, SEM shading, legend 'cued transition' / 'uncued reversal'
    lower right, x from -5 to 12."""
    p = _p(config)
    fs = p["fontsize"]
    w, h = config["fig2"]["panel_axes_in"]["b"]
    fig, ax = fixed_axes(w, h)
    styles = {"CUED": (CUED_COLOR, "-", CUED_COLOR, "cued transition"),
              "UNCUED": (UNCUED_COLOR, "--", UNCUED_MARKER, "uncued reversal")}
    handles = []
    for ttype, (color, ls, mcolor, label) in styles.items():
        d = summary_df[summary_df["transition_type"] == ttype].sort_values("position")
        if len(d) == 0:
            continue
        ax.fill_between(d["position"], d["mean"] - d["sem"], d["mean"] + d["sem"], color=color, alpha=0.35,
                        linewidth=0, zorder=1)
        ax.plot(d["position"], d["mean"], color=color, linestyle=ls, linewidth=1.5, zorder=3)
        ax.plot(d["position"], d["mean"], "o", color=mcolor, markersize=2.2, markeredgewidth=0, zorder=4)
        handles.append(Line2D([0], [0], color=color, linestyle=ls, linewidth=2, dashes=(3, 1.5) if ls == "--" else (None, None),
                              label=label))
    ax.legend(handles=handles, fontsize=fs - 3, frameon=False, loc="lower right", handlelength=3.2,
              borderaxespad=0.1)
    ax.set_xlim(-config["fig2"]["reversal_window_before"], config["fig2"]["reversal_window_after"])
    ax.set_xticks([-4, 0, 4, 8, 12])
    ax.set_xticks(range(-4, 13, 2), minor=True)
    ax.tick_params(axis="x", which="minor", length=p["tick_length"], width=p["line_width"])
    ax.set_ylim(0, 1.0)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_xlabel("trial relative to reversal", fontsize=fs)
    ax.set_ylabel("p(high-prob choice)", fontsize=fs)
    clean_axes(ax)
    _ticks(ax, config)
    record(out_path, summary_df.sort_values(["transition_type", "position"]),
           note="One row per trial position relative to the reversal x transition type (cued/uncued); "
                "mean/sem/n are the mean, SEM and count of p(high-prob choice) at that position (line and shading)")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _transition_lines(ax, session, trans, alpha, zorder):
    """A line at the first trial of each block after the first (in time order),
    styled by that transition's type (classify_transitions: to_block = BlockCount)."""
    kind = dict(zip(trans["to_block"], trans["transition_type"]))
    starts = session.groupby("BlockCount").agg(x=("continuous_trial", "min")).iloc[1:]
    for bc, r in starts.iterrows():
        if bc not in kind:  # e.g. a shaping block: no task transition
            continue
        cued = kind[bc] == "CUED"
        ax.axvline(r["x"] - 0.5, color=CUED_COLOR if cued else UNCUED_COLOR,
                   linestyle="-" if cued else "--", linewidth=2, alpha=alpha, zorder=zorder)


def plot_exemplar_session(session_data, session_trans, config, out_path):
    """Panel a (data part) as the submitted panel (05, In[25] + Illustrator edits):
    block bar ('Bl.1' ...), location chosen (filled green rewarded, open red
    unrewarded), ITI and 5-trial centred accuracy coloured by block, cued (solid
    blue) and uncued (dashed orange) transitions. The task schematic above it is
    drawn in Illustrator. Rows are drawn at the submitted sizes (fig2.panel_axes_in)."""
    p = _p(config)
    fs = p["fontsize"]
    lw = p["line_width"]
    tl = p["tick_length"]
    win = config["fig2"]["representative_session_rolling_window"]
    sz = config["fig2"]["panel_axes_in"]
    # Trials in time order (Trial), blocks as they occurred (BlockCount). The submitted panel
    # sorted by Abs_Trial_Pos, which grouped trials by block LABEL (labels repeat within this
    # session: 1,2,3,4,1,2,3), so its x axis spliced trials 202-283 into blocks 1-3. Here the
    # first fig2.exemplar_n_blocks blocks are shown in their real order.
    d = session_data.sort_values("Trial").reset_index(drop=True).copy()
    # 26 Nov 2026: the interval is scored on the choice that ends it (outcome of t-1 to outcome of t =
    # start(t+1) - start(t); iti_analysis.pause_before_choice), as in Figure 1. It was start(t) - start(t-1),
    # which drew each pause one trial late. No value on the session's first trial.
    d["ITI_calc"] = (d["AbsoluteTrialStartTime"].shift(-1) - d["AbsoluteTrialStartTime"]) / 1000
    d.loc[d.index[0], "ITI_calc"] = np.nan
    d["rolling_accuracy"] = d["Outcome"].rolling(window=win, min_periods=1, center=True).mean()
    keep = sorted(d["BlockCount"].unique())[: config["fig2"].get("exemplar_n_blocks", len(d))]
    d = d[d["BlockCount"].isin(keep)].reset_index(drop=True)
    d["continuous_trial"] = range(len(d))
    first_trial = d.groupby("BlockCount")["continuous_trial"].min()
    session_trans = session_trans[session_trans["to_block"].isin(d["BlockCount"].unique())]
    blocks = keep
    n = len(d)

    # Vertical layout in inches, from the submitted page (block bar, gap with the
    # outcome key, choice, ITI, accuracy).
    left, right, bottom = 1.05, 0.15, 0.45
    W = left + sz["a_choice"][0] + right
    gaps = [0.24, 0.107, 0.157]
    heights = [sz["a_block"][1], sz["a_choice"][1], sz["a_iti"][1], sz["a_accuracy"][1]]
    H = bottom + sum(heights) + sum(gaps) + 0.1
    fig = plt.figure(figsize=(W, H))
    y = H - 0.1
    axes = []
    for i, hgt in enumerate(heights):
        y -= hgt
        axes.append(fig.add_axes([left / W, y / H, sz["a_choice"][0] / W, hgt / H],
                                 sharex=axes[0] if axes else None))
        if i < len(gaps):
            y -= gaps[i]
    ax1, ax2, ax3, ax4 = axes

    for idx, b in enumerate(blocks):
        bt = d[d["BlockCount"] == b]
        s, e = bt["continuous_trial"].min(), bt["continuous_trial"].max()
        ax1.barh(0, e - s + 1, left=s, height=1.0, color=BLOCK_COLORS[idx % 4], edgecolor="black",
                 linewidth=lw, alpha=0.7)
        ax1.text((s + e) / 2, 0, f"Bl.{idx + 1}", ha="center", va="center", fontsize=fs, fontweight="bold")
    ax1.set_ylim(-0.5, 0.5)
    ax1.set_yticks([])
    ax1.set_ylabel("Block", fontsize=fs, rotation=0, ha="right", va="center")
    for s_ in ["top", "right", "left"]:
        ax1.spines[s_].set_visible(False)
    ax1.spines["bottom"].set_visible(False)
    ax1.tick_params(axis="x", labelbottom=False, length=tl)

    locs = sorted(d["PhysicalChoice"].dropna().unique())
    loc_y = {l: i for i, l in enumerate(locs)}
    ch = d[d["PhysicalChoice"].notna()]
    rew = ch[ch["Outcome"] == 1]
    unr = ch[ch["Outcome"] != 1]
    ax2.scatter(rew["continuous_trial"], rew["PhysicalChoice"].map(loc_y), s=14, marker="o", facecolors=REWARDED,
                edgecolors="#1e3a28", linewidth=0.4, alpha=0.75, zorder=5)
    ax2.scatter(unr["continuous_trial"], unr["PhysicalChoice"].map(loc_y), s=14, marker="o", facecolors="none",
                edgecolors=UNREWARDED, linewidth=0.5, alpha=0.8, zorder=5)
    _transition_lines(ax2, d, session_trans, 0.8, 10)
    ax2.set_yticks(range(len(locs)))
    def _loc(l):
        w = pd.Series([l]).str.replace(r"(?<=[a-z])(?=[A-Z])", " ", regex=True).iloc[0].split()
        return " ".join(reversed(w)) if len(w) == 2 and w[1] == "Center" else " ".join(w)
    ax2.set_yticklabels([_loc(l) for l in locs])
    ax2.set_ylim(-0.5, len(locs) - 0.5)
    key = [Line2D([0], [0], marker="o", ls="none", markerfacecolor=REWARDED, markeredgecolor="#1e3a28",
                  markersize=4.5, alpha=0.75, label="Rewarded"),
           Line2D([0], [0], marker="o", ls="none", markerfacecolor="none", markeredgecolor=UNREWARDED,
                  markersize=4.5, label="Unrewarded")]
    ax2.legend(handles=key, fontsize=fs, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2,
               handletextpad=0.1, columnspacing=1.0, borderaxespad=0.0)

    _transition_lines(ax3, d, session_trans, 0.8, 10)
    for idx, b in enumerate(blocks):
        bt = d[d["BlockCount"] == b]
        ax3.plot(bt["continuous_trial"], bt["ITI_calc"], "o-", color=BLOCK_COLORS[idx % 4], linewidth=1,
                 markersize=2.5, alpha=0.7)
    ax3.set_ylim(0, 60)
    ax3.set_yticks([0, 20, 40, 60])
    ax3.set_ylabel("ITI (secs)", fontsize=fs)
    ax3.grid(axis="y", alpha=0.3, linestyle=":", linewidth=lw)

    _transition_lines(ax4, d, session_trans, 0.5, 1)
    for idx, b in enumerate(blocks):
        bt = d[d["BlockCount"] == b]
        ax4.plot(bt["continuous_trial"], bt["rolling_accuracy"], "o-", color=BLOCK_COLORS[idx % 4], linewidth=1,
                 markersize=2.5, alpha=0.8, zorder=5)
    ax4.axhline(0.5, color="gray", linestyle="--", linewidth=lw, alpha=0.5)
    ax4.set_ylim(0, 1.05)
    ax4.set_yticks([0, 1])
    ax4.set_ylabel(f"accuracy\n({win}-trial avg)", fontsize=fs)
    ax4.set_xlabel("trial number", fontsize=fs)
    ax4.grid(axis="y", alpha=0.3, linestyle=":", linewidth=lw)
    ax4.set_xlim(-1, n)
    for ax in (ax2, ax3):
        ax.tick_params(axis="x", labelbottom=False)
    for ax in (ax2, ax3, ax4):
        clean_axes(ax)
        ax.tick_params(axis="both", labelsize=fs, length=tl)

    record(out_path, d[["continuous_trial", "BlockCount", "Block", "PhysicalChoice", "Outcome", "ITI_calc", "rolling_accuracy"]],
           note=f"Exemplar session {d['Session_ID'].iloc[0]}: one row per trial (choice location, outcome, ITI_calc = interval from the previous outcome to this choice's outcome in s, "
                f"{win}-trial centred rolling accuracy); transitions in the transitions sheet")
    record(out_path, session_trans, suffix="transitions",
           note="one row per block transition in the exemplar session (cued = solid blue, uncued = dashed orange)")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
