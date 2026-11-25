"""Panel rendering for Figure 1, stage 1 (panels b-d: within-block learning,
trials to criterion / late accuracy, accuracy across sessions).

Restyled 2026-11-20 to reproduce the SUBMITTED Figure 1 exactly (v11 forSUB page 1,
ForBernardo/After_Lab_review/Figures_For_Submit_BioRXiv): the source notebook's
drawing code (_source_archive/by_figure/Fig1/04_LocationBasedShifting.ipynb) plus
the edits made afterwards in Illustrator (lower-case labels, titles and legends
removed, 'n=10 animals'). Every axes is drawn at the size measured from the
submitted page (config fig1.panel_axes_in, inches, 8 pt type), so the panels drop
into the submitted layout unchanged.

- plot_within_block_learning <- CELL 4 'Learning_Within_Blocks.svg' (In[6]).
- plot_trials_to_criterion_and_late_accuracy <- CELL 7 'Trials_to_Criterion_Summary.svg'
  bar style (bars in the animal colour, alpha 0.7, black edge, SEM, session dots);
  the statistics are the legend-matched ones (rolling accuracy >= 0.8 over 5
  trials; final 10 trials), unchanged from the previous version of this module.
- plot_session_bins <- CELL 10 'Performance_Over_Sessions_All_Animals.svg' (In[12]):
  faint session dots and a centred 5-session rolling mean per animal, x 0-10.

Only the drawing changed. Every computed value, returned dict and Source Data
table is the same as in the previous version (SVGs kept in
outputs/figures/Fig1/_previous_2026-11-20_pipeline_style/).

Content kept from the revision (reviewer/editor-driven, not style):
* c: every bar has its session points overlaid (editorial checklist; the
  submitted panel already had them).
* animal colours from config plotting.animal_colors (Raven recoloured, ED-4).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats as scipy_stats

from .style import clean_axes, fixed_axes
from ..io.source_data import record
from ..features.history_encoding import sort_animals


# Chance line of the submitted panels d and f: mid grey, 1.2 pt, short dashes
# (measured on the page: 8 px dash, 3 px gap at 300 dpi).
CHANCE_GREY = "#8a8a8a"
CHANCE_DASHES = (1.6, 0.6)


def _p(config):
    return config["plotting"]


def _ticks(ax, config, size=None):
    ax.tick_params(axis="both", labelsize=size or _p(config)["fontsize"], length=_p(config)["tick_length"])


def plot_within_block_learning(binned_learning, overall_learning, config, out_path):
    """Panel b as submitted (CELL 4 + Illustrator): faint animal lines (alpha 0.3,
    2 pt), black across-animal mean with grey SEM shading, grey dashed chance line,
    'accuracy' / 'trial #', 'n=N animals' bottom left; no title or legend."""
    p = _p(config)
    fs = p["fontsize"]
    animals = sort_animals(binned_learning["animal"].unique(), p["animal_order"])
    w, h = config["fig1"]["panel_axes_in"]["b"]
    fig, ax = fixed_axes(w, h)

    for animal in animals:
        d = binned_learning[binned_learning["animal"] == animal]
        ax.plot(d["trial_bin"], d["accuracy"], color=p["animal_colors"].get(animal, "#888"),
                alpha=0.3, linewidth=2)
    ax.plot(overall_learning["trial_bin"], overall_learning["accuracy"], color="black", linewidth=1, zorder=10)
    ax.fill_between(overall_learning["trial_bin"],
                    overall_learning["accuracy"] - overall_learning["sem"],
                    overall_learning["accuracy"] + overall_learning["sem"],
                    color="black", alpha=0.2, zorder=9)
    ax.axhline(0.5, color="gray", linestyle=(0, (2.5, 1.5)), linewidth=1, alpha=0.5)
    ax.text(0.06, 0.015, f"n={len(animals)} animals", transform=ax.transAxes, ha="left", va="bottom", fontsize=fs)
    ax.set_xlabel("trial #", fontsize=fs, labelpad=1)
    ax.set_ylabel("accuracy", fontsize=fs)
    ax.set_ylim(0, 1.05)
    ax.set_xlim(0, 100)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    clean_axes(ax)
    _ticks(ax, config)

    record(out_path, binned_learning[binned_learning["animal"].isin(animals)], suffix="animals",
           note="One row per animal x trial bin; accuracy is that animal's mean p(high-prob choice) in the bin (faint lines)")
    record(out_path, overall_learning, suffix="group_mean",
           note="One row per trial bin; accuracy/sem are the across-animal mean and SEM (black line and shading)")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _bars_with_session_dots(ax, summary, per_session, value_col, config, rng):
    """CELL 7 style: one bar per animal in its colour (alpha 0.7, black edge),
    black SEM bar, the animal's session values jittered over it."""
    p = _p(config)
    lw = p["line_width"]
    colors = [p["animal_colors"].get(a, "#888") for a in summary["animal"]]
    x_pos = np.arange(len(summary))
    ax.bar(x_pos, summary[f"mean_{value_col}"], 0.6, color=colors, alpha=0.7, edgecolor="black",
           linewidth=lw, zorder=2)
    ax.errorbar(x_pos, summary[f"mean_{value_col}"], yerr=summary[f"sem_{value_col}"], fmt="none",
                color="black", linewidth=lw, capsize=3, capthick=lw, zorder=10)
    for idx, animal in enumerate(summary["animal"]):
        vals = per_session[per_session["animal"] == animal][value_col]
        ax.scatter(idx + rng.uniform(-0.15, 0.15, size=len(vals)), vals, s=15, color=colors[idx],
                   alpha=0.6, edgecolor="black", linewidth=0.3, zorder=5)
    ax.set_xlim(-0.5, len(summary) - 0.5)
    return x_pos


def plot_trials_to_criterion_and_late_accuracy(ttc_df, late_acc_df, config, out_path):
    """Panel c as submitted: top = trials to criterion, bottom = late accuracy;
    bars = animal means +/- SEM across sessions, dots = sessions; full animal
    names under the bottom axes, rotated 45 degrees, 'animal'."""
    p = _p(config)
    fs = p["fontsize"]
    lw = p["line_width"]
    rng = np.random.default_rng(config["random_seed"])
    sz = config["fig1"]["panel_axes_in"]

    ttc_df = ttc_df.rename(columns={"trials_to_criterion": "ttc"})
    late_acc_df = late_acc_df.rename(columns={"asymptote_accuracy": "late_acc"})
    ttc_summary = ttc_df.groupby("animal")["ttc"].agg(mean_ttc="mean", sem_ttc="sem", n="count").reset_index()
    late_summary = late_acc_df.groupby("animal")["late_acc"].agg(
        mean_late_acc="mean", sem_late_acc="sem", n="count").reset_index()
    animals_ordered = [a for a in p["animal_order"] if a in ttc_summary["animal"].values]
    ttc_summary = ttc_summary.set_index("animal").loc[animals_ordered].reset_index()
    late_summary = late_summary.set_index("animal").loc[
        [a for a in animals_ordered if a in late_summary["animal"].values]].reset_index()

    (wt, ht), (wb, hb) = sz["c_top"], sz["c_bottom"]
    left, right, bottom, gap, top = 0.6, 0.15, 0.75, sz["c_gap"], 0.1
    W, H = left + max(wt, wb) + right, bottom + hb + gap + ht + top
    fig = plt.figure(figsize=(W, H))
    ax_top = fig.add_axes([left / W, (bottom + hb + gap) / H, wt / W, ht / H])
    ax_bot = fig.add_axes([left / W, bottom / H, wb / W, hb / H])

    _bars_with_session_dots(ax_top, ttc_summary, ttc_df, "ttc", config, rng)
    ax_top.set_ylabel("trials to criterion", fontsize=fs)
    ttc_max = float(ttc_df["ttc"].max())
    ax_top.set_ylim(0, ttc_max * 1.05)
    ax_top.yaxis.set_major_locator(plt.MultipleLocator(50 if ttc_max >= 50 else 20))   # submitted: 0, 50
    ax_top.set_xticks(np.arange(len(ttc_summary)))
    ax_top.set_xticklabels([])
    ax_top.tick_params(axis="x", length=0)

    x_pos = _bars_with_session_dots(ax_bot, late_summary, late_acc_df, "late_acc", config, rng)
    ax_bot.set_ylabel("late accuracy", fontsize=fs)
    ax_bot.set_ylim(0, 1.05)
    ax_bot.set_yticks([0, 0.5, 1.0])
    ax_bot.set_xticks(x_pos)
    ax_bot.set_xticklabels(late_summary["animal"], rotation=45, ha="right", rotation_mode="anchor")
    ax_bot.set_xlabel("animal", fontsize=fs, labelpad=-4)
    for ax in (ax_top, ax_bot):
        clean_axes(ax)
        _ticks(ax, config)
    ax_top.tick_params(axis="x", length=0)
    fig.align_ylabels([ax_top, ax_bot])

    record(out_path, ttc_summary, suffix="ttc_animal_means",
           note="One row per animal (top panel bars); mean_ttc/sem_ttc are the across-session mean and SEM of trials to criterion, n = sessions")
    record(out_path, ttc_df[ttc_df["animal"].isin(animals_ordered)], suffix="ttc_sessions",
           note="One row per session (top panel points); ttc is trials to criterion in that session")
    record(out_path, late_summary, suffix="late_accuracy_animal_means",
           note="One row per animal (bottom panel bars); mean_late_acc/sem_late_acc are the across-session mean and SEM, n = sessions")
    record(out_path, late_acc_df[late_acc_df["animal"].isin(animals_ordered)], suffix="late_accuracy_sessions",
           note="One row per session (bottom panel points); late_acc is the mean accuracy over the final trials of each block in that session")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_session_bins(all_sessions_df, session_bin_size, config, out_path):
    """Panel d as submitted (CELL 10, In[12]): each animal's per-session accuracy
    as faint dots and its centred 5-session (session_bin_size) rolling mean as a
    line, grey dashed chance line, x 0-10. The rolling mean is computed over the
    animal's whole session series and the axis shows sessions 0-10, as in the
    source. The returned statistic (accuracy in sessions 0-4 vs 5-9, per-animal
    test vs chance) is unchanged."""
    p = _p(config)
    fs = p["fontsize"]
    lw = p["line_width"]

    d = all_sessions_df.copy()
    d["session_bin"] = (d["session_number"] // session_bin_size) * session_bin_size
    bin0 = d[d["session_bin"] == 0]["accuracy"]
    bin1 = d[d["session_bin"] == session_bin_size]["accuracy"]

    max_session = 2 * session_bin_size
    w, h = config["fig1"]["panel_axes_in"]["d"]
    fig, ax = fixed_axes(w, h)
    animals = sort_animals(d["animal"].unique().tolist(), p["animal_order"])
    binned_frames, rolling_frames = [], []
    for animal in animals:
        adf = d[d["animal"] == animal].sort_values("session_number")
        color = p["animal_colors"].get(animal, "#888")
        ax.scatter(adf["session_number"], adf["accuracy"], s=20, color=color, alpha=0.3, edgecolor="none",
                   zorder=5, clip_on=True)
        if len(adf) >= 3:
            roll = adf["accuracy"].rolling(window=min(session_bin_size, len(adf)), center=True, min_periods=1).mean()
            ax.plot(adf["session_number"], roll, color=color, linewidth=1.5, alpha=0.8, zorder=10)
            rolling_frames.append(pd.DataFrame({"animal": animal, "session_number": adf["session_number"].values,
                                                "rolling_accuracy": roll.values}))
        adp = adf[adf["session_number"] < max_session]
        binned = adp.groupby("session_bin")["accuracy"].mean().reset_index()
        binned_frames.append(binned.assign(animal=animal, x_plotted=binned["session_bin"] + session_bin_size / 2))
    ax.axhline(0.5, color=CHANCE_GREY, linestyle=(0, CHANCE_DASHES), linewidth=1.2, zorder=1)
    ax.set_xlabel("session #", fontsize=fs, labelpad=1)
    ax.set_ylabel("accuracy", fontsize=fs)
    ax.set_xlim(0, max_session)
    ax.set_ylim(0, 1.05)
    ax.set_xticks([0, 5, 10])
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    clean_axes(ax)
    ax.grid(axis="y", alpha=0.3, linestyle=":", linewidth=lw)
    _ticks(ax, config)

    d_plot = d[d["session_number"] <= max_session]
    record(out_path, d_plot, suffix="sessions",
           note="One row per session shown (dots, sessions 0-10); accuracy is that session's overall accuracy, session_number counts from the animal's first session",
           columns=["animal", "session_number", "session_bin", "accuracy"])
    if rolling_frames:
        rf = pd.concat(rolling_frames, ignore_index=True)
        record(out_path, rf[rf["session_number"] <= max_session], suffix="animal_rolling_means",
               note=f"One row per animal x session (lines, sessions 0-10); rolling_accuracy is the centred "
                    f"{session_bin_size}-session rolling mean over the animal's whole session series")
    if binned_frames:
        record(out_path, pd.concat(binned_frames, ignore_index=True), suffix="animal_bin_means",
               note="One row per animal x session bin (sessions 0-4, 5-9; not drawn, the basis of the bin statistics); "
                    "accuracy is the mean over that animal's sessions in the bin, x_plotted the bin centre",
               columns=["animal", "session_bin", "x_plotted", "accuracy"])
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Per-session values are NOT independent observations (n=50 sessions
    # come from only ~10 animals) -- testing against chance at the session
    # level would pseudoreplicate and inflate significance. Aggregate to
    # one mean per ANIMAL first (matching the manuscript's stated n=10),
    # then test on those.
    bin1_per_animal = d[d["session_bin"] == session_bin_size].groupby("animal")["accuracy"].mean()
    bin0_per_animal = d[d["session_bin"] == 0].groupby("animal")["accuracy"].mean()

    _, p_val = scipy_stats.mannwhitneyu(bin0, bin1) if len(bin0) > 0 and len(bin1) > 0 else (np.nan, np.nan)
    _, p_vs_chance = scipy_stats.wilcoxon(bin1_per_animal - 0.5) if len(bin1_per_animal) > 1 else (np.nan, np.nan)
    return {
        "bin0_mean": bin0.mean(), "bin0_sem": scipy_stats.sem(bin0), "bin0_n": len(bin0),
        "bin1_mean": bin1.mean(), "bin1_sem": scipy_stats.sem(bin1), "bin1_n": len(bin1),
        "bin1_per_animal_mean": bin1_per_animal.mean(), "bin1_per_animal_sem": scipy_stats.sem(bin1_per_animal),
        "n_animals": len(bin1_per_animal),
        "mannwhitney_p_bin0_vs_bin1": p_val,
        "wilcoxon_p_bin1_vs_chance_per_animal": p_vs_chance,
    }
