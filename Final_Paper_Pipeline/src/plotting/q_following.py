"""Panel rendering for Supplementary Figure 3 (Q-following validation:
P(follows Q-values) by animal, by trial-in-block, by previous outcome).

Source: _source_archive/by_figure/SuppFig3/SuppFig3_candidate_07_GLM_HMM_v1_cleaned.ipynb,
the single cell saving `QValue_Following_Session_Level.svg`
(`fig, axes = plt.subplots(1, 3, figsize=(8, 3))`).

Notable fidelity points ported from that cell (not merely approximated):
- Panel A's animal order is `session_animal['Animal_Name'].unique()`, i.e.
  whatever order falls out of pandas' (alphabetically-sorted-by-default)
  groupby -- NOT `plotting.animal_order`'s canonical left-to-right list used
  elsewhere in this pipeline. Reproduced verbatim rather than "fixed", per
  the pixel-fidelity requirement.
- Panel B plots each animal's trace with `label=animal` and ends with
  `ax.legend(fontsize=FONTSIZE-1, frameon=False)` -- a 10-entry animal-name
  legend is part of the published panel.
- Panel C draws a faint gray line connecting each session's paired
  Rewarded/Unrewarded points (`color='gray', linewidth=0.5, alpha=0.2`).
- All three panels set explicit y-ticks at [0.25, 0.5, 0.75, 1.0].
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, LinearSegmentedColormap, to_rgba
from matplotlib.patches import Patch

from .style import clean_axes, fixed_axes, REWARDED_COLOR, UNREWARDED_COLOR
from ..io.source_data import record
from ..features.history_encoding import sort_animals


def plot_q_following(by_animal, by_trial_in_block, by_outcome, config, out_path):
    # Shared pipeline font size / tick length (8 pt / 2 pt), as in every other
    # figure; the source cell's own 11 pt / 4 pt (config.yaml's
    # suppfig3_fontsize / suppfig3_tick_length) are no longer used.
    fontsize = config["plotting"]["fontsize"]
    tick_length = config["plotting"]["tick_length"]
    lw = config["plotting"]["line_width"]
    animal_colors = config["plotting"]["animal_colors"]

    fig, axes = plt.subplots(1, 3, figsize=(8, 3))

    # Panel A: by animal
    ax = axes[0]
    session_animal = by_animal["session_animal"]
    # Matches source exactly: plain `.unique()` order (alphabetical, a side
    # effect of the upstream groupby), not the canonical animal_order.
    animals = list(session_animal["Animal_Name"].unique())
    for i, animal in enumerate(animals):
        sdf = session_animal[session_animal["Animal_Name"] == animal]
        mean = sdf["Chose_Higher_Q"].mean()
        sem = sdf["Chose_Higher_Q"].sem()
        color = animal_colors.get(animal, "gray")
        ax.scatter(np.random.normal(i, 0.07, size=len(sdf)), sdf["Chose_Higher_Q"].values,
                   color=color, alpha=0.4, s=20, zorder=3)
        ax.errorbar(i, mean, yerr=sem, fmt="o", color=color, markersize=8, capsize=4,
                    linewidth=lw * 1.5, markeredgecolor="black", markeredgewidth=0.8, zorder=5)
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1, alpha=0.5)
    ax.set_xticks(range(len(animals)))
    ax.set_xticklabels(animals, fontsize=fontsize, rotation=45)
    ax.set_ylabel("p(follows Q-values)", fontsize=fontsize + 1)
    ax.set_ylim(0.25, 1.0)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    clean_axes(ax)
    ax.tick_params(labelsize=fontsize, length=tick_length)

    # Panel B: by trial in block
    ax = axes[1]
    animal_pos = (
        by_trial_in_block.groupby(["Animal_Name", "Trial_in_Block"])["Chose_Higher_Q"]
        .mean().reset_index()
    )
    pos_mean = by_trial_in_block.groupby("Trial_in_Block")["Chose_Higher_Q"].mean()
    pos_sem = by_trial_in_block.groupby("Trial_in_Block")["Chose_Higher_Q"].sem()
    for animal, sdf in animal_pos.groupby("Animal_Name"):
        sdf = sdf.sort_values("Trial_in_Block")
        ax.plot(sdf["Trial_in_Block"], sdf["Chose_Higher_Q"],
                color=animal_colors.get(animal, "gray"), linewidth=1.2, alpha=0.6, zorder=2,
                label=animal)
    ax.fill_between(pos_mean.index, pos_mean.values - pos_sem.values, pos_mean.values + pos_sem.values,
                     alpha=0.25, color="black")
    ax.plot(pos_mean.index, pos_mean.values, "o-", color="black", linewidth=lw * 1.5, markersize=5, zorder=5)
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1, alpha=0.5)
    ax.set_xlabel("Trial in Block", fontsize=fontsize + 1)
    ax.set_ylabel("p(follows Q-values)", fontsize=fontsize + 1)
    ax.set_ylim(0.25, 1.0)
    ax.set_xlim(-0.5, 20)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    clean_axes(ax)
    ax.tick_params(labelsize=fontsize, length=tick_length)
    # two-column key in the empty lower-right corner, clear of the 0.5 line
    ax.legend(fontsize=fontsize - 1, frameon=False, loc="lower right", ncol=2,
              handlelength=1.2, columnspacing=0.8, labelspacing=0.3)

    # Panel C: by previous outcome
    ax = axes[2]
    # previous-trial outcome (corrected 2026-11-25; see q_following_by_outcome)
    session_outcome = by_outcome["session_outcome"].rename(columns={"Prev_Outcome_Binary": "Outcome_Binary"})
    outcome_labels = {0: "Unrewarded", 1: "Rewarded"}
    # unrewarded vermilion / rewarded blue, as in Fig 5c and panel c (was red /
    # teal; ED-4)
    outcome_colors = {0: UNREWARDED_COLOR, 1: REWARDED_COLOR}
    for outcome in [0, 1]:
        sdf = session_outcome[session_outcome["Outcome_Binary"] == outcome]
        mean = sdf["Chose_Higher_Q"].mean()
        sem = sdf["Chose_Higher_Q"].sem()
        ax.scatter(np.random.normal(outcome, 0.07, size=len(sdf)), sdf["Chose_Higher_Q"].values,
                   color=outcome_colors[outcome], alpha=0.4, s=20, zorder=3)
        ax.errorbar(outcome, mean, yerr=sem, fmt="o", color=outcome_colors[outcome], markersize=8,
                    capsize=4, linewidth=lw * 1.5, markeredgecolor="black", markeredgewidth=0.8, zorder=5)
    # Connect session-matched (Unrewarded, Rewarded) pairs.
    for session_id, sdf in session_outcome.groupby("Session_ID"):
        if len(sdf) == 2:
            vals = sdf.sort_values("Outcome_Binary")
            ax.plot([0, 1], vals["Chose_Higher_Q"].values, color="gray", linewidth=0.5, alpha=0.2, zorder=2)
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1, alpha=0.5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([outcome_labels[0], outcome_labels[1]], fontsize=fontsize)
    ax.set_ylabel("p(follows Q-values)", fontsize=fontsize + 1)
    ax.set_ylim(0.25, 1.0)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    clean_axes(ax)
    ax.tick_params(labelsize=fontsize, length=tick_length)

    plt.tight_layout()

    # Source Data (ED-6), one frame per plotted layer of the three panels.
    record(out_path, session_animal, suffix="a_sessions",
           note="panel a, one row per session (dots): Chose_Higher_Q = P(follows Q-values)",
           columns=["Animal_Name", "Session_ID", "Chose_Higher_Q"])
    record(out_path, session_animal.groupby("Animal_Name")["Chose_Higher_Q"]
           .agg(mean="mean", sem="sem", n_sessions="count").reindex(animals).reset_index(),
           suffix="a_animal_means",
           note="panel a, one row per animal (large dot +/- error bar): mean and SEM across sessions")
    record(out_path, animal_pos, suffix="b_animal_by_position",
           note="panel b, one row per animal x trial-in-block (coloured lines): mean over sessions",
           columns=["Animal_Name", "Trial_in_Block", "Chose_Higher_Q"])
    record(out_path, pd.DataFrame({"Trial_in_Block": pos_mean.index, "mean": pos_mean.values,
                                   "sem": pos_sem.reindex(pos_mean.index).values,
                                   "n_animal_sessions": by_trial_in_block.groupby("Trial_in_Block")
                                   ["Chose_Higher_Q"].count().reindex(pos_mean.index).values}),
           suffix="b_mean_by_position",
           note="panel b, one row per trial-in-block (black line, shaded SEM): mean and SEM over "
                "all animal-sessions")
    record(out_path, session_outcome, suffix="c_sessions",
           note="panel c, one row per session x previous-trial outcome (dots, paired by grey lines); "
                "Outcome_Binary 0 = unrewarded, 1 = rewarded",
           columns=["Animal_Name", "Session_ID", "Outcome_Binary", "Chose_Higher_Q"])
    record(out_path, session_outcome.groupby("Outcome_Binary")["Chose_Higher_Q"]
           .agg(mean="mean", sem="sem", n_sessions="count").reset_index()
           .assign(outcome=lambda d: d["Outcome_Binary"].map(outcome_labels)),
           suffix="c_outcome_means",
           note="panel c, one row per outcome (large dot +/- error bar): mean and SEM across sessions")

    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Supplementary Figure 3 panels a-g, drawn as SUBMITTED (restyle 2026-11-24).
# Ground truth for appearance: 2026_Marmoset_FigurePanels_v11_forSUB-11.png
# (page "Supplementary Figure 3", 300 dpi, panels placed 1:1). Axes boxes,
# limits and type sizes were measured on that page and live in config.yaml
# `suppfig3:` (panel_axes_in etc.). Unlike the main figures, this page kept
# full animal names (no two-letter Illustrator relabel), 11 pt type in a-f
# (the source cell's FONTSIZE, config plotting.suppfig3_fontsize) and
# alphabetical animal order. Every computation, Source Data frame and
# returned value is unchanged; only the drawing differs.
# ---------------------------------------------------------------------------

def _s3(config):
    """Shared S3 drawing parameters (submitted page)."""
    p = config["plotting"]
    c = config["suppfig3"]
    return dict(fs=p["suppfig3_fontsize"], tick=p["suppfig3_tick_length"], lw=p["line_width"],
                colors=p["animal_colors"], ax=c["panel_axes_in"], c=c)


def _s3_ticks(ax, s, fs=None, lw=None):
    lw = s["lw"] if lw is None else lw
    ax.tick_params(labelsize=s["fs"] if fs is None else fs, length=s["tick"], width=lw)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(lw)
    clean_axes(ax)


def _alpha_order(animals):
    """Animal order on the submitted S3 page: alphabetical (Fiona, Knuckles,
    Sonic, Sunflower, Zazu), the pandas groupby order of the source notebook."""
    return sorted(animals)


def _fmt_p(p):
    """p value as printed on the submitted panels: 'p < 0.0001' below that,
    otherwise one significant figure for p < 0.001 and three decimals above."""
    if p < 0.0001:
        return "p < 0.0001"
    if p < 0.001:
        return f"p = {p:.1g}"
    return f"p = {p:.3f}"


def plot_panel_a_follow_q_by_animal(by_animal, config, out_path):
    """Panel a alone (the first plot of q_following_panels.svg): session dots
    in the animal colour (alpha 0.4), large animal-colour mean dot with black
    edge and its SEM bar, full animal names at 45 degrees, y 0.25-1.0. The
    submitted panel has no 0.5 reference line (removed from the source cell's
    output) and a 0.8 pt axis frame, 12 pt y label."""
    s = _s3(config)
    fs = s["fs"]
    session_animal = by_animal["session_animal"]
    animals = _alpha_order(list(session_animal["Animal_Name"].unique()))

    rng = np.random.default_rng(config["random_seed"])
    fig, ax = fixed_axes(*s["ax"]["a"])
    for i, animal in enumerate(animals):
        sdf = session_animal[session_animal["Animal_Name"] == animal]
        color = s["colors"].get(animal, "gray")
        mean, sem = sdf["Chose_Higher_Q"].mean(), sdf["Chose_Higher_Q"].sem()
        ax.scatter(rng.normal(i, 0.07, size=len(sdf)), sdf["Chose_Higher_Q"].values,
                   color=color, alpha=0.4, s=20, linewidths=1.0, zorder=3)
        ax.errorbar(i, mean, yerr=sem, fmt="o", color=color, markersize=8, capsize=4,
                    linewidth=0.75, markeredgecolor="black", markeredgewidth=0.8, zorder=5)
    ax.set_xticks(range(len(animals)))
    ax.set_xticklabels(animals, rotation=45)
    ax.set_xlim(*s["c"]["panel_a_xlim"])
    ax.set_ylabel("p(follows Q-values)", fontsize=fs + 1)
    ax.set_ylim(0.25, 1.0)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    _s3_ticks(ax, s, lw=s["c"]["panel_a_frame_lw"])

    # Source Data (ED-6): same frames as q_following_panels' panel a
    record(out_path, session_animal, suffix="sessions",
           note="one row per session (dots): Chose_Higher_Q = P(follows Q-values)",
           columns=["Animal_Name", "Session_ID", "Chose_Higher_Q"])
    record(out_path, session_animal.groupby("Animal_Name")["Chose_Higher_Q"]
           .agg(mean="mean", sem="sem", n_sessions="count").reindex(animals).reset_index(),
           suffix="animal_means",
           note="one row per animal (large dot +/- error bar): mean and SEM across sessions")

    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_observed_vs_predicted_adherence(result, config, out_path):
    """Panel b as submitted: one animal-colour dot per animal (no edge, no
    legend), dashed grey identity line, both axes 0.6-0.8, labels
    "model predicted p(follow)" / "observed p(follow)"."""
    s = _s3(config)
    fig, ax = fixed_axes(*s["ax"]["b"])
    for animal in result["animal_observed"]:
        ax.scatter(result["animal_predicted"][animal], result["animal_observed"][animal],
                   color=s["colors"].get(animal, "gray"), s=90, linewidths=0, zorder=5)

    lims = s["c"]["panel_b_lims"]
    ax.plot(lims, lims, "--", color="gray", linewidth=1.0, zorder=1)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ticks = np.round(np.arange(lims[0], lims[1] + 1e-9, 0.1), 1)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xlabel("model predicted p(follow)", fontsize=s["fs"])
    ax.set_ylabel("observed p(follow)", fontsize=s["fs"])
    _s3_ticks(ax, s)

    # Source Data (ED-6)
    record(out_path, pd.DataFrame({
        "Animal_Name": list(result["animal_observed"].keys()),
        "policy_predicted_adherence": [result["animal_predicted"][a] for a in result["animal_observed"]],
        "observed_adherence": [result["animal_observed"][a] for a in result["animal_observed"]],
    }), note="one row per animal (dot): x = model-predicted adherence (the fitted policy's probability of "
             "choosing the higher-Q option, averaged per session then per animal), y = observed adherence rate")

    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_adherence_diff_by_qdiff(binned_df, config, out_path):
    """Panel c as submitted: observed-minus-model p(follow) against
    |Q_right - Q_left| after reward / after loss, thick lines with SEM
    shading, the two conditions named by coloured text inside the axes (no
    legend), dashed zero line, x label in upright type. Colours: the paper-wide colour-vision-safe
    blue / vermilion pair (ED-4); config suppfig3.outcome_colors can override them."""
    s = _s3(config)
    c = s["c"]
    fs = s["fs"]
    oc = c.get("outcome_colors", {})   # optional override (config suppfig3.outcome_colors); default = the paper-wide ED-4 pair
    colors = {1: (oc.get("after_reward", REWARDED_COLOR), "after reward"),
              0: (oc.get("after_loss", UNREWARDED_COLOR), "after loss")}

    fig, ax = fixed_axes(*s["ax"]["c"])
    for outcome, (color, label) in colors.items():
        d = binned_df[binned_df["prev_outcome"] == outcome].sort_values("bin_center")
        ax.fill_between(d["bin_center"], d["mean"] - d["sem"], d["mean"] + d["sem"],
                        facecolor=color, alpha=0.18, edgecolor=color, linewidth=0.5, zorder=2)
        ax.plot(d["bin_center"], d["mean"], color=color, linewidth=2.5, zorder=3)
        x, y, ha = c["panel_c_label_xy"][label.replace(" ", "_")]
        ax.text(x, y, label, color=color, fontsize=fs, ha=ha, va="baseline")

    ax.axhline(0, color="gray", linestyle="--", linewidth=1.0, zorder=1)
    ax.set_xlim(*c["panel_c_xlim"])
    ax.set_ylim(*c["panel_c_ylim"])
    ax.set_xticks([0.0, 0.5, 1.0])
    ax.set_yticks(np.round(np.arange(c["panel_c_ylim"][0], c["panel_c_ylim"][1] + 1e-9, 0.1), 1))
    ax.set_xlabel(r"|Q$_\mathregular{right}$ - Q$_\mathregular{left}$|", fontsize=fs)
    ax.set_ylabel("observed − model p(follow)", fontsize=fs)
    _s3_ticks(ax, s)

    # Source Data (ED-6)
    record(out_path, binned_df.assign(qdiff_bin=binned_df["qdiff_bin"].astype(str))
           .sort_values(["prev_outcome", "bin_center"]),
           note="one row per previous-outcome (1 = after reward, 0 = after loss) x |Q_right - Q_left| bin: "
                "mean observed-minus-predicted adherence (line), SEM (shading), n trials",
           columns=["prev_outcome", "qdiff_bin", "bin_center", "mean", "sem", "n"])

    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_violation_direction(result, config, out_path):
    """Panel d as submitted: stacked proportion bars, population then each
    animal (alphabetical). Left = darker segment (colour at alpha ~0.8, black
    edge) at the bottom, Right = pale segment (alpha ~0.35, grey edge) on top;
    proportions printed in white, "R"/"L" in bold on the population bar,
    Right/Left key above the top-right corner. Kept as stacked proportion
    bars under ED-7 (each bar is a proportion of hundreds of violation
    trials, not a small-sample mean)."""
    s = _s3(config)
    c = s["c"]
    fs = s["fs"]
    a_left, a_right = c["panel_d_alpha"]["left"], c["panel_d_alpha"]["right"]

    animals = _alpha_order(list(result["per_animal_prop_right"].keys()))
    labels = ["Population"] + animals
    prop_right = [result["population_prop_right"]] + [result["per_animal_prop_right"][a] for a in animals]
    prop_left = [result["population_prop_left"]] + [result["per_animal_prop_left"][a] for a in animals]
    bar_colors = [c["panel_d_population_color"]] + [s["colors"].get(a, "gray") for a in animals]

    fig, ax = fixed_axes(*s["ax"]["d"])
    x = np.arange(len(labels))
    for i in x:
        ax.bar(i, prop_left[i], width=0.8, color=to_rgba(bar_colors[i], a_left),
               edgecolor="#222222", linewidth=0.8, zorder=3)
        ax.bar(i, prop_right[i], bottom=prop_left[i], width=0.8, color=to_rgba(bar_colors[i], a_right),
               edgecolor="#999999", linewidth=0.8, zorder=2)
    vfs = c["panel_d_value_fontsize"]
    for i, (pl, pr) in enumerate(zip(prop_left, prop_right)):
        y_r = c["panel_d_value_y"]["right"] if pl < c["panel_d_value_y"]["right"] - 0.05 else pl + pr / 2
        y_l = c["panel_d_value_y"]["left"] if pl > c["panel_d_value_y"]["left"] + 0.05 else pl / 2
        ax.text(i, y_r, f"{pr:.2f}", ha="center", va="center", color="white", fontsize=vfs, zorder=5)
        ax.text(i, y_l, f"{pl:.2f}", ha="center", va="center", color="white", fontsize=vfs, zorder=5)
    ax.text(0, c["panel_d_letter_y"]["right"], "R", ha="center", va="center", color="white",
            fontsize=vfs, fontweight="bold", zorder=5)
    ax.text(0, c["panel_d_letter_y"]["left"], "L", ha="center", va="center", color="white",
            fontsize=vfs, fontweight="bold", zorder=5)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.7, len(labels) - 0.3)
    ax.set_ylabel("proportion of violations", fontsize=fs)
    ax.set_ylim(0, 1.0)
    ax.set_yticks(np.round(np.arange(0, 1.01, 0.2), 1))
    _s3_ticks(ax, s)
    handles = [Patch(facecolor=to_rgba(c["panel_d_population_color"], a_right), edgecolor="#999999",
                     linewidth=0.8, label="Right"),
               Patch(facecolor=to_rgba(c["panel_d_population_color"], a_left), edgecolor="#222222",
                     linewidth=0.8, label="Left")]
    ax.legend(handles=handles, ncol=2, frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.99),
              borderaxespad=0.0, handlelength=1.3, handleheight=1.0, handletextpad=0.4, columnspacing=1.2,
              prop={"size": c["panel_d_legend_fontsize"], "weight": "bold"})

    # Source Data (ED-6)
    n_viol = [result["n_violations_total"]] + [result["n_violations_per_animal"].get(a, np.nan) for a in animals]
    record(out_path, pd.DataFrame({"group": labels, "prop_left": prop_left, "prop_right": prop_right,
                                   "n_violation_trials": n_viol}),
           note="one row per stacked bar (population, then each animal): proportion of violation trials "
                "directed left (lower, darker segment) / right (upper, paler segment), n violation trials")

    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_paired_violation_comparison(result, ylabel, config, out_path):
    """Shared renderer for panels e/f, as submitted: one dot per session
    after a Q-violation and after following, joined by thin grey lines,
    a large condition-colour mean dot with black edge (SEM bar behind it),
    x labels at 45 degrees, y 0.25-1.0, p value in small type near the
    bottom. The p value is the pipeline's per-animal paired t-test
    (n = 5 animals; the submitted 'p < 0.0001' was the session-level test).
    Colours: violation vermilion / following blue, as in Fig 5 (ED-4); config suppfig3.outcome_colors can override them."""
    s = _s3(config)
    c = s["c"]
    pairs = result["session_pairs"]
    after_violation = [r["after_violation"] for r in pairs]
    after_adherence = [r["after_adherence"] for r in pairs]

    oc = c.get("outcome_colors", {})   # optional override (config suppfig3.outcome_colors); default = the paper-wide ED-4 pair
    col_v, col_f = oc.get("after_violation", UNREWARDED_COLOR), oc.get("after_following", REWARDED_COLOR)
    rng = np.random.default_rng(config["random_seed"])
    jv = rng.normal(0, 0.05, size=len(pairs))
    ja = rng.normal(1, 0.05, size=len(pairs))
    fig, ax = fixed_axes(*s["ax"]["e"])
    for x0, x1, av, aa in zip(jv, ja, after_violation, after_adherence):
        ax.plot([x0, x1], [av, aa], color="gray", linewidth=0.5, alpha=0.25, zorder=2)
    ax.scatter(jv, after_violation, color=col_v, alpha=0.5, s=20, linewidths=1.0, zorder=3)
    ax.scatter(ja, after_adherence, color=col_f, alpha=0.5, s=20, linewidths=1.0, zorder=3)
    for x, m, se, col in [(0, result["after_violation_mean"], result["after_violation_sem"], col_v),
                          (1, result["after_adherence_mean"], result["after_adherence_sem"], col_f)]:
        ax.errorbar(x, m, yerr=se, fmt="o", color=col, markersize=9, capsize=3, linewidth=0.75,
                    markeredgecolor="black", markeredgewidth=0.8, zorder=5)

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["after violation", "after following"], rotation=45, ha="right",
                       rotation_mode="anchor")
    ax.set_xlim(-0.215, 1.265)
    ax.set_ylabel(ylabel, fontsize=s["fs"])
    ax.set_ylim(0.25, 1.0)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    _s3_ticks(ax, s)
    ax.text(0.5, c["panel_ef_p_y"], _fmt_p(result["per_animal_ttest_p"]), ha="center", va="baseline",
            fontsize=c["panel_ef_p_fontsize"])

    # Source Data (ED-6)
    record(out_path, pd.DataFrame(pairs), suffix="session_pairs",
           note=f"one row per session (paired dots + grey line): {ylabel} after a Q-violation vs. after "
                "adhering",
           columns=["Animal_Name", "Session_ID", "after_violation", "after_adherence"])
    record(out_path, pd.DataFrame({
        "condition": ["after_violation", "after_adherence"],
        "mean": [result["after_violation_mean"], result["after_adherence_mean"]],
        "sem": [result["after_violation_sem"], result["after_adherence_sem"]],
        "n_sessions": [result["n_sessions"], result["n_sessions"]],
    }), suffix="means", note="one row per condition (large dot +/- error bar): mean and SEM across sessions")

    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_violation_vs_accuracy_by_animal(results, config, out_path):
    """Panel g as submitted: one small axes per animal (alphabetical), session
    dots in the animal colour shaded from pale (early) to full (late) with a
    black edge, thin solid regression line, dotted 0.5 line, shared y
    (0.45-0.85) and x (0.1-0.6), title "Animal / r=..., p=..." and a grey
    Early-Late colour bar at the right. All five axes are the same size (on
    the submitted page the colour bar had narrowed the last one)."""
    s = _s3(config)
    c = s["c"]
    fs = c["panel_g_fontsize"]
    animals = _alpha_order(list(results.keys()))
    ax_w, ax_h = s["ax"]["g"]
    gap = c["panel_g_gap_in"]
    left, bottom, right, top = 0.65, 0.55, 0.75, 0.55
    W = left + len(animals) * ax_w + (len(animals) - 1) * gap + right
    H = bottom + ax_h + top
    fig = plt.figure(figsize=(W, H))
    axes = []
    for k in range(len(animals)):
        x0 = left + k * (ax_w + gap)
        axes.append(fig.add_axes([x0 / W, bottom / H, ax_w / W, ax_h / H],
                                 sharey=axes[0] if axes else None))

    lo = c["panel_g_shade_min"]
    for ax, animal in zip(axes, animals):
        r = results[animal]
        sessions = r["sessions"]
        n = len(sessions)
        order = np.array([q["session_order"] for q in sessions])
        cmap = LinearSegmentedColormap.from_list(f"s3g_{animal}", ["white", s["colors"].get(animal, "gray")])
        shade = lo + (1 - lo) * order / max(n - 1, 1)
        vr = np.array([q["violation_rate"] for q in sessions])
        acc = np.array([q["p_high_prob"] for q in sessions])
        ax.axhline(0.5, color="#bbbbbb", linestyle=":", linewidth=0.6, zorder=1)
        ax.scatter(vr, acc, color=cmap(shade), edgecolor="black", linewidth=0.6, s=50, alpha=0.9, zorder=3)
        xs = np.linspace(vr.min(), vr.max(), 50) if n > 1 else vr
        ax.plot(xs, r["intercept"] + r["slope"] * xs, "-", color="black", linewidth=0.6, zorder=4)

        p_txt = "p<0.001" if r["p"] < 0.001 else f"p={r['p']:.3f}"
        ax.set_title(f"{animal}\nr={r['r']:.2f}, {p_txt}", fontsize=fs, pad=4, linespacing=1.15)
        ax.set_xlim(*c["panel_g_xlim"])
        ax.set_xticks([0.1, 0.3, 0.5])
        ax.set_ylim(*c["panel_g_ylim"])
        ax.set_yticks([0.5, 0.75])
        ax.set_xlabel("violation rate", fontsize=fs)
        _s3_ticks(ax, s, fs=fs)
        if ax is not axes[0]:
            ax.tick_params(labelleft=False)
    axes[0].set_yticklabels(["0.50", "0.75"])
    axes[0].set_ylabel("p(high prob)", fontsize=fs)

    # Early-Late key (grey, as submitted)
    cb_w, cb_h = c["panel_g_colorbar_in"]
    cb_x = left + len(animals) * ax_w + (len(animals) - 1) * gap + c["panel_g_colorbar_pad_in"]
    cax = fig.add_axes([cb_x / W, (bottom + (ax_h - cb_h) / 2) / H, cb_w / W, cb_h / H])
    cb = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap="Greys"), cax=cax)
    cb.set_ticks([0, 1])
    cb.set_ticklabels(["Early", "Late"])
    cb.ax.tick_params(labelsize=fs, length=s["tick"], width=s["lw"])
    cb.outline.set_linewidth(s["lw"])

    # Source Data (ED-6)
    session_rows = pd.concat(
        [pd.DataFrame(results[a]["sessions"]).assign(Animal_Name=a) for a in animals], ignore_index=True)
    record(out_path, session_rows, suffix="sessions",
           note="one row per session (dots, shaded pale-to-full animal colour by session_order): "
                "violation_rate (x), p_high_prob (y)",
           columns=["Animal_Name", "Session_ID", "session_order", "date", "violation_rate", "p_high_prob"])
    record(out_path, pd.DataFrame([{"Animal_Name": a, **{k: results[a][k] for k in
                                    ["slope", "intercept", "r", "p", "n_sessions"]}} for a in animals]),
           suffix="fit_params",
           note="one row per animal: linear regression (solid line) slope, intercept, r, p, n sessions")

    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
