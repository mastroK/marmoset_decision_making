"""Panel rendering for Figure 5 (Q-guided choice: marmosets adhere to
learned Q-values on the majority of trials, with violations occurring
preferentially under conditions of uncertainty).

Restyled 2026-11-20 to reproduce the SUBMITTED Figure 5 exactly (v11 forSUB
page 5, ForBernardo/After_Lab_review/Figures_For_Submit_BioRXiv, and its
later copy in Updated_for_Adherence/ that relabels panel c "adherence rate"):
the source notebook's drawing code (07_GLM_HMM_v1_cleaned.ipynb, cells 14, 18
and 25, plus the Q-difference fill of cell 35) and the edits made afterwards
in Illustrator (lower-case labels, italic "Low Violation" / "High Violation"
titles, shaded Right/Left labels). Every axes is drawn at the size measured
from the submitted page (config fig5.panel_axes_in, inches; 8 pt type), so
the panels drop into the submitted layout unchanged.

Only the drawing changed. Every value, returned object and Source Data table
is the same as in the previous version of this module (SVGs kept at
outputs/figures/Fig5/_previous_2026-11-20_pipeline_style/).

This figure reuses the SAME per-trial Chose_Higher_Q quantity fitted for Supp
Fig 3 (src/behavior_metrics/q_following_model.py): "violation" is
1 - Chose_Higher_Q.

Content changes kept from the revision (reviewer-driven, not style):
* a, c: colour-vision-safe pair (ED-4). Adhered / rewarded = Okabe-Ito blue,
  violated / unrewarded = Okabe-Ito vermilion, replacing the submitted teal /
  red pair.
* b: the animal mean +/- SEM is drawn (the legend promises it; the submitted
  SEM bar was hidden under the mean dot): black SEM bar with caps over the
  submitted mean dot.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.lines as mlines

from .style import clean_axes, fixed_axes, abbrev, REWARDED_COLOR, UNREWARDED_COLOR
from ..io.source_data import record
from ..features.history_encoding import sort_animals


def _p(config):
    return config["plotting"]


def _ticks(ax, config):
    ax.tick_params(axis="both", labelsize=_p(config)["fontsize"], length=config["fig5"]["tick_length"],
                   width=_p(config)["line_width"])


def _labels(animals, config):
    """Animal tick / legend labels. The submitted Figure 5 uses full names
    (config fig5.animal_labels: "full"); "abbrev" gives the two-letter names
    used on the other figures."""
    return abbrev(animals, config) if config["fig5"].get("animal_labels") == "abbrev" else list(animals)


def _shade_blocks(ax, df, colors, alpha):
    """Background-shade each block by which side was the high-probability
    option (Figure 5a legend: "red, right; blue, left")."""
    for _, bdf in df.groupby("BlockCount"):
        s, e = bdf["Trial"].min(), bdf["Trial"].max()
        color = colors["high_prob_right"] if bdf["High_Prob_Is_Right"].iloc[0] else colors["high_prob_left"]
        ax.axvspan(s - 0.5, e + 0.5, color=color, alpha=alpha, linewidth=0, zorder=0)


def plot_fig5a(low_df, high_df, low_rate, high_rate, config, out_path):
    """Panel a as submitted (07 v1, cell 25 + cell 35's Q-difference fill +
    Illustrator edits): per session, top Q_right - Q_left (black) with the
    area to zero filled red (prefers right) / blue (prefers left) over the
    block shading; bottom the choice sequence as a step line with each choice
    coloured by adherence; italic "Low Violation" / "High Violation" titles;
    Right / Left tick labels on shaded boxes; x axis 0 to fig5.panel_a_xlim
    trials as submitted. Rows and columns at the submitted sizes."""
    p = _p(config)
    fs = p["fontsize"]
    lw = p["line_width"]
    c5 = config["fig5"]
    colors = c5["colors"]
    sz = c5["panel_axes_in"]
    gap = c5["panel_a_gaps_in"]
    xmax = c5["panel_a_xlim"]
    bg_alpha = c5["panel_a_block_alpha"]

    w = sz["a_q"][0]
    hq, hc = sz["a_q"][1], sz["a_choice"][1]
    left, right, bottom, top = 0.75, 0.15, 0.45, 0.3
    W = left + 2 * w + gap["cols"] + right
    H = bottom + hc + gap["rows"] + hq + top
    fig = plt.figure(figsize=(W, H))

    panels = [(low_df, "Low Violation"), (high_df, "High Violation")]
    for col, (df, title) in enumerate(panels):
        df = df.sort_values("Trial")
        x0 = left + col * (w + gap["cols"])
        ax_bot = fig.add_axes([x0 / W, bottom / H, w / W, hc / H])
        ax_top = fig.add_axes([x0 / W, (bottom + hc + gap["rows"]) / H, w / W, hq / H], sharex=ax_bot)

        # Top: Q difference.
        _shade_blocks(ax_top, df, colors, bg_alpha)
        t, q = df["Trial"].to_numpy(), df["Q_diff"].to_numpy()
        ax_top.fill_between(t, 0, q, where=q > 0, interpolate=True, color=c5["panel_a_fill_colors"]["right"],
                            alpha=c5["panel_a_fill_alpha"], linewidth=0, zorder=1)
        ax_top.fill_between(t, 0, q, where=q < 0, interpolate=True, color=c5["panel_a_fill_colors"]["left"],
                            alpha=c5["panel_a_fill_alpha"], linewidth=0, zorder=1)
        ax_top.plot(t, q, color="black", linewidth=1.2, zorder=3)
        ax_top.axhline(0, color="gray", linestyle="--", linewidth=0.6, alpha=0.8, zorder=2)
        ax_top.set_ylim(-1.0, 1.0)
        ax_top.set_yticks([-1.0, -0.5, 0, 0.5, 1.0])
        ax_top.text(0.024, 1.065, title, transform=ax_top.transAxes, fontsize=c5["panel_a_title_fontsize"],
                    style="italic", ha="left", va="baseline")
        for s_ in ["top", "right", "bottom"]:
            ax_top.spines[s_].set_visible(False)
        _ticks(ax_top, config)
        ax_top.tick_params(axis="x", labelbottom=False)

        # Bottom: choices.
        _shade_blocks(ax_bot, df, colors, bg_alpha)
        follow = df[df["Chose_Higher_Q"] == 1.0]
        violate = df[df["Chose_Higher_Q"] == 0.0]
        ax_bot.step(t, df["Choice_Binary"].to_numpy(), where="post", color="black", linewidth=0.8, alpha=0.6,
                    zorder=2)
        ax_bot.scatter(follow["Trial"], follow["Choice_Binary"], color=colors["follow"], s=15, alpha=0.6,
                       zorder=4, label="Follow Q")
        ax_bot.scatter(violate["Trial"], violate["Choice_Binary"], color=colors["violation"], s=15, alpha=0.8,
                       zorder=5, label="Violation")
        ax_bot.set_ylim(-0.05, 1.05)
        ax_bot.set_yticks([0, 1])
        ax_bot.set_yticklabels(["Left", "Right"])
        for lab, key in zip(ax_bot.get_yticklabels(), ["high_prob_left", "high_prob_right"]):
            lab.set_bbox(dict(boxstyle="square,pad=0.45", facecolor=colors[key], alpha=bg_alpha, edgecolor="none"))
        ax_bot.set_ylabel("choice", fontsize=fs)
        ax_bot.set_xlabel("trial", fontsize=fs)
        ax_bot.set_xlim(0, xmax)
        ax_bot.set_xticks(np.arange(0, xmax + 1, 50))
        ax_bot.legend(fontsize=fs, frameon=False, loc="lower right", bbox_to_anchor=(0.97, 1.0), ncol=2,
                      borderaxespad=0.0, scatterpoints=1)
        clean_axes(ax_bot)
        _ticks(ax_bot, config)
        if col == 0:
            ax_top.set_ylabel(r"$\mathregular{Q_{right}}$ - $\mathregular{Q_{left}}$", fontsize=fs)

    # Source Data (ED-6): the trials of each representative session.
    trial_cols = ["Animal_Name", "Session_ID", "Trial", "BlockCount", "High_Prob_Is_Right",
                  "Q_diff", "Choice_Binary", "Chose_Higher_Q"]
    for df, rate, suffix in [(low_df, low_rate, "low_violation_session"), (high_df, high_rate, "high_violation_session")]:
        record(out_path, df.sort_values("Trial"), suffix=suffix,
               note=f"one row per trial of the session (violation rate over the whole session = {rate:.3f}; the "
                    f"panel shows trials 0-{xmax}): Q_diff = Q_right - Q_left (top line), Choice_Binary "
                    "(1=right, 0=left; bottom dots), Chose_Higher_Q (1 = adhered/blue, 0 = violation/"
                    "vermilion), High_Prob_Is_Right (block shading), BlockCount",
               columns=trial_cols)

    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig5b(violation_by_animal, config, out_path):
    """Panel b as submitted (07 v1, cell 18): session dots in the animal
    colour, large animal-colour mean dot with black edge, dashed overall mean
    with legend "Overall mean=...", animal names at 45 degrees. The SEM across
    the animal's sessions is drawn as a black bar with caps over the mean dot
    (reviewer item: the legend promises mean +/- SEM)."""
    p = _p(config)
    fs = p["fontsize"]
    c5 = config["fig5"]
    animal_colors = p["animal_colors"]
    session_animal = violation_by_animal["session_animal"]
    animals = sort_animals(list(session_animal["Animal_Name"].unique()), c5["animal_order"])
    overall_mean = violation_by_animal["overall_mean_pooled_sessions"]

    rng = np.random.default_rng(config["random_seed"])
    fig, ax = fixed_axes(*c5["panel_axes_in"]["b"])
    for i, animal in enumerate(animals):
        sdf = session_animal[session_animal["Animal_Name"] == animal]
        color = animal_colors.get(animal, "gray")
        ax.scatter(rng.normal(i, 0.07, size=len(sdf)), sdf["Violation_Rate"].values,
                   color=color, alpha=0.4, s=20, linewidths=1.0, zorder=3)
        m, se = sdf["Violation_Rate"].mean(), sdf["Violation_Rate"].sem()
        ax.plot([i], [m], "o", color=color, markersize=8.4, markeredgecolor="black", markeredgewidth=0.7, zorder=5)
        ax.errorbar([i], [m], yerr=[se], fmt="none", ecolor="black", elinewidth=0.75, capsize=2.5,
                    capthick=0.75, zorder=6)
    ax.axhline(overall_mean, color="black", linestyle="--", linewidth=0.75, alpha=0.6,
               label=f"Overall mean={overall_mean:.3f}")
    ax.set_xticks(range(len(animals)))
    ax.set_xticklabels(_labels(animals, config), rotation=45)
    ax.set_xlim(-0.31, len(animals) - 0.67)
    ax.set_ylabel("violation rate", fontsize=fs)
    ax.set_ylim(0, 0.6)
    ax.set_yticks(np.round(np.arange(0, 0.61, 0.1), 1))
    ax.legend(fontsize=fs, frameon=False, loc="upper right", bbox_to_anchor=(1.106, 0.98), borderaxespad=0.0)
    clean_axes(ax)
    _ticks(ax, config)

    # Source Data (ED-6)
    record(out_path, session_animal, suffix="sessions",
           note="one row per session (small dots): Violation_Rate = 1 - P(chose higher-Q option)",
           columns=["Animal_Name", "Session_ID", "Violation_Rate"])
    animal_summary = (session_animal.groupby("Animal_Name")["Violation_Rate"]
                      .agg(mean_violation_rate="mean", sem_violation_rate="sem", n_sessions="count")
                      .reindex(animals).reset_index())
    animal_summary["overall_mean_pooled_sessions"] = overall_mean
    record(out_path, animal_summary, suffix="animal_means",
           note="one row per animal (large dot with black SEM bar): mean and SEM of the violation rate "
                "across sessions, n_sessions; "
                "overall_mean_pooled_sessions = dashed line")

    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig5c(by_outcome, config, out_path):
    """Panel c as submitted (07 v1, cell 14 panel C + the Updated_for_Adherence
    relabel): session dots after unrewarded / rewarded trials joined by grey
    lines, large mean dot with black edge (SEM bar in the dot colour, as
    drawn), dashed line at 0.5, y label "adherence rate". Colours are the
    colour-vision-safe vermilion (unrewarded) / blue (rewarded) pair (ED-4)
    in place of the submitted red / teal.

    Corrected 2026-11-25: split by the PREVIOUS trial's outcome
    (Prev_Outcome_Binary; the submitted panel split by the scored trial's own
    outcome), and the single-kappa model's predicted adherence is drawn as an
    open grey diamond beside each mean (Model_P_Higher_Q, averaged like the
    observed values)."""
    p = _p(config)
    fs = p["fontsize"]
    c5 = config["fig5"]
    session_outcome = by_outcome["session_outcome"].rename(columns={"Prev_Outcome_Binary": "Outcome_Binary"})
    outcome_labels = {0: "unrewarded", 1: "rewarded"}
    outcome_colors = {0: UNREWARDED_COLOR, 1: REWARDED_COLOR}

    rng = np.random.default_rng(config["random_seed"])
    fig, ax = fixed_axes(*c5["panel_axes_in"]["c"])
    for outcome in [0, 1]:
        sdf = session_outcome[session_outcome["Outcome_Binary"] == outcome]
        mean, sem = sdf["Chose_Higher_Q"].mean(), sdf["Chose_Higher_Q"].sem()
        ax.scatter(rng.normal(outcome, 0.07, size=len(sdf)), sdf["Chose_Higher_Q"].values,
                   color=outcome_colors[outcome], alpha=0.4, s=9, linewidths=0.8, zorder=3)
        ax.errorbar([outcome], [mean], yerr=[sem], fmt="o", color=outcome_colors[outcome], markersize=5.8,
                    capsize=2.9, elinewidth=0.75, markeredgecolor="black", markeredgewidth=0.7, zorder=5)
        ax.scatter([outcome + 0.2], [sdf["Model_P_Higher_Q"].mean()], marker="D", s=22, facecolor="white",
                   edgecolor="0.35", linewidths=0.9, zorder=6, label="model" if outcome == 0 else None)
    for _, sdf in session_outcome.groupby("Session_ID"):
        if len(sdf) == 2:
            vals = sdf.sort_values("Outcome_Binary")
            ax.plot([0, 1], vals["Chose_Higher_Q"].values, color="gray", linewidth=0.5, alpha=0.2, zorder=2)
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1.0, alpha=0.5, zorder=1)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([outcome_labels[0], outcome_labels[1]])
    ax.set_xlim(-0.22, 1.36)
    ax.set_xlabel("previous trial", fontsize=fs)
    ax.set_ylabel("adherence rate", fontsize=fs)
    ax.legend(loc="lower right", frameon=False, fontsize=fs - 1, handletextpad=0.3, borderaxespad=0.2)
    ax.set_ylim(0.25, 1.0)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    clean_axes(ax)
    _ticks(ax, config)

    # Source Data (ED-6)
    record(out_path, session_outcome, suffix="sessions",
           note="one row per session x previous-trial outcome (dots, paired by grey lines): "
                "Chose_Higher_Q = adherence rate; Model_P_Higher_Q = the model's predicted adherence; "
                "Outcome_Binary = outcome of the PREVIOUS trial, 0 = unrewarded, 1 = rewarded",
           columns=["Animal_Name", "Session_ID", "Outcome_Binary", "Chose_Higher_Q", "Model_P_Higher_Q"])
    outcome_summary = (session_outcome.groupby("Outcome_Binary")
                       .agg(mean_adherence=("Chose_Higher_Q", "mean"),
                            model_predicted_adherence=("Model_P_Higher_Q", "mean"),
                            n_sessions=("Chose_Higher_Q", "count")).reset_index())
    outcome_summary["outcome"] = outcome_summary["Outcome_Binary"].map(outcome_labels)
    record(out_path, outcome_summary, suffix="outcome_means",
           note="one row per previous-trial outcome (large dots): mean adherence rate across sessions; "
                "model_predicted_adherence = open grey diamond; n_sessions",
           columns=["Outcome_Binary", "outcome", "mean_adherence", "model_predicted_adherence", "n_sessions"])

    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig5d(violation_by_trial_in_block, config, out_path):
    """Panel d as submitted (07 v1, cell 18 panel 3 + Illustrator edits): one
    line per animal, black mean line without markers, two-column legend at
    the upper right (animal order as on the submitted legend,
    fig5.panel_d_legend_order), x from -0.5 to 19.5."""
    p = _p(config)
    fs = p["fontsize"]
    c5 = config["fig5"]
    animal_colors = p["animal_colors"]
    xlim = c5["trial_in_block_xlim"]

    animal_pos = (
        violation_by_trial_in_block.groupby(["Animal_Name", "Trial_in_Block"])["Violation_Rate"]
        .mean().reset_index()
    )
    pos_mean = violation_by_trial_in_block.groupby("Trial_in_Block")["Violation_Rate"].mean()
    present = list(animal_pos["Animal_Name"].unique())
    legend_order = [a for a in c5.get("panel_d_legend_order", []) if a in present]
    animals = legend_order + sort_animals([a for a in present if a not in legend_order], c5["animal_order"])
    labels = dict(zip(animals, _labels(animals, config)))

    fig, ax = fixed_axes(*c5["panel_axes_in"]["d"])
    for animal in animals:
        sdf = animal_pos[animal_pos["Animal_Name"] == animal].sort_values("Trial_in_Block")
        ax.plot(sdf["Trial_in_Block"], sdf["Violation_Rate"], color=animal_colors.get(animal, "gray"),
                linewidth=1.3, alpha=0.6, label=labels[animal], zorder=2)
    ax.plot(pos_mean.index, pos_mean.values, color="black", linewidth=1.2, label="Mean", zorder=5)
    ax.set_xlabel("trial in block", fontsize=fs)
    ax.set_ylabel("violation rate", fontsize=fs)
    ax.set_xlim(-0.5, xlim - 0.5)
    ax.set_xticks([0, 5, 10, 15])
    ax.set_ylim(0, 0.6)
    ax.set_yticks(np.round(np.arange(0, 0.61, 0.1), 1))
    ax.legend(fontsize=c5["panel_d_legend_fontsize"], frameon=False, ncol=2, loc="upper right",
              bbox_to_anchor=(1.0, 1.02), borderaxespad=0.1, columnspacing=0.4)
    clean_axes(ax)
    _ticks(ax, config)

    # Source Data (ED-6)
    record(out_path, animal_pos, suffix="animal_by_position",
           note="one row per animal x trial-in-block (coloured lines): Violation_Rate = mean over that "
                "animal's sessions",
           columns=["Animal_Name", "Trial_in_Block", "Violation_Rate"])
    pos_n = violation_by_trial_in_block.groupby("Trial_in_Block")["Violation_Rate"].count()
    record(out_path, pd.DataFrame({"Trial_in_Block": pos_mean.index, "Violation_Rate": pos_mean.values,
                                   "n_animal_sessions": pos_n.reindex(pos_mean.index).values}),
           suffix="mean_by_position",
           note="one row per trial-in-block (black line): mean violation rate over all animal-sessions")

    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
