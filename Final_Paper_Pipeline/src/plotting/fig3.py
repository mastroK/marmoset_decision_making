"""Panel rendering for Figure 3 (2-armed bandit acquisition).

Ported to match the ACTUAL rendered-figure code in the source notebook
(`_source_archive/by_figure/Fig3/06_Fig3_2ABT_v2.ipynb`, lines 1-1487 only
-- everything past that belongs to later figures and is out of scope).
Source cell line numbers cited per panel below. As in fig2.py, this only
changes rendered SVGs -- every function's returned stats dict (and
therefore the values manifest) is byte-identical to the previous version.

Same caveat as fig2.py: the qualitative exemplar-session schematic (panel
a) is not ported -- out of scope for this visual-fidelity pass.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats as scipy_stats

from .style import clean_axes, mean_with_error
from ..io.source_data import record
from ..features.history_encoding import sort_animals
from ..behavior_metrics.wsls import summarize_by_animal


def _tick_params(ax, config):
    p = config["plotting"]
    ax.tick_params(axis="both", labelsize=p["fontsize"], length=p["tick_length"])


def plot_trials_to_criterion(ttc_clean, config, out_path):
    """Per-animal mean line +/- SEM + jittered session points (06, In[29] /
    lines 1226-1280; bars replaced by mean lines per ED-7)."""
    fontsize = config["plotting"]["fontsize"]
    lw = config["plotting"]["line_width"]
    animal_colors = config["plotting"]["animal_colors"]
    animal_order = config["plotting"]["animal_order"]

    data = ttc_clean["trials_to_criterion"]
    animals = sort_animals(ttc_clean["animal"].unique().tolist(), animal_order)
    summary = {}
    for animal in animals:
        animal_data = ttc_clean[ttc_clean["animal"] == animal]["trials_to_criterion"]
        summary[animal] = {"mean": animal_data.mean(), "sem": scipy_stats.sem(animal_data), "n": len(animal_data)}

    rng = np.random.default_rng(config["random_seed"])
    x_pos = np.arange(len(animals))
    width = 0.6

    fig, ax = plt.subplots(figsize=(3, 2))
    # ED-7: mean line +/- SEM per animal in place of the bar.
    mean_with_error(ax, x_pos, [summary[a]["mean"] for a in animals],
                    sems=[summary[a]["sem"] for a in animals],
                    colors=[animal_colors[a] for a in animals], lw=lw, width=width)

    for idx, animal in enumerate(animals):
        animal_data = ttc_clean[ttc_clean["animal"] == animal]
        if len(animal_data) > 0:
            x_jitter = idx + rng.uniform(-0.15, 0.15, size=len(animal_data))
            ax.scatter(x_jitter, animal_data["trials_to_criterion"], s=15, color=animal_colors[animal],
                       alpha=0.6, edgecolor="black", linewidth=0.3, zorder=5)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(animals, rotation=45, ha="right")
    ax.set_ylabel("Trials to Criterion", fontsize=fontsize + 1)
    ax.set_xlabel("Animal", fontsize=fontsize + 1)
    clean_axes(ax)
    ax.grid(axis="y", alpha=0.3, linestyle=":", linewidth=lw)
    _tick_params(ax, config)
    plt.tight_layout()

    # Source Data (ED-6)
    record(out_path, pd.DataFrame([{"animal": a, **summary[a]} for a in animals]), suffix="animal_means",
           note="one row per animal: mean trials to criterion (mean line), SEM (error bar), n sessions")
    record(out_path, ttc_clean, suffix="sessions",
           note="one row per session (jittered dots); columns: session_id, animal, trials_to_criterion",
           columns=["session_id", "animal", "trials_to_criterion"])

    plt.savefig(out_path, dpi=300)
    plt.close(fig)

    return {"mean": data.mean(), "sem": scipy_stats.sem(data), "n": len(data)}


def plot_late_accuracy(late_acc_df, config, out_path):
    """Per-animal mean line +/- SEM + jittered session points (06, In[39] /
    lines 1447-1487; bars replaced by mean lines per ED-7)."""
    fontsize = config["plotting"]["fontsize"]
    lw = config["plotting"]["line_width"]
    animal_colors = config["plotting"]["animal_colors"]
    animal_order = config["plotting"]["animal_order"]

    data = late_acc_df["late_accuracy"].dropna()
    animals = sort_animals(late_acc_df["animal"].unique().tolist(), animal_order)
    summary = {}
    for animal in animals:
        animal_data = late_acc_df[late_acc_df["animal"] == animal]["late_accuracy"].dropna()
        summary[animal] = {"mean": animal_data.mean(), "sem": scipy_stats.sem(animal_data), "n": len(animal_data)}

    rng = np.random.default_rng(config["random_seed"])
    x_pos = np.arange(len(animals))
    width = 0.6

    fig, ax = plt.subplots(figsize=(3, 2))
    # ED-7: mean line +/- SEM per animal in place of the bar.
    mean_with_error(ax, x_pos, [summary[a]["mean"] for a in animals],
                    sems=[summary[a]["sem"] for a in animals],
                    colors=[animal_colors[a] for a in animals], lw=lw, width=width)

    for idx, animal in enumerate(animals):
        animal_data = late_acc_df[late_acc_df["animal"] == animal]
        if len(animal_data) > 0:
            x_jitter = idx + rng.uniform(-0.15, 0.15, size=len(animal_data))
            ax.scatter(x_jitter, animal_data["late_accuracy"], s=15, color=animal_colors[animal],
                       alpha=0.6, edgecolor="black", linewidth=0.3, zorder=5)

    ax.axhline(0.8, color="gray", linestyle="--", linewidth=lw, alpha=0.5)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(animals, rotation=45, ha="right")
    ax.set_ylabel("Late Accuracy", fontsize=fontsize + 1)
    ax.set_xlabel("Animal", fontsize=fontsize + 1)
    clean_axes(ax)
    ax.grid(axis="y", alpha=0.3, linestyle=":", linewidth=lw)
    _tick_params(ax, config)
    plt.tight_layout()

    # Source Data (ED-6)
    record(out_path, pd.DataFrame([{"animal": a, **summary[a]} for a in animals]), suffix="animal_means",
           note="one row per animal: mean late accuracy (mean line), SEM (error bar), n sessions")
    record(out_path, late_acc_df, suffix="sessions",
           note="one row per session (jittered dots); columns: session_id, animal, late_accuracy",
           columns=["session_id", "animal", "late_accuracy"])

    plt.savefig(out_path, dpi=300)
    plt.close(fig)

    return {"mean": data.mean(), "sem": scipy_stats.sem(data), "n": len(data)}


def plot_wsls(wsls_sessions, pooled_wsls, config, out_path):
    """Per-animal win-stay/lose-shift side-by-side mean lines +/- SEM with
    session points overlaid (06, In[27] / lines 1057-1129; bars replaced by
    mean lines per ED-7). Unlike Fig 2's equivalent panel, the source does not filter
    the scatter overlay here -- all sessions are shown.

    `pooled_wsls` still drives the values manifest and is untouched; the
    by-animal breakdown for the plot comes from the already-existing,
    unmodified `summarize_by_animal` in src/behavior_metrics/wsls.py.
    """
    fontsize = config["plotting"]["fontsize"]
    lw = config["plotting"]["line_width"]
    animal_colors = config["plotting"]["animal_colors"]
    animal_order = config["plotting"]["animal_order"]

    per_animal = summarize_by_animal(wsls_sessions).set_index("animal")
    animals = sort_animals(per_animal.index.tolist(), animal_order)

    rng = np.random.default_rng(config["random_seed"])
    x_pos = np.arange(len(animals))
    width = 0.35

    fig, ax = plt.subplots(figsize=(3, 2))

    # ED-7: mean line +/- SEM per animal (win-stay: opaque, lose-shift:
    # faded) in place of the side-by-side bars; session points stay overlaid.
    pair_colors = [animal_colors[a] for a in animals]
    mean_with_error(ax, x_pos - width / 2, per_animal.loc[animals, "win_stay_mean"],
                    sems=per_animal.loc[animals, "win_stay_sem"], colors=pair_colors,
                    lw=lw, width=width * 0.85, alpha=1.0)
    mean_with_error(ax, x_pos + width / 2, per_animal.loc[animals, "lose_shift_mean"],
                    sems=per_animal.loc[animals, "lose_shift_sem"], colors=pair_colors,
                    lw=lw, width=width * 0.85, alpha=0.5)
    legend_handles = [
        Line2D([0], [0], color="black", linewidth=lw * 1.8, alpha=1.0, label="Win-Stay"),
        Line2D([0], [0], color="black", linewidth=lw * 1.8, alpha=0.5, label="Lose-Shift"),
    ]

    for idx, animal in enumerate(animals):
        animal_sessions = wsls_sessions[wsls_sessions["animal"] == animal]
        if len(animal_sessions) > 0:
            x_jitter = (idx - width / 2) + rng.uniform(-0.1, 0.1, size=len(animal_sessions))
            ax.scatter(x_jitter, animal_sessions["win_stay"], s=15, color=animal_colors[animal],
                       alpha=0.6, edgecolor="black", linewidth=0.3, zorder=5)
            x_jitter = (idx + width / 2) + rng.uniform(-0.1, 0.1, size=len(animal_sessions))
            ax.scatter(x_jitter, animal_sessions["lose_shift"], s=15, color=animal_colors[animal],
                       alpha=0.4, edgecolor="black", linewidth=0.3, zorder=5)

    ax.axhline(1.0, color="red", linestyle="--", linewidth=lw, alpha=0.5)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(animals, rotation=45, ha="right")
    ax.set_ylabel("Probability", fontsize=fontsize + 1)
    ax.set_xlabel("Animal", fontsize=fontsize + 1)
    ax.set_ylim(0, 1.1)
    ax.legend(handles=legend_handles, fontsize=fontsize - 1, frameon=False, loc="lower center",
              bbox_to_anchor=(0.5, 1.0), ncol=2, handlelength=1.5, columnspacing=1.2)
    clean_axes(ax)
    ax.grid(axis="y", alpha=0.3, linestyle=":", linewidth=lw)
    _tick_params(ax, config)
    plt.tight_layout()

    # Source Data (ED-6)
    record(out_path, per_animal.loc[animals].reset_index(), suffix="animal_means",
           note="one row per animal: win-stay / lose-shift mean (mean line) and SEM (error bar) "
                "across that animal's sessions, n_sessions")
    record(out_path, wsls_sessions, suffix="sessions",
           note="one row per session (jittered dots); columns: session_id, animal, win_stay, lose_shift, "
                "n_win, n_lose",
           columns=["session_id", "animal", "win_stay", "lose_shift", "n_win", "n_lose"])

    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_switch_by_history(per_animal, overall, config, out_path):
    """P(switch) vs. reward history, one line per animal + group average
    (06, In[24] / lines 942-981)."""
    fontsize = config["plotting"]["fontsize"]
    lw = config["plotting"]["line_width"]
    animal_colors = config["plotting"]["animal_colors"]
    animal_order = config["plotting"]["animal_order"]
    history_n = config["fig3"]["history_n"]

    sorted_seqs = overall["reward_seq"].values
    fig, ax = plt.subplots(figsize=(4, 2))

    animals = sort_animals(per_animal["Animal_Name"].unique().tolist(), animal_order)
    for animal in animals:
        animal_data = per_animal[per_animal["Animal_Name"] == animal].set_index(
            "reward_seq").reindex(sorted_seqs).reset_index()
        color = animal_colors.get(animal, "#888888")
        ax.plot(range(len(sorted_seqs)), animal_data["p_switch"], "-", color=color,
                alpha=0.6, linewidth=1.5, markersize=4, label=animal)

    overall_sorted = overall.set_index("reward_seq").reindex(sorted_seqs).reset_index()
    ax.plot(range(len(sorted_seqs)), overall_sorted["p_switch"], "o-", color="black",
            linewidth=lw, markersize=2, label="Group Average", zorder=10)

    ax.set_xticks(range(len(sorted_seqs)))
    ax.set_xticklabels(sorted_seqs, rotation=45, ha="right", fontsize=fontsize - 1)
    ax.set_xlabel(f"Reward History (Last {history_n} Trials)", fontsize=fontsize + 1)
    ax.set_ylabel("P(Switch Choice)", fontsize=fontsize + 1)
    ax.set_ylim(0, 1)
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=lw, alpha=0.5)
    ax.legend(fontsize=fontsize - 1, frameon=False, bbox_to_anchor=(1.05, 1), loc="upper left")
    clean_axes(ax)
    ax.grid(axis="y", alpha=0.3, linestyle=":", linewidth=lw)
    _tick_params(ax, config)
    plt.tight_layout()

    # Source Data (ED-6)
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
