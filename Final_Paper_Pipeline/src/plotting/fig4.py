"""Panel rendering for Figure 4 (Q-learning model with choice kernel).

Restyled 2026-11-20 to reproduce the SUBMITTED Figure 4 (v11 forSUB page 4,
ForBernardo/After_Lab_review/Figures_For_Submit_BioRXiv): the source notebook's
drawing code (_source_archive/by_figure/Fig4/06_Fig3_2ABT_v2_candidate.ipynb, cells
36 (e), 38 (f), 40 (d), 42 (a), 45 (c)) plus the edits made afterwards in Illustrator
(lower-case labels, darker block shading, 9 pt type on a/c/d). Every axes is drawn at
the size measured from the submitted page (config fig4.panel_axes_in, inches) with the
type sizes measured there (config fig4.panel_fonts), so the panels drop into the
submitted layout unchanged. The previous drawings are kept at
outputs/figures/Fig4/_previous_2026-11-20_pipeline_style/.

Panel b (model-equations box) is drawn by hand in Illustrator: not rendered here.

Only the drawing changed. Every computed value, returned dict and Source Data table is
as before (fits come from src/behavior_metrics/fig4_choice_kernel.py; see its module
docstring for the Log_Odds_Left sign convention used throughout).

Content changes kept from the revision (reviewer-driven, drawn in the submitted style):
* every log-odds axis reads "log-odds (left choice)" (R1-n, R2-14), was "log-odds prediction";
* a: a representative left/right session (select_representative_lr_session) replaces the
  submitted top/bottom session, whose 'left' log-odds referred to the bottom target;
* c: kappa is labelled the choice-kernel weight (R1-M2), each parameter named under its letter;
* d: the 16 most frequent histories (LLL and RRR included, R1-k), bars = across-animal mean
  +/- SEM with each animal's mean as a dot (ED-7) instead of all codes with SEM over trials;
* e: bias and sensitivity bars carry the individual animals (R1-o).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.signal import savgol_filter

from .style import clean_axes, fixed_axes
from ..io.source_data import record
from ..features.history_encoding import sort_animals
from ..behavior_metrics.fig4_choice_kernel import (
    select_representative_lr_session, high_prob_shading_spans, sigmoid, gaussian_bump,
)

LOGODDS_LABEL = "log-odds (left choice)"


def _fonts(config, panel):
    return config["fig4"]["panel_fonts"][panel]


def _ticks(ax, config, size):
    ax.tick_params(axis="both", labelsize=size, length=config["plotting"]["tick_length"])


def _bars_with_dots(ax, x_pos, means, sems, dots, config, rng, s, bar_kw, err_capsize=3, jitter=0.15,
                    dot_alpha=0.8):
    """Submitted bar style (06, cells 36/45): bar, black SEM error bar, animal dots
    jittered over the bar. `dots`: list (one per bar) of [(value, colour), ...]."""
    lw = config["plotting"]["line_width"]
    ax.bar(x_pos, means, linewidth=lw, zorder=2, **bar_kw)
    ax.errorbar(x_pos, means, yerr=sems, fmt="none", color="black", linewidth=lw,
                capsize=err_capsize, capthick=lw, zorder=10)
    for xi, pts in zip(x_pos, dots):
        for value, color in pts:
            ax.scatter(xi + rng.uniform(-jitter, jitter), value, s=s, color=color, alpha=dot_alpha,
                       edgecolor="black", linewidth=0.5, zorder=5)


def plot_example_session(df_q, config, out_path):
    """Panel a: example session choice-outcome trace with the model's log-odds of a
    LEFT choice overlaid, shaded where the left side is the current high-probability
    choice. Drawn as the submitted panel (06, cell 42 + Illustrator): rewarded filled /
    unrewarded open dots at +/-3, log-odds line, grey block shading, one-row legend
    above the axes, the submitted trial window (config fig4.panel_a_trial_window).

    Revised (first-author decision, 2026-11-19): the Top/Bottom session made
    "log-odds (left choice)" refer to the bottom target, so the trace ran opposite to
    the choice rows. The panel now shows a representative LEFT/RIGHT session
    (fig4_choice_kernel.select_representative_lr_session: closest to the median
    per-session accuracy and model log-likelihood among left/right sessions with >=
    max(example_session_min_trials, example_session_n_trials_shown) trials). Left
    choices are the TOP row and Log_Odds_Left (= logit P(left)) is drawn, so a high
    trace = top row; shaded = left is the high-probability side.
    """
    cfg = config["fig4"]
    f = _fonts(config, "a")
    lw = config["plotting"]["line_width"]

    min_trials = max(cfg["example_session_min_trials"], cfg["example_session_n_trials_shown"])
    session_id, sel_info = select_representative_lr_session(df_q, min_trials=min_trials)
    sdf = df_q[df_q["Session_ID"] == session_id].sort_values("Trial").reset_index(drop=True)
    sdf = sdf.head(cfg["example_session_n_trials_shown"]).copy()
    sdf["Chose_Left"] = 1 - sdf["Choice_Binary"]
    sdf["High_Prob_Is_Left"] = ~sdf["High_Prob_Is_Right"].astype(bool)
    animal = sdf["Animal_Name"].iloc[0]

    t0, t1 = cfg["panel_a_trial_window"]
    wdf = sdf[(sdf["Trial"] >= t0) & (sdf["Trial"] <= t1)].copy()

    w, h = cfg["panel_axes_in"]["a"]
    fig, ax = fixed_axes(w, h, left=0.6, bottom=0.45, right=0.3, top=0.35)

    for start, end in high_prob_shading_spans(sdf):
        lo, hi = max(start - 0.5, t0), min(end + 0.5, t1)
        if hi > lo:
            ax.axvspan(lo, hi, color=cfg["panel_a_shade_color"], linewidth=0, zorder=0)

    line_color = cfg["panel_a_line_color"]
    ax.plot(wdf["Trial"], wdf["Log_Odds_Left"], "-", color=line_color, linewidth=cfg["panel_a_line_width"],
            alpha=0.8, zorder=2)

    y_row = cfg["panel_a_row_y"]
    ms = cfg["panel_a_marker_s"]
    for chose_left, y in [(1, y_row), (0, -y_row)]:
        sub = wdf[wdf["Chose_Left"] == chose_left]
        rew = sub[sub["Outcome_Binary"] == 1]
        unr = sub[sub["Outcome_Binary"] == 0]
        ax.scatter(rew["Trial"], [y] * len(rew), s=ms, color="black", edgecolor="black",
                   linewidth=0.6, zorder=5, clip_on=False)
        ax.scatter(unr["Trial"], [y] * len(unr), s=ms, color="white", edgecolor="black",
                   linewidth=0.9, zorder=5, clip_on=False)

    ax.axhline(0, color="gray", linestyle="--", linewidth=lw, alpha=0.5, zorder=1)
    ax.set_xlim(t0, t1)
    ax.set_xticks(np.arange(t0, t1 + 1, 20))
    ax.set_ylim(-4, 4)
    ax.set_yticks([-4, -2, 0, 2, 4])
    ax.set_xlabel("trial number", fontsize=f["label"], labelpad=1)
    ax.set_ylabel(LOGODDS_LABEL, fontsize=f["label"], labelpad=2)
    clean_axes(ax)
    ax.grid(axis="y", alpha=0.3, linestyle=":", linewidth=lw)
    _ticks(ax, config, f["tick"])

    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="black", markeredgecolor="black",
               markersize=5, linewidth=0, label="Rewarded"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor="black",
               markeredgewidth=0.9, markersize=5, linewidth=0, label="Unrewarded"),
        Line2D([0], [0], color=line_color, alpha=0.8, linewidth=cfg["panel_a_line_width"] * 1.6, label="Log-Odds"),
        Line2D([0], [0], color=cfg["panel_a_shade_color"], linewidth=3, label="Block Type"),
    ]
    ax.legend(handles=handles, fontsize=f["legend"], frameon=False, loc="lower right", ncol=4,
              bbox_to_anchor=(1.04, 0.99), handlelength=1.0, handletextpad=0.35, columnspacing=0.8,
              borderaxespad=0.0)

    # Source Data (ED-6): the drawn trials of the example session.
    record(out_path, wdf, suffix="trials",
           note=f"one row per drawn trial (Trial {t0}-{t1}) of the left/right example session: Chose_Left "
                "(1 = left, top row; 0 = right, bottom row), Choice_Binary (1 = right, 0 = left), Outcome_Binary "
                "(1 = rewarded filled, 0 = unrewarded open), Log_Odds_Left (model logit P(left), magenta line), "
                "High_Prob_Is_Left (True = shaded span)",
           columns=["Session_ID", "Animal_Name", "Trial", "PhysicalChoice", "Chose_Left", "Choice_Binary",
                    "Outcome_Binary", "Log_Odds_Left", "High_Prob_Is_Left"])

    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {"session_id": session_id, "animal": animal, "n_trials_shown": int(len(sdf)),
            "trials_drawn": f"Trial {t0}-{t1} ({len(wdf)} trials; the submitted panel's window) of the "
                            f"first {len(sdf)} trials",
            "choice_sides": "Left/Right (top row = left choices; trace = model log-odds of a left choice)",
            "selection_rule": (
                "among left/right sessions (every trial's PhysicalChoice is Left* for Choice_Binary 0 and "
                f"Right* for 1; the 3 Top/Bottom sessions excluded) with >= {min_trials} trials: percentile-"
                "rank per-session accuracy (fraction of choices of the current high-probability side) and "
                "per-session mean log-likelihood of the observed choices under the animal's fitted sticky "
                "Q-learning model; choose the session closest (Euclidean) to the joint median (50th, 50th "
                "percentile); ties by Session_ID"),
            "selection": {k: v for k, v in sel_info.items() if k not in ("session_id", "animal")},
            "replaces": "2022-05-18_20220518_Fiona_Reversal3.1 (Top/Bottom session; 'left' log-odds "
                        "referred to the bottom target, so the trace ran opposite to the choice rows)"}


def plot_params_bar(sticky_params_df, config, out_path):
    """Panel c: average model parameters (alpha, beta, kappa) as the submitted panel
    (06, cell 45): light-grey bars (mean) +/- SEM across animals with the individual
    animal values as dots; y label "weight". Each Greek letter carries its name
    underneath, kappa as the choice-kernel weight (R1-M2)."""
    cfg = config["fig4"]
    f = _fonts(config, "c")
    lw = config["plotting"]["line_width"]
    animal_colors = config["plotting"]["animal_colors"]
    animals = sort_animals(sticky_params_df["animal"].unique().tolist(), config["plotting"]["animal_order"])

    params = ["alpha", "beta", "kappa"]
    letters = ["α", "β", "κ"]
    names = cfg["panel_c_param_names"]
    means = [sticky_params_df[p].mean() for p in params]
    sems = [sticky_params_df[p].sem() for p in params]
    x_pos = np.arange(len(params))

    rng = np.random.default_rng(config["random_seed"])
    w, h = cfg["panel_axes_in"]["c"]
    fig, ax = fixed_axes(w, h, left=0.55, bottom=0.6, right=0.1, top=0.1)
    dots = [[(sticky_params_df.loc[sticky_params_df["animal"] == a, p].iloc[0], animal_colors.get(a, "gray"))
             for a in animals] for p in params]
    _bars_with_dots(ax, x_pos, means, sems, dots, config, rng, s=cfg["dot_s"]["c"],
                    bar_kw=dict(width=0.6, color="lightgray", alpha=0.5, edgecolor="black"))
    ax.axhline(0, color="gray", linestyle="--", linewidth=lw, alpha=0.5)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(letters, fontsize=f["tick"])
    for xi, name in zip(x_pos, names):
        ax.annotate(name, xy=(xi, 0), xycoords=("data", "axes fraction"), xytext=(0, -f["tick"] - 6),
                    textcoords="offset points", ha="center", va="top", fontsize=f["name"], linespacing=1.0)
    ax.set_ylabel("weight", fontsize=f["label"])
    ax.set_ylim(0, None)
    ax.set_yticks([0, 0.5, 1.0, 1.5])
    clean_axes(ax)
    ax.grid(axis="y", alpha=0.3, linestyle=":", linewidth=lw)
    _ticks(ax, config, f["tick"])

    # Source Data (ED-6)
    record(out_path, sticky_params_df, suffix="animal_params",
           note="one row per animal (dots): fitted alpha, beta, kappa of the sticky Q-learning model",
           columns=["animal", "alpha", "beta", "kappa"])
    record(out_path, pd.DataFrame({"parameter": params, "mean": means, "sem": sems,
                                   "n_animals": [int(sticky_params_df[p].notna().sum()) for p in params]}),
           suffix="group_means",
           note="one row per parameter: across-animal mean (bar) and SEM (error bar)")

    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def select_plotted_histories(history_summary, n_plot):
    """The `n_plot` most frequent history codes: largest pooled trial count
    `n` (all animals' trials together), ties broken by code name. Returns
    the codes as a set and a {code: frequency rank (1 = most frequent)}
    map over ALL codes in `history_summary`."""
    ranked = history_summary.sort_values(["n", "Action_Outcome_History"],
                                         ascending=[False, True]).reset_index(drop=True)
    rank = {c: i + 1 for i, c in enumerate(ranked["Action_Outcome_History"])}
    return set(ranked["Action_Outcome_History"].head(n_plot)), rank


def plot_history_logodds(history_summary, config, out_path, per_animal=None, n_plot=None):
    """Panel d: the model's log-odds of a left choice for each 3-trial
    action-outcome history code (e.g. 'RlR'), in the order of
    `history_summary` (ascending pooled mean), drawn as the submitted panel
    (06, cell 40): dark bars with black SEM caps, codes as rotated tick labels.

    With `per_animal` (one row per animal x code: Animal_Name,
    Action_Outcome_History, mean_logodds, n -- computed in the Fig4
    notebook from the same trials), the bar is the across-animal mean +/- SEM
    and each animal's mean is drawn as a dot (ED-7; the submitted bar was the
    mean +/- SEM over trials). Without it, the submitted bars (mean +/- SEM
    over trials, every code) are drawn.

    `n_plot` (first-author decision, 2026-11-19; per_animal mode only): draw
    only the `n_plot` most frequent codes (largest pooled trial count across
    animals, `select_plotted_histories`), still in ascending order of pooled
    mean log-odds; all codes of `history_summary` stay in the Source Data
    (flag column `plotted`) and in the returned summary.
    """
    cfg = config["fig4"]
    f = _fonts(config, "d")
    lw = config["plotting"]["line_width"]
    all_codes = history_summary["Action_Outcome_History"].tolist()
    w, h = cfg["panel_axes_in"]["d"]
    fig, ax = fixed_axes(w, h, left=0.55, bottom=0.45, right=0.1, top=0.1)
    bar_kw = dict(color="black", alpha=0.7, edgecolor="white", linewidth=lw, zorder=2)

    if per_animal is None:
        codes = all_codes
        x_pos = np.arange(len(codes))
        ax.bar(x_pos, history_summary["mean_logodds"], **bar_kw)
        ax.errorbar(x_pos, history_summary["mean_logodds"], yerr=history_summary["sem"],
                    fmt="none", color="black", linewidth=lw, capsize=3, capthick=lw, zorder=10)
        step = max(1, int(np.ceil(len(x_pos) / 12)))
        ax.set_xticks(x_pos[::step])
        ax.set_xticklabels(history_summary["Action_Outcome_History"].iloc[::step],
                           rotation=45, ha="right", fontsize=f["xtick"])
        animal_summary = None
    else:
        animal_colors = config["plotting"]["animal_colors"]
        animal_order = config["plotting"]["animal_order"]
        pa_all = per_animal[per_animal["Action_Outcome_History"].isin(all_codes)]
        animal_summary = (pa_all.groupby("Action_Outcome_History")["mean_logodds"]
                          .agg(["mean", "sem", "count"]).reindex(all_codes).reset_index())
        animal_summary.columns = ["Action_Outcome_History", "animal_mean", "animal_sem", "n_animals"]

        if n_plot is None:
            n_plot = len(all_codes)
        plotted, freq_rank = select_plotted_histories(history_summary, n_plot)
        codes = [c for c in all_codes if c in plotted]          # keeps ascending-mean order
        x_pos = np.arange(len(codes))
        code_x = {c: i for i, c in enumerate(codes)}
        pa = pa_all[pa_all["Action_Outcome_History"].isin(plotted)]
        summ = animal_summary.set_index("Action_Outcome_History").loc[codes].reset_index()

        ax.bar(x_pos, summ["animal_mean"], **bar_kw)
        ax.errorbar(x_pos, summ["animal_mean"], yerr=summ["animal_sem"], fmt="none", color="black",
                    linewidth=lw, capsize=2.5, capthick=lw, zorder=10)
        rng = np.random.default_rng(config["random_seed"])
        animals = sort_animals(pa["Animal_Name"].unique().tolist(), animal_order)
        for animal in animals:
            ad = pa[pa["Animal_Name"] == animal]
            x = ad["Action_Outcome_History"].map(code_x).values + rng.uniform(-0.2, 0.2, size=len(ad))
            ax.scatter(x, ad["mean_logodds"], s=cfg["dot_s"]["d"], color=animal_colors.get(animal, "gray"),
                       alpha=0.8, edgecolor="black", linewidth=0.3, zorder=5)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(codes, rotation=45, ha="right", fontsize=f["xtick"])
        ax.set_xlim(-0.7, len(codes) - 0.3)

    ax.axhline(0, color="gray", linestyle="--", linewidth=lw, alpha=0.5)
    ax.set_ylabel(LOGODDS_LABEL, fontsize=f["label"])
    ax.set_yticks([-2, -1, 0, 1, 2])
    clean_axes(ax)
    ax.grid(axis="y", alpha=0.3, linestyle=":", linewidth=lw)
    ax.tick_params(axis="y", labelsize=f["tick"], length=config["plotting"]["tick_length"])
    ax.tick_params(axis="x", labelsize=f["xtick"], length=config["plotting"]["tick_length"], pad=1)

    # Source Data (ED-6)
    if per_animal is None:
        record(out_path, history_summary.assign(x_position=x_pos),
               note="one row per 3-trial action-outcome history code (bar, in plotted order): mean log-odds "
                    "of a left choice (bar height), SEM over trials (error bar), n trials",
               columns=["x_position", "Action_Outcome_History", "mean_logodds", "sem", "n"])
    else:
        sd = history_summary.merge(animal_summary, on="Action_Outcome_History")
        sd["frequency_rank"] = sd["Action_Outcome_History"].map(freq_rank)
        sd["plotted"] = sd["Action_Outcome_History"].isin(plotted)
        sd["x_position"] = sd["Action_Outcome_History"].map(code_x)   # NaN = not plotted
        record(out_path, sd,
               note=f"one row per 3-trial action-outcome history code with >= the minimum pooled trial count "
                    f"(all {len(sd)}), in ascending order of pooled mean log-odds; plotted = True for the "
                    f"{len(codes)} most frequent codes (largest pooled trial count n across animals; "
                    f"frequency_rank 1 = most frequent), drawn at x_position. animal_mean / animal_sem / "
                    f"n_animals = across-animal mean (bar), SEM (error bar) and number of animal means; "
                    f"mean_logodds / sem / n = pooled-trial mean, SEM and trial count (the manifest values)",
               columns=["x_position", "plotted", "frequency_rank", "Action_Outcome_History", "animal_mean",
                        "animal_sem", "n_animals", "mean_logodds", "sem", "n"])
        order = {c: i for i, c in enumerate(all_codes)}
        pa_sd = pa_all.assign(plotted=pa_all["Action_Outcome_History"].isin(plotted),
                              x_position=pa_all["Action_Outcome_History"].map(code_x),
                              _o=pa_all["Action_Outcome_History"].map(order))
        record(out_path, pa_sd.sort_values(["_o", "Animal_Name"]), suffix="animals",
               note="one row per animal x history code (dots; all codes, plotted = True for the codes drawn, at "
                    "x_position): that animal's mean model log-odds of a left choice over its trials with that "
                    "history, n trials",
               columns=["Animal_Name", "Action_Outcome_History", "plotted", "x_position", "mean_logodds", "n"])

    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return animal_summary


def _curve_axes_style(ax, config, f, ylabel, clip):
    lw = config["plotting"]["line_width"]
    ax.axvline(0, color="gray", linestyle="--", linewidth=lw, alpha=0.5)
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=lw, alpha=0.5)
    ax.set_xlim(-clip, clip)
    ax.set_ylim(0, 1)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_xlabel(LOGODDS_LABEL, fontsize=f["label"])
    ax.set_ylabel(ylabel, fontsize=f["label"])
    ax.legend(fontsize=f["legend"], frameon=False, loc="upper left")
    clean_axes(ax)
    ax.grid(axis="both", alpha=0.3, linestyle=":", linewidth=lw)
    _ticks(ax, config, f["tick"])


def plot_psychometric(binned_e, fits_e, config, out_path):
    """Panel e: p(choose left) binned across the log-odds prediction for
    individual marmosets (dots), sigmoid fits (solid lines), plus the fitted
    |bias| and sensitivity parameters as bars (mean +/- SEM across animals)
    with per-animal dots -- drawn as the submitted panel (06, cell 36).

    Manuscript legend: "Probability of choosing the left choice binned
    across the log-odds prediction for individual marmosets (dots) and the
    sigmoid function fits across values (solid lines) (left). Bar plot of
    the average (bars) and individual (dots) values of the bias and
    sensitivity derived from the sigmoid fit parameters."
    """
    cfg = config["fig4"]
    f = _fonts(config, "e")
    lw = config["plotting"]["line_width"]
    animal_colors = config["plotting"]["animal_colors"]
    clip = cfg["logodds_clip"]

    (w1, h), (w2, _) = cfg["panel_axes_in"]["e"], cfg["panel_axes_in"]["e_params"]
    gap, left, bottom, right, top = cfg["panel_e_gap_in"], 0.55, 0.85, 0.1, 0.1
    W, H = left + w1 + gap + w2 + right, bottom + h + top
    fig = plt.figure(figsize=(W, H))
    ax1 = fig.add_axes([left / W, bottom / H, w1 / W, h / H])
    ax2 = fig.add_axes([(left + w1 + gap) / W, bottom / H, w2 / W, h / H])

    animals = sort_animals(binned_e["Animal_Name"].unique().tolist(), config["plotting"]["animal_order"])
    x_smooth = np.linspace(-clip, clip, 100)
    for animal in animals:
        adata = binned_e[binned_e["Animal_Name"] == animal]
        color = animal_colors.get(animal, "gray")
        ax1.scatter(adata["bin_center"], adata["mean"], color=color, s=cfg["dot_s"]["curves"], alpha=0.6,
                    edgecolor="black", linewidth=0.5, zorder=5, clip_on=False)
        fit_row = fits_e[fits_e["Animal_Name"] == animal]
        if len(fit_row) > 0:
            x0, k = fit_row["bias"].iloc[0], fit_row["sensitivity"].iloc[0]
            ax1.plot(x_smooth, sigmoid(x_smooth, x0, k), color=color, linewidth=cfg["curve_line_width"],
                     alpha=0.8, label=animal, zorder=3)
    _curve_axes_style(ax1, config, f, "p(Choose Left)", clip)

    abs_fits = fits_e.copy()
    abs_fits["bias"] = abs_fits["bias"].abs()
    param_cols = ["bias", "sensitivity"]
    param_labels = ["|bias|", "sensitivity"]
    means = [abs_fits[p].mean() for p in param_cols]
    sems = [abs_fits[p].sem() for p in param_cols]
    x_pos = np.arange(len(param_cols))

    rng = np.random.default_rng(config["random_seed"])
    dots = [[(row[p], animal_colors.get(row["Animal_Name"], "gray")) for _, row in abs_fits.iterrows()]
            for p in param_cols]
    _bars_with_dots(ax2, x_pos, means, sems, dots, config, rng, s=cfg["dot_s"]["curves"],
                    bar_kw=dict(width=0.6, color="lightgray", alpha=0.5, edgecolor="black"))
    ax2.axhline(0, color="gray", linestyle="--", linewidth=lw, alpha=0.5)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(["|bias|", r"sensitivity ($\it{k}$)"], rotation=45, fontsize=f["tick"])
    for lbl in ax2.get_xticklabels():   # italic k in Arial (resolved at savefig, rc_context below)
        lbl.get_fontproperties().set_math_fontfamily("custom")
    ax2.set_xlim(-0.5, 1.5)
    ax2.set_ylim(0, None)
    ax2.set_ylabel("parameter value", fontsize=f["label"], labelpad=2)
    clean_axes(ax2)
    ax2.grid(axis="y", alpha=0.3, linestyle=":", linewidth=lw)
    _ticks(ax2, config, f["tick"])

    # Source Data (ED-6)
    record(out_path, binned_e, suffix="binned",
           note="left panel, one row per animal x log-odds bin (dots): bin_center, mean = p(choose left), "
                "sem, n trials",
           columns=["Animal_Name", "bin_center", "mean", "sem", "n"])
    record(out_path, fits_e.assign(abs_bias=fits_e["bias"].abs()), suffix="fit_params",
           note="one row per animal: sigmoid fit parameters (bias = x0, sensitivity = k) drawn as the "
                "solid curves (left) and as dots of |bias| and sensitivity (right); n_bins fitted",
           columns=["Animal_Name", "bias", "abs_bias", "sensitivity", "n_bins"])
    record(out_path, pd.DataFrame({"parameter": param_labels, "mean": means, "sem": sems,
                                   "n_animals": [int(abs_fits[p].notna().sum()) for p in param_cols]}),
           suffix="param_means",
           note="right panel, one row per parameter: across-animal mean (bar) and SEM (error bar)")

    with plt.rc_context({"mathtext.fontset": "custom", "mathtext.it": "Arial:italic", "mathtext.rm": "Arial"}):
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _savgol_curve(y, window, polyorder):
    """The submitted panel's line (06, cell 38): Savitzky-Golay smoothing of the
    binned points, window min(window, n) made odd, as that cell computed it."""
    n = len(y)
    wl = min(window, n - 1 if n % 2 == 0 else n)
    return savgol_filter(np.asarray(y, dtype=float), window_length=wl, polyorder=polyorder)


def plot_switch_curve(binned_f, fits_f, config, out_path, binned_model=None):
    """Panel f: p(switch) binned across the log-odds prediction for individual
    marmosets (dots) with one line per animal, drawn as the submitted panel.

    The submitted lines were NOT curve fits: the source cell (06, cell 38) drew a
    Savitzky-Golay smoothing (window 5, order 2) of each animal's binned points.
    config fig4.panel_f_line selects the line: "savgol" (submitted, default) or
    "gaussian_bump" (the Gaussian-bump fit of fig4_choice_kernel, which is fitted
    and reported in the values manifest either way; see gaussian_bump's docstring).

    binned_model (added 26 Nov 2026): the fitted model's predicted p(switch)
    (fig4_choice_kernel.model_switch_probability), binned per animal like the
    dots. Drawn as one black dashed line, the mean across animals in each bin
    held by at least fig4.panel_f_model_line_min_animals animals.
    """
    cfg = config["fig4"]
    f = _fonts(config, "f")
    animal_colors = config["plotting"]["animal_colors"]
    clip = cfg["logodds_clip"]
    mode = cfg["panel_f_line"]
    window, polyorder = cfg["panel_f_savgol"]

    w, h = cfg["panel_axes_in"]["f"]
    fig, ax = fixed_axes(w, h, left=0.55, bottom=0.5, right=0.1, top=0.1)
    animals = sort_animals(binned_f["Animal_Name"].unique().tolist(), config["plotting"]["animal_order"])
    x_smooth = np.linspace(-clip, clip, 100)
    smoothed_rows = []
    for animal in animals:
        adata = binned_f[binned_f["Animal_Name"] == animal].sort_values("bin_center")
        color = animal_colors.get(animal, "gray")
        ax.scatter(adata["bin_center"], adata["mean"], color=color, s=cfg["dot_s"]["curves"], alpha=0.6,
                   edgecolor="black", linewidth=0.5, zorder=5, clip_on=False)
        if mode == "savgol":
            if len(adata) >= window:
                ys = _savgol_curve(adata["mean"], window, polyorder)
                ax.plot(adata["bin_center"], ys, color=color, linewidth=cfg["curve_line_width"], alpha=0.8,
                        label=animal, zorder=3)
                smoothed_rows.append(pd.DataFrame({"Animal_Name": animal, "bin_center": adata["bin_center"].values,
                                                   "mean": adata["mean"].values, "smoothed": ys}))
        else:
            fit_row = fits_f[fits_f["Animal_Name"] == animal]
            if len(fit_row) > 0:
                x0, sigma, amp, base = (fit_row["peak_center"].iloc[0], fit_row["width"].iloc[0],
                                        fit_row["amplitude"].iloc[0], fit_row["baseline"].iloc[0])
                ax.plot(x_smooth, gaussian_bump(x_smooth, x0, sigma, amp, base), color=color,
                        linewidth=cfg["curve_line_width"], alpha=0.8, label=animal, zorder=3)
    model_line = None
    if binned_model is not None:
        model_line = (binned_model.groupby("bin_center")["mean"].agg(["mean", "sem", "count"]).reset_index()
                      .rename(columns={"count": "n_animals"}))
        model_line = model_line[model_line["n_animals"] >= cfg["panel_f_model_line_min_animals"]]
        ax.plot(model_line["bin_center"], model_line["mean"], color="black", linewidth=1.2,
                linestyle=(0, (3, 2)), zorder=6, label="_nolegend_")
    _curve_axes_style(ax, config, f, "p(switch)", clip)
    if model_line is not None:   # own key, upper right, clear of the animal key and the data
        ax.add_artist(ax.get_legend())
        ax.legend(handles=[Line2D([0], [0], color="black", linewidth=1.2, linestyle=(0, (3, 2)),
                                  label="Q-learning model")],
                  fontsize=f["legend"], frameon=False, loc="upper right", handlelength=2.2)

    # Source Data (ED-6)
    record(out_path, binned_f, suffix="binned",
           note="one row per animal x log-odds bin (dots): bin_center, mean = p(switch), sem, n trials",
           columns=["Animal_Name", "bin_center", "mean", "sem", "n"])
    drawn = "drawn as the solid curves" if mode != "savgol" else "fitted, not drawn (values manifest)"
    record(out_path, fits_f, suffix="fit_params",
           note="one row per animal: Gaussian-bump fit parameters (peak_center, width, amplitude, "
                f"baseline), {drawn}; n_bins fitted",
           columns=["Animal_Name", "peak_center", "width", "amplitude", "baseline", "n_bins"])
    if smoothed_rows:
        record(out_path, pd.concat(smoothed_rows, ignore_index=True), suffix="lines",
               note=f"one row per animal x log-odds bin: the solid line = Savitzky-Golay smoothing (window "
                    f"{window}, polynomial order {polyorder}) of that animal's binned p(switch), as in the "
                    f"submitted panel's source code",
               columns=["Animal_Name", "bin_center", "mean", "smoothed"])
    if model_line is not None:
        record(out_path, binned_model, suffix="model_binned",
               note="one row per animal x log-odds bin: mean = the fitted Q-learning model's predicted p(switch) "
                    "(probability of choosing the side opposite the previous choice), same bins and trials as the dots",
               columns=["Animal_Name", "bin_center", "mean", "sem", "n"])
        record(out_path, model_line, suffix="model_line",
               note="the black dashed line: mean (and s.e.m.) across animals of the model's binned p(switch), "
                    f"bins held by at least {cfg['panel_f_model_line_min_animals']} animals",
               columns=["bin_center", "mean", "sem", "n_animals"])

    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
