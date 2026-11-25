"""Panel rendering for Supplementary Figure 2 (4-model Q-learning
comparison: Q-learning / + choice kernel / + forgetting / + adaptive
forgetting; the choice-kernel model was called "sticky" at submission and
keeps the internal key "sticky").

Restyled 2026-11-24 to reproduce the SUBMITTED Supplementary Figure 2 (v11
forSUB page 10, ForBernardo/After_Lab_review/Figures_For_Submit_BioRXiv): the
source notebook's drawing (01_Reversal_80_20_model.ipynb: bandit_models'
plot_by_block_position / plot_scatter for a-d, the "Model_Comparison_Final"
cell for e) plus the edits made afterwards in Illustrator (bold title with an
italic "Parameters: ..." line, lower-case labels, p(switch) with
marmoset/model subscripts, legend inside the p(high prob) axes). Every axes
is drawn at the size measured from the submitted page (config
suppfig2.panel_axes_in, inches, 8 pt type), so the panels drop into the
submitted layout unchanged.

Only the drawing changed. Every computed value and Source Data table is the
same as in the previous version of this module (SVGs kept at
outputs/figures/SuppFig2/_previous_2026-11-24_pipeline_style/).

Changes kept from the revision (reviewer/editor-driven, not style):
* model names (R1-M2: "choice kernel" for "sticky"), in the submitted title
  typography; panel e x labels use the same cumulative "+" naming.
* a-d: the scatter dots are the pipeline's held-out test sessions.
* e: per-animal values (n = 5, the unit of analysis) drawn as dots over the
  submitted bars (bars = across-animal mean +/- SEM).

Layout of a-d (as submitted): top-left = mean p(high prob) aligned to the
block reversal (marmoset grey vs. model in that model's colour, +/-SEM
shading); bottom-left = same for p(switch); right = session-level scatter of
model-predicted vs. observed p(switch), unity line, mean fitted parameters.
Panel e = 5 bar charts (test NLL, r(p(high prob)), r(p(switch)), trial-by-trial
r(switch), composite score), one bar per model.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.ticker import FixedLocator

from ..io.source_data import record
from ..behavior_metrics.rl_model_comparison import MODEL_NAMES


# Display names for the four models, matching the Supplementary Figure 2
# legend and Methods ("Q-learning with a choice kernel", R1-M2), in place of
# rl_model_comparison.MODEL_LABELS ("Pure QL", "w/Sticky", ...), which stay
# as the analysis-side labels printed by the notebook. MODEL_TITLES: panel
# a-d titles; MODEL_TICK_LABELS: panel e x-axis (each model adds to the one
# before it, as the submitted "w/..." labels did).
MODEL_TITLES = {
    "pure": "Q-learning",
    "sticky": "Q-learning + choice kernel",
    "forgetting": "Q-learning + choice kernel + forgetting",
    "adaptive_forgetting": "Q-learning + choice kernel + adaptive forgetting",
}
MODEL_TICK_LABELS = {
    "pure": "Q-learning",
    "sticky": "+ choice kernel",
    "forgetting": "+ forgetting",
    "adaptive_forgetting": "+ adaptive forgetting",
}
# The submitted italic parameter line under each title.
PARAM_LINES = {
    "pure": "Parameters: alpha, beta",
    "sticky": "Parameters: alpha, beta, kappa",
    "forgetting": "Parameters: alpha, beta, kappa, tau",
    "adaptive_forgetting": r"Parameters: alpha, beta, kappa, tau$_{max}$, decay",
}

# Arial for the subscripts (p(switch)_marmoset, tau_max), as on the submitted page.
_MATH_RC = {"mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold", "mathtext.default": "regular"}


def _s(config):
    return config["suppfig2"]


def _ticks(ax, config, length):
    ax.tick_params(axis="both", labelsize=config["plotting"]["fontsize"], length=length,
                   width=config["plotting"]["line_width"])


def _despine(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _param_annotation(model, param_row):
    labels = {"alpha": "α", "beta": "β", "kappa": "κ",
              "tau": "τ", "tau_max": r"τ$_{max}$", "decay": "decay"}
    order = {
        "pure": ["alpha", "beta"],
        "sticky": ["alpha", "beta", "kappa"],
        "forgetting": ["alpha", "beta", "kappa", "tau"],
        "adaptive_forgetting": ["alpha", "beta", "kappa", "tau_max", "decay"],
    }[model]
    fmt = {"decay": "{:.1f}"}
    return "\n".join(f"{labels[p]}={fmt.get(p, '{:.2f}').format(param_row[p])}" for p in order)


def _curve(ax, pos, mean, sem, color, lw, alpha_line, label=None):
    ax.plot(pos, mean, color=color, linewidth=lw, alpha=alpha_line, label=label, zorder=3)
    ax.fill_between(pos, mean - sem, mean + sem, color=color, alpha=0.25, linewidth=0, zorder=2)


def plot_model_panel(curves, scatter_df, mean_params, model, config, out_path):
    """One panel (a/b/c/d) as submitted: p(high prob) above p(switch) on the
    left, p(switch) model-vs-marmoset scatter on the right, bold title with the
    italic parameter line above."""
    p = config["plotting"]
    s = _s(config)
    fs = p["fontsize"]
    lw_ax = p["line_width"]
    sty = s["submitted_panel_style"][model]
    color = s["submitted_model_colors"][model]
    curve_color = s.get("submitted_curve_colors", {}).get(model, color)
    marm = s["marmoset_grey"]
    sz = s["panel_axes_in"]
    cw, ch = sz["curve"]
    gap_v, gap_h = sz["curve_gap"], sz["scatter_gap"]
    sw, sh = sz["scatter"]
    tick_len = s["tick_length_ad"]

    L, B, R, T = 0.45, 0.42, 0.05, 0.36
    W, H = L + cw + gap_h + sw + R, B + 2 * ch + gap_v + T

    with plt.rc_context(_MATH_RC):
        fig = plt.figure(figsize=(W, H))
        ax_top = fig.add_axes([L / W, (B + ch + gap_v) / H, cw / W, ch / H])
        ax_bottom = fig.add_axes([L / W, B / H, cw / W, ch / H])
        ax_sc = fig.add_axes([(L + cw + gap_h) / W, B / H, sw / W, sh / H])

        pos = curves["position"].values
        lw = s["curve_lw"]
        xlim = (-s["block_position_pre"], s["block_position_post"] + 1)   # axis to +20 as submitted; data end at +19

        # p(high prob): dotted reversal line runs to 1.05 as in the source
        # (vlines ymin=0, ymax=1.05) and as printed (unclipped)
        ax = ax_top
        ax.vlines(0, 0, 1.05, linestyles="dotted", colors="black", linewidth=s["reversal_lw"],
                  clip_on=False, zorder=4)
        _curve(ax, pos, curves["phigh_marmoset_mean"], curves["phigh_marmoset_sem"], marm, lw, 0.8,
               label="marmoset")
        _curve(ax, pos, curves["phigh_model_mean"], curves["phigh_model_sem"], curve_color, lw, 1.0,
               label="model")
        ax.set_xlim(*xlim)
        ax.set_ylim(0, 1)
        ax.set_yticks([0, 0.5, 1.0])
        ax.set_xticks([-10, 0, 10, 20])
        ax.set_xticklabels([])
        ax.set_ylabel("p(high prob)", fontsize=fs, labelpad=3)
        leg = ax.legend(fontsize=fs, frameon=False, loc="lower left", bbox_to_anchor=s["legend_anchor"],
                        borderaxespad=0, borderpad=0, handlelength=s["legend_handlelength"],
                        handletextpad=0.5, labelspacing=0.05)
        for h in leg.get_lines():
            h.set_linewidth(sty["legend_lw"])
            h.set_alpha(1.0)

        # p(switch)
        ax = ax_bottom
        pmax = float(np.nanmax([curves["pswitch_marmoset_mean"].max(), curves["pswitch_model_mean"].max()]))
        ytop = pmax + 0.05   # source: ylim(0, max(pswitch) + 0.05)
        ax.vlines(0, 0, ytop, linestyles="dotted", colors="black", linewidth=s["reversal_lw"], zorder=4)
        _curve(ax, pos, curves["pswitch_marmoset_mean"], curves["pswitch_marmoset_sem"], marm, lw, 0.8)
        _curve(ax, pos, curves["pswitch_model_mean"], curves["pswitch_model_sem"], curve_color, lw, 1.0)
        ax.set_xlim(*xlim)
        ax.set_ylim(0, ytop)
        ax.set_yticks(np.round(np.arange(0, ytop + 1e-9, 0.1), 1))
        ax.set_xticks([-10, 0, 10, 20])
        ax.set_xticklabels(["−10", "0", "10", "20"])
        ax.set_xlabel("block position", fontsize=fs, labelpad=1)
        ax.set_ylabel("p(switch)", fontsize=fs, labelpad=3)

        # scatter: one dot per held-out test session
        ax = ax_sc
        lim = (-0.05, 1.05)
        ax.plot([0, 1], [0, 1], linestyle=sty["unity"], color="black", linewidth=sty["unity_lw"],
                alpha=0.85, zorder=1)
        ax.scatter(scatter_df["observed"], scatter_df["predicted"], s=sty["dot_size"],
                   facecolor=to_rgba(color, 0.6), edgecolor="black", linewidth=sty["dot_edge_lw"], zorder=3)
        ax.set_xlim(*lim)
        ax.set_ylim(*lim)
        ax.set_xticks([0, 0.5, 1.0])
        ax.set_yticks([0, 0.5, 1.0])
        ax.set_xlabel("p(switch)$_{marmoset}$", fontsize=fs)
        ax.set_ylabel("p(switch)$_{model}$", fontsize=fs)
        ax.text(0.05, 1.025, _param_annotation(model, mean_params), transform=ax.transAxes,
                fontsize=fs, va="top", ha="left", linespacing=1.15)

        for a in (ax_top, ax_bottom, ax_sc):
            _despine(a)
            _ticks(a, config, tick_len)

        # title + italic parameter line, centred over the panel (y label to scatter edge);
        # 0.018 in higher than measured so the reversal line (to 1.05) clears the text
        xc = (L - 0.34 + L + cw + gap_h + sw) / 2 / W
        top_in = B + 2 * ch + gap_v
        fig.text(xc, (top_in + 0.195) / H, MODEL_TITLES[model], fontsize=s["title_fontsize"],
                 fontweight="bold", ha="center", va="baseline")
        fig.text(xc, (top_in + 0.065) / H, PARAM_LINES[model], fontsize=fs, style="italic",
                 ha="center", va="baseline")

        # Source Data (ED-6)
        record(out_path, curves, suffix="curves",
               note="left panels, one row per block position: marmoset and model mean p(high prob) / "
                    "p(switch) (lines) with across-animal SEM (shading)",
               columns=["position", "phigh_marmoset_mean", "phigh_marmoset_sem", "phigh_model_mean",
                        "phigh_model_sem", "pswitch_marmoset_mean", "pswitch_marmoset_sem",
                        "pswitch_model_mean", "pswitch_model_sem"])
        record(out_path, scatter_df, suffix="scatter_sessions",
               note="right panel, one row per held-out test session (dot): observed vs. model-predicted p(switch)",
               columns=["Session_ID", "observed", "predicted"])
        record(out_path, pd.DataFrame([{"model": model, **{k: float(v) for k, v in mean_params.items()}}]),
               suffix="mean_params",
               note="one row: mean fitted parameters across animals (annotation in the right panel)")

        plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(comparison_table, config, out_path):
    """Panel e as submitted: 5 small bar charts (test NLL, r(p(high prob)),
    r(p(switch)), trial-by-trial r(switch), composite score), one bar per model
    (submitted colours, alpha 0.8, black edge; across-animal mean +/- SEM), with
    the per-animal values (n = 5, the unit of analysis) as dots in each
    animal's colour, as on the other bar panels of the paper.
    """
    p = config["plotting"]
    s = _s(config)
    fs = p["fontsize"]
    lw = p["line_width"]
    animal_colors = p["animal_colors"]
    rng = np.random.default_rng(config["random_seed"])
    colors = [s["submitted_model_colors"][m] for m in MODEL_NAMES]

    # (column, y label as submitted, submitted y ticks (None = automatic), labelled-tick step)
    metrics = [
        ("test_nll", "test NLL", None, 0.1),
        ("r_phigh", "r(p(high prob))", (0, 1.0), 0.2),
        ("r_pswitch", "r(p(switch))", (0, 0.8), 0.2),
        ("r_switch_trial", "r(switch, trial-by-trial)", (0, 0.5), 0.1),
        ("composite", "composite score", (0, 1.0), 0.2),
    ]
    ew, eh = s["panel_axes_in"]["e"]
    pitch = s["panel_axes_in"]["e_pitch"]
    L, B, R, T = 0.45, 0.75, 0.3, 0.08
    W, H = L + pitch * (len(metrics) - 1) + ew + R, B + eh + T
    fig = plt.figure(figsize=(W, H))

    summary_rows = []
    x = np.arange(len(MODEL_NAMES))
    for k, (col, label, yt, step) in enumerate(metrics):
        ax = fig.add_axes([(L + k * pitch) / W, B / H, ew / W, eh / H])
        means = [comparison_table.loc[comparison_table["model"] == m, col].mean() for m in MODEL_NAMES]
        sems = [comparison_table.loc[comparison_table["model"] == m, col].sem() for m in MODEL_NAMES]
        ax.bar(x, means, 0.8, color=colors, alpha=0.8, edgecolor="black", linewidth=lw, zorder=2)
        ax.errorbar(x, means, yerr=sems, fmt="none", ecolor="black", elinewidth=lw * 1.5,
                    capsize=2.5, capthick=lw * 1.5, zorder=10)
        for i, m in enumerate(MODEL_NAMES):
            rows = comparison_table[comparison_table["model"] == m]
            ax.scatter(i + rng.uniform(-0.1, 0.1, size=len(rows)), rows[col].values, s=15,
                       color=[animal_colors.get(a, "gray") for a in rows["animal"]],
                       edgecolor="black", linewidth=0.3, alpha=0.6, zorder=5)
            summary_rows.append({"metric": col, "model": m, "mean": means[i], "sem": sems[i],
                                 "n_animals": int(rows[col].notna().sum())})
        vmax = float(comparison_table[col].max())
        if yt is None:   # source: automatic limits (bottom 0 for bars)
            top = max(vmax, max(np.add(means, sems))) * 1.05
            ylo, yhi, tick_top = 0, top, np.floor(top / step + 1e-9) * step
        else:            # submitted limits, raised only if a dot would be cut off
            ylo, yhi = yt[0], max(yt[1], vmax * 1.04)
            tick_top = yt[1]
        ax.set_ylim(ylo, yhi)
        ticks = np.round(np.arange(0, tick_top + 1e-9, step), 2)
        if col == "r_pswitch":   # submitted: ticks every 0.1, labelled every 0.2
            minor = np.round(np.arange(0.1, tick_top, 0.2), 2)
            ax.yaxis.set_minor_locator(FixedLocator(minor))
            ax.tick_params(axis="y", which="minor", length=s["tick_length_e"], width=lw)
            ax.grid(axis="y", which="minor", alpha=0.3, linewidth=lw)
        ax.set_yticks(ticks)
        ax.set_yticklabels([f"{t:.1f}" for t in ticks])
        ax.grid(axis="y", which="major", alpha=0.3, linewidth=lw)
        ax.set_axisbelow(True)
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_TICK_LABELS[m] for m in MODEL_NAMES], rotation=45, ha="right",
                           fontsize=fs)
        ax.set_ylabel(label, fontsize=fs, labelpad=2)
        _despine(ax)
        _ticks(ax, config, s["tick_length_e"])

    # Source Data (ED-6)
    record(out_path, comparison_table, suffix="animal_values",
           note="one row per animal x model (dots): per-animal test NLL, r(p high), r(p switch), "
                "trial-by-trial r(switch), nll_score and composite score",
           columns=["animal", "model", "test_nll", "r_phigh", "r_pswitch", "r_switch_trial",
                    "nll_score", "composite"])
    record(out_path, pd.DataFrame(summary_rows), suffix="model_means",
           note="one row per metric x model: across-animal mean (bar) and SEM (error bar), n animals")

    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
