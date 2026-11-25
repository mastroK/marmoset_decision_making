"""RA10 plots: state persistence and the Q-value split against null pipelines."""
import numpy as np
import matplotlib.pyplot as plt

from .style import clean_axes, jitter, mean_with_error

NULL_STYLE = {"shuffle": ("#bdbdbd", "within-session shuffle"), "sticky": ("#8c8c8c", "Q-learning agent (fixed)"),
              "history": ("#4d4d4d", "history agent (frozen)")}


def plot_real_vs_nulls(real_long, null_summaries, value_col, states, colors, ylabel, title, out, ref=None, seed=0,
                       figsize=(3.4, 2.2)):
    """Per state: each null's across-animal mean (95% range over simulated data
    sets) as a grey bar, the animals' values as points and their mean +- SEM."""
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(figsize=figsize)
    nulls = [k for k in NULL_STYLE if k in null_summaries]
    off = np.linspace(-0.3, 0.05, len(nulls))
    for i, s in enumerate(states):
        for o, k in zip(off, nulls):
            row = null_summaries[k].set_index("state").loc[s]
            c, lab = NULL_STYLE[k]
            ax.plot([i + o, i + o], [row["null_lo95"], row["null_hi95"]], color=c, lw=3, solid_capstyle="butt",
                    label=lab if i == 0 else None)
            ax.plot(i + o, row["null_mean"], "o", color="white", mec=c, ms=2.5, mew=0.8)
        v = real_long.loc[real_long["state"] == s, value_col].dropna().to_numpy()
        ax.scatter(i + 0.25 + jitter(rng, len(v), 0.05), v, s=7, color=colors[s], alpha=0.7, lw=0, zorder=5)
        mean_with_error(ax, [i + 0.25], [v.mean()], [v.std(ddof=1) / np.sqrt(len(v))], colors=colors[s], width=0.18)
    if ref is not None:
        ax.axhline(ref, color="k", lw=0.5, ls=":")
    ax.set_xticks(range(len(states))); ax.set_xticklabels(states)
    ax.set_ylabel(ylabel); ax.set_title(title, fontsize=7)
    ax.legend(frameon=False, fontsize=5.5, loc="best")
    clean_axes(ax); fig.tight_layout(); fig.savefig(out); plt.close(fig)
    return out


def plot_psychometric(curve, states, colors, out, figsize=(2.3, 2.1)):
    """P(right) against Q_right - Q_left by previous-window state: mean +- SEM
    across animals per bin (bins with data from every animal)."""
    fig, ax = plt.subplots(figsize=figsize)
    n_an = curve["Animal_Name"].nunique()
    for s in states:
        c = curve[curve["state"] == s]
        g = c.groupby("qbin").agg(q=("q_mean", "mean"), m=("p_right", "mean"), se=("p_right", "sem"), n=("p_right", "size"))
        g = g[g["n"] == n_an]
        ax.errorbar(g["q"], g["m"], yerr=g["se"], color=colors[s], marker="o", ms=2.5, lw=0.9, capsize=0, label=s)
    ax.axhline(0.5, color="k", lw=0.4, ls=":"); ax.axvline(0, color="k", lw=0.4, ls=":")
    ax.set_xlabel(r"$Q_{right} - Q_{left}$"); ax.set_ylabel("P(right)"); ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=5.5, loc="upper left")
    clean_axes(ax); fig.tight_layout(); fig.savefig(out); plt.close(fig)
    return out


def plot_gap(real_gap, null_gap_by_kind, out, figsize=(1.9, 2.1), seed=0):
    """Exploitation minus Exploration slope: animals vs each null's 95% range."""
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(figsize=figsize)
    kinds = [k for k in NULL_STYLE if k in null_gap_by_kind and k != "shuffle"]
    for i, k in enumerate(kinds):
        v = null_gap_by_kind[k]
        c, lab = NULL_STYLE[k]
        lo, hi = np.nanpercentile(v, [2.5, 97.5])
        ax.plot([i, i], [lo, hi], color=c, lw=3, solid_capstyle="butt")
        ax.plot(i, np.nanmean(v), "o", color="white", mec=c, ms=2.5, mew=0.8)
    x = len(kinds)
    ax.scatter(x + jitter(rng, len(real_gap), 0.06), real_gap, s=7, color="k", alpha=0.7, lw=0, zorder=5)
    mean_with_error(ax, [x], [np.mean(real_gap)], [np.std(real_gap, ddof=1) / np.sqrt(len(real_gap))], colors="k", width=0.3)
    ax.axhline(0, color="k", lw=0.4, ls=":")
    ax.set_xticks(range(x + 1)); ax.set_xticklabels([k for k in kinds] + ["animals"], rotation=30, ha="right")
    ax.set_ylabel("slope gap\n(Exploitation - Exploration)")
    clean_axes(ax); fig.tight_layout(); fig.savefig(out); plt.close(fig)
    return out


# ------------------------------------------------ new Figure 6 e and h (mock-up blocks, 2026-11-20)
# Drawn from the values this notebook writes to RA10.json (no new computation) in the house style of the new
# Figure 6 (helpers in fig6_kmeans.py). Only the within-session shuffle and the frozen strategy (the "history"
# null: each animal's 5-lag history model replayed on its own sessions) are drawn; the Q-learning agent stays
# in RA10a / RA10e. RA10a_*.svg and RA10e_*.svg are not changed.
import pandas as pd
from matplotlib.lines import Line2D
import matplotlib.patches as mpatches
from .style import abbrev, NULL_GREY
from .fig6_kmeans import (block_figure, save_block, bars_with_dots, strategy_band, strategy_handle, bracket,
                          _state_xticks, LEGEND_FS, SMALL_FS, FONTSIZE)
from ..io.source_data import record

SHUFFLE_EDGE = "#8c8c8c"


def _group(cmp, kind, state):
    return cmp[kind][state]["mean_across_animals"]


def _summary_rows(cmp, kinds, states):
    return pd.DataFrame([{"null": k, "state": s, **{c: _group(cmp, k, s)[c] for c in
                          ["real", "agent_mean", "agent_lo95", "agent_hi95", "n_sims_valid", "p_empirical"]}}
                         for k in kinds for s in states]).rename(columns={"real": "animals_mean", "agent_mean": "null_mean",
                                                                         "agent_lo95": "null_lo95", "agent_hi95": "null_hi95"})


def plot_fig6_persistence(real_long, cmp, states, state_colors, animals, config, out, block=(2.6, 1.9), seed=0):
    """New Fig 6e. K-means dwell relative to independent labels at matched occupancy, per state: animals
    (bar = mean, black SEM, dots = animals) vs the frozen strategy (grey 95% band, open diamond = mean) and the
    within-session shuffle (open band, open circle). `cmp[kind][state]["mean_across_animals"]` from
    RA10.json persistence.kmeans_dwell_vs_independent; stars = its p_empirical (animals' mean vs the null's
    distribution of across-animal means)."""
    rng = np.random.default_rng(seed)
    ac = config["plotting"]["animal_colors"]
    fig, (ax,) = block_figure(block, [(0.50, 0.30, 2.15, 1.52)])
    d = 0.27
    x = np.arange(len(states))
    vals = [real_long[real_long["state"] == s].set_index("Animal_Name").reindex(animals)["dwell_vs_independent"].to_numpy()
            for s in states]
    bars_with_dots(ax, x + d, vals, [state_colors[s] for s in states], [[ac[a] for a in animals]] * len(states), rng,
                   jit=0.06, width=0.22, s=9)
    for i, s in enumerate(states):
        sh, fr = _group(cmp, "shuffle", s), _group(cmp, "history", s)
        ax.add_patch(mpatches.Rectangle((i - d - 0.09, sh["agent_lo95"]), 0.18, sh["agent_hi95"] - sh["agent_lo95"],
                                        facecolor="white", edgecolor=SHUFFLE_EDGE, linewidth=0.6, zorder=2))
        ax.scatter([i - d], [sh["agent_mean"]], marker="o", s=10, facecolor="white", edgecolor=SHUFFLE_EDGE,
                   linewidths=0.8, zorder=3)
        strategy_band(ax, i, fr["agent_lo95"], fr["agent_hi95"], fr["agent_mean"], width=0.18, ms=11)
        top = max(np.nanmax(vals[i]), fr["agent_hi95"])
        bracket(ax, i, i + d, top + 0.15, fr["p_empirical"], h=0.1)
        bracket(ax, i - d, i + d, top + 0.75, sh["p_empirical"], h=0.1)
    ax.axhline(1.0, color="black", lw=0.5, ls=":", zorder=0)
    ax.set_xlim(-0.55, len(states) - 0.45)
    ax.set_ylim(0, 5.5); ax.set_yticks([0, 1, 2, 3, 4, 5])
    ax.set_xticks(x); ax.set_xticklabels(states, fontsize=FONTSIZE)
    ax.set_ylabel("dwell time\n(× independent labels)", fontsize=FONTSIZE, labelpad=2)
    hp, hd, lab = strategy_handle("frozen strategy")
    sh_h = (mpatches.Patch(facecolor="white", edgecolor=SHUFFLE_EDGE, linewidth=0.6),
            Line2D([0], [0], marker="o", ls="", ms=3, mfc="white", mec=SHUFFLE_EDGE, mew=0.8))
    ax.legend(handles=[(hp, hd), sh_h], labels=[lab, "within-session shuffle"], frameon=False, fontsize=SMALL_FS,
              ncol=2, loc="lower left", bbox_to_anchor=(-0.02, 1.0), handletextpad=0.4, borderaxespad=0,
              handlelength=1.0, columnspacing=1.0)
    ax.spines[["top", "right"]].set_visible(False); ax.tick_params(labelsize=FONTSIZE)
    record(out, real_long[real_long["state"].isin(states)], suffix="animals",
           note="dots: per animal and state, K-means dwell / dwell of independent labels at the same occupancy "
                "(dwell_vs_independent); bar = mean, error bar = SEM across animals")
    record(out, _summary_rows(cmp, ["history", "shuffle"], states), suffix="nulls",
           note="per null and state: animals' across-animal mean, the null's mean (marker) and 2.5-97.5 percentiles "
                "(band) of the across-animal mean over 100 simulated data sets, and p_empirical (stars); history = "
                "frozen strategy, shuffle = within-session shuffle (RA10.json persistence.kmeans_dwell_vs_independent)")
    save_block(fig, out)
    return out


def plot_fig6_slopes(real_long, cmp, states, state_colors, animals, config, out, block=(2.3, 1.9), seed=0):
    """New Fig 6h. Logistic slope of choosing right on Q_right - Q_left per previous-window state: animals
    (bar = mean, black SEM, dots) vs the frozen strategy (grey 95% band, open diamond). `cmp` =
    RA10.json validation_q_split.slopes_vs_null; stars = mean_across_animals p_empirical."""
    rng = np.random.default_rng(seed)
    ac = config["plotting"]["animal_colors"]
    fig, (ax,) = block_figure(block, [(0.42, 0.62, 2.0, 1.12)])
    d = 0.18
    x = np.arange(len(states))
    vals = [real_long[real_long["state"] == s].set_index("Animal_Name").reindex(animals)["slope"].to_numpy() for s in states]
    bars_with_dots(ax, x + d, vals, [state_colors[s] for s in states], [[ac[a] for a in animals]] * len(states), rng,
                   jit=0.06, width=0.3, s=9)
    for i, s in enumerate(states):
        fr = _group(cmp, "history", s)
        strategy_band(ax, i - d, fr["agent_lo95"], fr["agent_hi95"], fr["agent_mean"], width=0.26, ms=11)
        top = max(np.nanmax(vals[i]), fr["agent_hi95"])
        bracket(ax, i - d, i + d, top + 0.12, fr["p_empirical"], h=0.08)
    ax.set_xlim(-0.55, len(states) - 0.45)
    ax.set_ylim(0, 4); ax.set_yticks([0, 1, 2, 3, 4])
    _state_xticks(ax, x, states)
    ax.set_ylabel("slope on Q difference", fontsize=FONTSIZE, labelpad=2)
    hp, hd, lab = strategy_handle()
    ax.legend(handles=[(hp, hd)], labels=[lab], frameon=False, fontsize=SMALL_FS, loc="lower left",
              bbox_to_anchor=(0.0, 1.0), handletextpad=0.4, borderaxespad=0, handlelength=1.0)
    ax.spines[["top", "right"]].set_visible(False); ax.tick_params(labelsize=FONTSIZE)
    record(out, real_long[real_long["state"].isin(states)], suffix="animals",
           note="dots: per animal and previous-window K-means state, logistic slope of choosing right on "
                "Q_right - Q_left (intercept included, Q ties excluded); bar = mean, error bar = SEM across animals")
    record(out, _summary_rows(cmp, ["history"], states), suffix="frozen_strategy",
           note="per state: animals' across-animal mean, the frozen strategy's mean (open diamond) and 2.5-97.5 "
                "percentiles (band) of the across-animal mean over 100 simulated data sets, p_empirical (stars) "
                "(RA10.json validation_q_split.slopes_vs_null.history)")
    save_block(fig, out)
    return out


# ------------------------------------------------ Supplementary Figure S5 a-d (controls; restyled 2026-11-25)
# Drawn from RA10.json only (no new computation), in the house style of the new Figures 6-8. Three controls,
# left to right within each state: within-session shuffle (open band, open circle; as Fig 6e), Q-learning model
# (dark grey #555555 band, open square) and frozen strategy (style.NULL_GREY band, open diamond; the "history"
# null). Band = 2.5-97.5 percentiles of the across-animal mean over the simulated data sets, marker = its mean.
# Animals: state-coloured bar (mean), black SEM (capsize 3), one dot per animal (Fig 6e/6h). Stars: frozen
# strategy vs animals only, from the p value already in the manifest. One shared legend, in panel a.
# The RA10a-e svgs above (and the Fig 6 e/h versions) are not changed.
from matplotlib.legend_handler import HandlerTuple

Q_MODEL_GREY = "#555555"
CONTROL_STYLE = {   # kind: (band face, band edge, open-marker edge, marker, label)
    "shuffle": ("white", SHUFFLE_EDGE, SHUFFLE_EDGE, "o", "within-session shuffle"),
    "sticky": (Q_MODEL_GREY, "none", Q_MODEL_GREY, "s", "Q-learning model"),
    "history": (NULL_GREY, "none", NULL_GREY, "D", "frozen strategy"),
}
CONTROL_MS = {"o": 11, "s": 10, "D": 11}


def _control_band(ax, kind, x, lo, hi, mean, width=0.14):
    face, edge, medge, marker, _ = CONTROL_STYLE[kind]
    ax.add_patch(mpatches.Rectangle((x - width / 2, lo), width, hi - lo, facecolor=face, edgecolor=edge,
                                    linewidth=0.6, zorder=2))
    ax.scatter([x], [mean], marker=marker, s=CONTROL_MS[marker], facecolor="white", edgecolor=medge,
               linewidths=0.85, zorder=3)


def _control_handles(kinds):
    hs = []
    for k in kinds:
        face, edge, medge, marker, lab = CONTROL_STYLE[k]
        hs.append(((mpatches.Patch(facecolor=face, edgecolor=edge, linewidth=0.6),
                    Line2D([0], [0], marker=marker, ls="", ms=3.4 if marker != "s" else 3.0, mfc="white", mec=medge,
                           mew=0.85)), lab))
    return hs


def s5_control_legend(ax, kinds=("shuffle", "sticky", "history"), y=1.0):
    """The shared S5 control legend (one row along the top of the axes; the y limits leave room for it)."""
    hs = _control_handles(kinds)
    return ax.legend(handles=[h for h, _ in hs], labels=[l for _, l in hs], frameon=False, fontsize=LEGEND_FS - 0.5,
                     ncol=len(hs), loc="upper left", bbox_to_anchor=(0.0, y), handletextpad=0.4, borderaxespad=0,
                     handlelength=1.1, columnspacing=1.0, handler_map={tuple: HandlerTuple(ndivide=1, pad=0)})


S5_YLABEL_X_IN = 0.44   # y label centre this far (in) left of the axes in every S5 panel, so a-d align


def _s5_axes_common(ax, states, ylabel, ylim, yticks, ref):
    if ref is not None:
        ax.axhline(ref, color="black", lw=0.5, ls=":", zorder=0)
    ax.set_xlim(-0.55, len(states) - 0.45)
    ax.set_ylim(*ylim); ax.set_yticks(yticks)
    ax.set_xticks(np.arange(len(states)))
    ax.set_xticklabels(states, fontsize=FONTSIZE)
    ax.set_ylabel(ylabel, fontsize=FONTSIZE)
    w_in = ax.get_position().width * ax.figure.get_size_inches()[0]
    ax.yaxis.set_label_coords(-S5_YLABEL_X_IN / w_in, 0.5)
    ax.spines[["top", "right"]].set_visible(False); ax.tick_params(labelsize=FONTSIZE)


def plot_s5_vs_controls(real_long, value_col, cmp, kinds, states, state_colors, animals, config, out, block, rect,
                        ylabel, ylim, yticks, offsets, ref=None, legend=False, band_w=0.14, bar_w=0.22,
                        bracket_pad=0.05, bracket_h=0.03, animal_note="", null_note="", seed=0):
    """S5 a, b, d. Per state: each control in `kinds` (offsets[kind] from the state's tick) against the animals
    (offsets["animals"]). `cmp[kind][state]["mean_across_animals"]` from RA10.json; stars = the frozen strategy's
    p_empirical (animals' mean vs the strategy's distribution of across-animal means). bracket_pad / bracket_h
    are fractions of the y range."""
    rng = np.random.default_rng(seed)
    ac = config["plotting"]["animal_colors"]
    fig, (ax,) = block_figure(block, [rect])
    x = np.arange(len(states))
    span = ylim[1] - ylim[0]
    vals = [real_long[real_long["state"] == s].set_index("Animal_Name").reindex(animals)[value_col].to_numpy()
            for s in states]
    bars_with_dots(ax, x + offsets["animals"], vals, [state_colors[s] for s in states],
                   [[ac[a] for a in animals]] * len(states), rng, jit=0.05, width=bar_w, s=9)
    for i, s in enumerate(states):
        for k in kinds:
            g = _group(cmp, k, s)
            _control_band(ax, k, i + offsets[k], g["agent_lo95"], g["agent_hi95"], g["agent_mean"], width=band_w)
        fr = _group(cmp, "history", s)
        v = vals[i]
        sem = np.nanstd(v, ddof=1) / np.sqrt(np.sum(np.isfinite(v)))
        top = max(np.nanmax(v), np.nanmean(v) + sem, fr["agent_hi95"])
        bracket(ax, i + offsets["history"], i + offsets["animals"], top + bracket_pad * span, fr["p_empirical"],
                h=bracket_h * span)
    _s5_axes_common(ax, states, ylabel, ylim, yticks, ref)
    if legend:
        s5_control_legend(ax)
    record(out, real_long[real_long["state"].isin(states)], suffix="animals", note=animal_note)
    record(out, _summary_rows(cmp, list(kinds), states), suffix="controls", note=null_note)
    save_block(fig, out)
    return out


def plot_s5_hmm_refit(hmm_cmp, kinds, states, state_colors, out, block, rect, ylabel, ylim, yticks, offsets,
                      band_w=0.14, mark_w=0.22, bracket_pad=0.05, bracket_h=0.03, legend=False):
    """S5 c. HMM self-transition probability per state: the Fig 6 HMM fitted once on the pooled animal data
    (state-coloured line: one value, no SEM) against the same HMM refitted on each control's simulated data
    (band = 2.5-97.5 percentiles over the refits, open marker = mean). `hmm_cmp` = RA10.json
    persistence.hmm_refit_self_transition; stars = the frozen strategy's p_two_sided."""
    fig, (ax,) = block_figure(block, [rect])
    span = ylim[1] - ylim[0]
    rows = []
    for i, s in enumerate(states):
        real = hmm_cmp["history"][s]["real_p_self"]
        xa = i + offsets["animals"]
        ax.plot([xa - mark_w / 2, xa + mark_w / 2], [real, real], color=state_colors[s], lw=2.2,
                solid_capstyle="butt", zorder=4)
        for k in kinds:
            h = hmm_cmp[k][s]
            _control_band(ax, k, i + offsets[k], h["null_lo95"], h["null_hi95"], h["null_mean"], width=band_w)
            rows.append({"control": k, "state": s, "animals_pooled_fit_p_self": h["real_p_self"],
                         "control_mean": h["null_mean"], "control_lo95": h["null_lo95"], "control_hi95": h["null_hi95"],
                         "n_refits": h["n_fits"], "p_two_sided": h["p_two_sided"]})
        fr = hmm_cmp["history"][s]
        top = max(real, fr["null_hi95"])
        bracket(ax, i + offsets["history"], xa, top + bracket_pad * span, fr["p_two_sided"], h=bracket_h * span)
    _s5_axes_common(ax, states, ylabel, ylim, yticks, None)
    if legend:
        s5_control_legend(ax)
    hl = Line2D([0], [0], color="black", lw=2.2, solid_capstyle="butt")
    ax.add_artist(ax.legend(handles=[hl], labels=["animals (one pooled fit)"], frameon=False, fontsize=SMALL_FS,
                            loc="lower left", bbox_to_anchor=(0.0, 0.0), handlelength=1.1, handletextpad=0.4,
                            borderaxespad=0.2))
    record(out, pd.DataFrame(rows), suffix="hmm_refit",
           note="per control and state: self-transition probability of the Fig 6 categorical HMM fitted once on all "
                "animals' 80-20 trials (line), the mean (marker) and 2.5-97.5 percentiles (band) of the same HMM "
                "refitted on each of n_refits simulated data sets of that control, and the two-sided empirical p "
                "(stars: frozen strategy only); shuffle = within-session shuffle, sticky = Q-learning model, "
                "history = frozen strategy (RA10.json persistence.hmm_refit_self_transition)")
    save_block(fig, out)
    return out
