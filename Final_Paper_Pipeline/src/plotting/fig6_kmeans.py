"""Panel rendering for Figure 6 and Supplementary Figure 4 with K-means
states (rebuilt 2026-11-04; analyses in src/behavior_metrics/fig6_kmeans.py).

Every function draws one panel to its own SVG and writes the plotted data
as Source Data with `record` (one row per plotted point). Summary panels
follow the paper's convention: per-animal dots in each animal's colour
(`plotting.animal_colors`), mean +/- SEM across animals with
`style.mean_with_error` in the state colour (`plotting.state_colors_kmeans`).

Figure 6
  plot_example_session      a  trial-by-trial K-means state, choices, rolling features
  plot_feature_profiles     b  feature means per state (animal dots)
  plot_model_selection      c  silhouette and resampling stability by k
  plot_occupancy            d  fraction of trials per state (animal dots)
  plot_hmm_transitions      e  HMM transition matrix and dwell times
  plot_validation           f  held-out ARI, K-means vs HMM, Random Forest recovery
  plot_wsls_by_state        g  win-stay / lose-switch per state
Supplementary Figure 4
  plot_model_selection_detail  a  inertia, silhouette, Davies-Bouldin, Calinski-Harabasz, stability
  plot_contingency             b  previous 4-feature K-means vs current states
  plot_hmm_emissions           c  HMM emission marginals per state
  plot_rf_detail               d  RF confusion matrix and feature importances
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

from .style import (clean_axes, mean_with_error, jitter, add_animal_legend, abbrev, REWARDED_COLOR,
                    UNREWARDED_COLOR, NULL_GREY)
from ..io.source_data import record

FONTSIZE = 8
FEATURE_LABELS = {"Choice_Deviation": "Choice deviation", "Rolling_Accuracy": "Reward rate",
                  "Rolling_Switch_Rate": "Switch rate", "Signed_Deviation": "Signed deviation",
                  "Rolling_PRight": "P(right)"}
# Okabe-Ito colours for the three rolling-feature traces of panel a (kept
# distinct from the state palette, which colours the state band below them)
FEATURE_COLORS = {"Choice_Deviation": "#000000", "Rolling_Accuracy": "#56B4E9", "Rolling_Switch_Rate": "#CC79A7"}
SHORT = {"Exploitation": "Exploit.", "Exploration": "Explor.", "Left Bias": "Left\nbias", "Right Bias": "Right\nbias",
         "Bias": "Bias"}


def _fmt_p(p):
    return f"p = {p:.2g}" if p >= 1e-4 else f"p = {p:.1e}"


def _save(fig, out_path):
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _animal_dots_by_state(ax, long, value_col, states, animals, animal_colors, rng, s=12):
    """Per-animal dots (animal colour, jittered) and mean +/- SEM in the state
    colour, one x position per state. Returns the summary frame."""
    for a in animals:
        g = long[long["animal"] == a].set_index("state").reindex(states)
        ax.scatter(np.arange(len(states)) + jitter(rng, len(states)), g[value_col], s=s, color=animal_colors[a],
                   edgecolor="white", linewidth=0.3, zorder=5, alpha=0.9)
    gs = long.groupby("state")[value_col]
    summ = pd.DataFrame({"state": states, "mean": gs.mean().reindex(states).values,
                         "sem": gs.sem().reindex(states).values, "n_animals": gs.count().reindex(states).values})
    return summ


# ------------------------------------------------ house style for the new Figure 6 (mock-up, 2026-11-20)
# Panels a-d of the new Figure 6 (and e-h, drawn by fig7_kmeans.py and ra10_circularity.py with the helpers
# below) are drawn to fit a block of fixed size (config kmeans_states.fig6_mockup_blocks_in, inches, whole
# panel incl. labels and legend) in the submitted figures' style: Arial, 8 pt tick and axis labels, 6-7 pt
# frameless legends, lower-case axis labels, bars with one dot per animal, mean +/- SEM black error bars
# (capsize 3), the frozen strategy as a grey 95% band with an open diamond for its mean, stars over brackets.
# Submitted Figure 6 (v11 forSUB page 06) is matched where a panel existed then (a, c, d).
BAR_ALPHA = 0.85          # submitted 6c/6e bar fill: state colour at alpha ~0.85 (sampled #37c2a7, #f5a938)
BLOCK_RIGHT = "#fde6c9"   # submitted 6a block row, "Right high-prob" (sampled from the page)
BLOCK_LEFT = "#d2e2f4"    # submitted 6a block row, "Left high-prob"
LEGEND_FS = 7
SMALL_FS = 6


def block_figure(block, rects):
    """Figure of exactly `block` = (w, h) inches with one axes per rect
    (left, bottom, width, height) in inches from the bottom-left corner."""
    W, H = block
    fig = plt.figure(figsize=(W, H))
    return fig, [fig.add_axes([l / W, b / H, w / W, h / H]) for l, b, w, h in rects]


def save_block(fig, out_path):
    """bbox 'tight' with a small pad, so the SVG is the panel's own extent (checked against the block)."""
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def bracket(ax, x1, x2, y, p, h=None, lw=0.5):
    """Bracket from x1 to x2 at height y (data units) with stars (8 pt) or 'ns' (6 pt) above."""
    h = h if h is not None else 0.02 * np.diff(ax.get_ylim())[0]
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color="black", lw=lw, clip_on=False)
    s = stars(p)
    ax.text((x1 + x2) / 2, y + h * (0.6 if s != "ns" else 1.4), s, ha="center", va="bottom",
            fontsize=FONTSIZE if s != "ns" else SMALL_FS, clip_on=False, linespacing=0.8)


def bars_with_dots(ax, x, values, bar_colors, dot_colors, rng, jit=0.0, width=0.6, s=14, lw=0.5, zorder=2):
    """Bars (mean, colour at BAR_ALPHA, black edge), black SEM error bars (capsize 3) and one dot per
    animal (animal colour, white edge) as submitted 6c. `values`: list (one per bar) of 1-D arrays."""
    means = [np.nanmean(v) for v in values]
    sems = [np.nanstd(v, ddof=1) / np.sqrt(np.sum(np.isfinite(v))) for v in values]
    ax.bar(x, means, width, color=bar_colors, alpha=BAR_ALPHA, edgecolor="none", zorder=zorder)
    ax.bar(x, means, width, color="none", edgecolor="black", linewidth=lw, zorder=zorder)   # opaque edge
    ax.errorbar(x, means, yerr=sems, fmt="none", color="black", linewidth=lw * 1.6, capsize=3,
                capthick=lw * 1.6, zorder=zorder + 1)
    for xi, v, dc in zip(x, values, dot_colors):
        v = np.asarray(v, dtype=float)
        dc = dc if isinstance(dc, (list, tuple)) else [dc] * len(v)
        ax.scatter(xi + (rng.uniform(-jit, jit, len(v)) if jit else np.zeros(len(v))), v, s=s, c=dc,
                   edgecolors="white", linewidths=0.4, zorder=zorder + 3)
    return np.array(means), np.array(sems)


def strategy_band(ax, x, lo, hi, mean, width=0.32, zorder=2, ms=16, color=None, open_marker="D"):
    """Frozen strategy (or another null): grey 95% band from lo to hi with an open marker at its mean."""
    color = color or NULL_GREY
    ax.add_patch(mpatches.Rectangle((x - width / 2, lo), width, hi - lo, facecolor=color, edgecolor="none",
                                    zorder=zorder))
    ax.scatter([x], [mean], marker=open_marker, s=ms, facecolor="white", edgecolor=color, linewidths=0.9,
               zorder=zorder + 1)


def animal_dot_legend(ax, animals, animal_colors, config, loc="upper right", fontsize=SMALL_FS, **kw):
    """Two-letter animal names with a dot in the animal's colour."""
    h = [Line2D([0], [0], marker="o", ls="", ms=3.5, mfc=animal_colors[a], mec="white", mew=0.4, label=n)
         for a, n in zip(animals, abbrev(animals, config))]
    return ax.legend(handles=h, fontsize=fontsize, frameon=False, loc=loc, handletextpad=0.1, labelspacing=0.25,
                     borderaxespad=0.1, handlelength=1.0, **kw)


def strategy_handle(label="frozen strategy (95%)"):
    return (mpatches.Patch(facecolor=NULL_GREY, edgecolor="none"),
            Line2D([0], [0], marker="D", ls="", ms=3.5, mfc="white", mec=NULL_GREY, mew=0.9), label)


def _ticks8(ax):
    ax.tick_params(axis="both", labelsize=FONTSIZE)


def _state_xticks(ax, x, states, rotation=45):
    ax.set_xticks(x)
    ax.set_xticklabels(states, fontsize=FONTSIZE, rotation=rotation, ha="right", rotation_mode="anchor")


# ============================================================== Figure 6
def plot_example_session(df_ex, features, state_col, states, state_colors, out_path, session_label="", t0=1,
                         block=(6.6, 2.6)):
    """Fig 6a, in the style of submitted 6a. Rows: high-probability side per block ("Block": Right / Left
    high-prob); choice (right / left) with reward (filled) or no reward (open); the three rolling features
    the states are built from (new row); the K-means state of every trial. `df_ex` is the displayed
    window; `t0` = its first trial's index within the session. `session_label` is no longer drawn (it is
    written to the Source Data note and the manifest)."""
    d = df_ex.sort_values("Trial").reset_index(drop=True)
    d["t"] = np.arange(t0, t0 + len(d))
    W, H = block
    L, R = 0.50, 0.04
    aw = W - L - R
    # rows bottom-up (inches): state bar, rolling features, choice, block; gaps hold the legends
    rects = [(L, 2.25, aw, 0.15), (L, 1.79, aw, 0.32), (L, 0.87, aw, 0.78), (L, 0.30, aw, 0.40)]
    fig, (ax0, ax1, ax2, ax3) = block_figure(block, rects)
    xlim = (t0 - 0.5, t0 + len(d) - 0.5)
    hi_right = d["Expected_PRight"] > 0.5
    blocks = [(b["t"].min(), b["t"].max(), bool(hi_right[b.index[0]])) for _, b in d.groupby("BlockCount", sort=False)]
    starts = [s for s, _, _ in blocks if s > t0]

    for s, e, r in blocks:
        ax0.barh(0, e - s + 1, left=s - 0.5, height=1.0, color=BLOCK_RIGHT if r else BLOCK_LEFT, edgecolor="white",
                 linewidth=0.6)
    ax0.set_ylim(-0.5, 0.5)
    ax0.set_yticks([]); ax0.set_xticks([])
    ax0.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax0.set_ylabel("Block", fontsize=FONTSIZE, rotation=0, ha="right", va="center", labelpad=4)
    ax0.legend(handles=[mpatches.Patch(color=BLOCK_RIGHT, label="Right high-prob"),
                        mpatches.Patch(color=BLOCK_LEFT, label="Left high-prob")],
               fontsize=LEGEND_FS, frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1.0, 0.92),
               borderaxespad=0, handlelength=1.4, handleheight=0.9, columnspacing=1.5, handletextpad=0.5)

    rew, unr = d[d["Outcome_Binary"] == 1], d[d["Outcome_Binary"] == 0]
    ax1.scatter(rew["t"], rew["Choice_Binary"], s=5, marker="o", color=REWARDED_COLOR, linewidth=0.3, zorder=3)
    ax1.scatter(unr["t"], unr["Choice_Binary"], s=5, marker="o", facecolors="none", edgecolors=UNREWARDED_COLOR,
                linewidth=0.4, zorder=3)
    for st in starts:
        ax1.axvline(st - 0.5, color="gray", ls=":", lw=0.5, alpha=0.6, zorder=1)
    ax1.set_yticks([0, 1]); ax1.set_yticklabels(["left", "right"], fontsize=FONTSIZE)
    ax1.set_ylim(-0.4, 1.4)
    ax1.set_ylabel("choice", fontsize=FONTSIZE)
    ax1.spines[["top", "right", "bottom"]].set_visible(False)
    ax1.tick_params(axis="x", labelbottom=False, length=0)
    ax1.legend(handles=[Line2D([0], [0], marker="o", ls="", color=REWARDED_COLOR, ms=3.5, label="Rewarded"),
                        Line2D([0], [0], marker="o", ls="", mfc="none", mec=UNREWARDED_COLOR, ms=3.5, label="Unrewarded")],
               fontsize=LEGEND_FS, frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1.0, 0.93),
               borderaxespad=0, handletextpad=0.1, columnspacing=1.2)

    for s, e, r in blocks:
        ax2.axvspan(s - 0.5, e + 0.5, color=BLOCK_RIGHT if r else BLOCK_LEFT, alpha=0.45, lw=0, zorder=0)
    for st in starts:
        ax2.axvline(st - 0.5, color="gray", ls=":", lw=0.5, alpha=0.6, zorder=1)
    for f in features:
        ax2.plot(d["t"], d[f], color=FEATURE_COLORS.get(f, "grey"), linewidth=0.9, label=FEATURE_LABELS.get(f, f).lower(),
                 zorder=3)
    ax2.set_ylim(-0.03, 1.03); ax2.set_yticks([0, 0.5, 1.0]); ax2.set_yticklabels(["0.0", "0.5", "1.0"])
    ax2.set_ylabel("rolling features", fontsize=FONTSIZE)
    ax2.spines[["top", "right", "bottom"]].set_visible(False)
    ax2.tick_params(axis="x", labelbottom=False, length=0)
    ax2.legend(fontsize=LEGEND_FS, frameon=False, ncol=3, loc="lower right", bbox_to_anchor=(1.0, 0.97),
               borderaxespad=0, handlelength=1.4, columnspacing=1.2, handletextpad=0.4)

    for s in states:
        ts = d.loc[d[state_col] == s, "t"].to_numpy()
        ax3.bar(ts, np.ones(len(ts)), width=1.0, color=state_colors[s], alpha=BAR_ALPHA, linewidth=0)
    for st in starts:
        ax3.axvline(st - 0.5, color="white", ls=":", lw=0.5, alpha=0.8)
    ax3.set_yticks([]); ax3.set_ylim(0, 1)
    ax3.set_ylabel("state", fontsize=FONTSIZE)
    ax3.set_xlabel("trial", fontsize=FONTSIZE, labelpad=1)
    ax3.spines[["top", "right"]].set_visible(False)
    ax3.legend(handles=[mpatches.Patch(facecolor=state_colors[s], alpha=BAR_ALPHA, edgecolor="black", linewidth=0.5,
                                       label=s) for s in states],
               fontsize=LEGEND_FS, frameon=False, ncol=4, loc="lower right", bbox_to_anchor=(1.0, 0.97),
               borderaxespad=0, handlelength=1.4, handleheight=0.9, columnspacing=1.2, handletextpad=0.4)
    for ax in (ax0, ax1, ax2, ax3):
        ax.set_xlim(*xlim); _ticks8(ax)

    record(out_path, d, columns=["t", "Trial", "BlockCount", "Expected_PRight", "Choice_Binary", "Outcome_Binary"]
           + list(features) + ["Signed_Deviation", state_col],
           note=f"{session_label}. One row per displayed trial of the example session: t = trial index in session "
                "(x axis); Expected_PRight > 0.5 = Right high-prob block (row 1); Choice_Binary 1 = right (row 2), "
                f"Outcome_Binary 1 = rewarded (filled); rolling features (row 3); {state_col} = K-means state "
                "(row 4, blank = features undefined)")
    save_block(fig, out_path)


def plot_feature_profiles(prof_long, features, states, state_colors, animals, animal_colors, out_path, seed=42,
                          block=(4.4, 1.8)):
    """Fig 6b (Supplementary Figure S4b from 2026-11-24, with P(right) added as a fourth feature). One axes per feature: bars = mean across animals of each animal's mean feature value in the
    state (state colour), black SEM, one dot per animal (animal colour)."""
    rng = np.random.default_rng(seed)
    W, H = block
    aw, ah, b, l0, gap = 1.0, 1.15, 0.62, 0.46, 0.50
    fig, axes = block_figure(block, [(l0 + i * (aw + gap), b, aw, ah) for i in range(len(features))])
    ylims = {"Choice_Deviation": (0, 0.8, [0, 0.4, 0.8]), "Rolling_Accuracy": (0, 1.0, [0, 0.5, 1.0]),
             "Rolling_Switch_Rate": (0, 0.5, [0, 0.25, 0.5]), "Rolling_PRight": (0, 1.0, [0, 0.5, 1.0])}
    summaries = []
    x = np.arange(len(states))
    for ax, f in zip(axes, features):
        sub = prof_long[prof_long["feature"] == f]
        vals = [sub[sub["state"] == s].set_index("animal").reindex(animals)["value"].to_numpy() for s in states]
        m, e = bars_with_dots(ax, x, vals, [state_colors[s] for s in states],
                              [[animal_colors[a] for a in animals]] * len(states), rng, jit=0.12, s=11)
        summaries.append(pd.DataFrame({"state": states, "mean": m, "sem": e,
                                       "n_animals": [int(np.isfinite(v).sum()) for v in vals], "feature": f}))
        lo, hi, ticks = ylims.get(f, (0, 1, [0, 0.5, 1]))
        ax.set_ylim(lo, hi); ax.set_yticks(ticks)
        ax.set_xlim(-0.6, len(states) - 0.4)
        if f == "Rolling_PRight":   # added 2026-11-24 (S4b): no side preference at 0.5
            ax.axhline(0.5, color="0.5", linestyle=":", linewidth=0.8, zorder=0)
        _state_xticks(ax, x, states)
        lab = FEATURE_LABELS.get(f, f)
        ax.set_ylabel(lab if lab.startswith("P(") else lab.lower(), fontsize=FONTSIZE, labelpad=2)
        clean_axes(ax); _ticks8(ax)
    record(out_path, prof_long, suffix="animal_means",
           note="One row per (animal, state, feature): mean feature value over the animal's trials in the state (dots)")
    record(out_path, pd.concat(summaries), suffix="state_means",
           note="One row per (feature, state): mean (bar) and SEM (error bar) across animals")
    save_block(fig, out_path)


def plot_model_selection(sil, stab, k_sel, out_path):
    """Fig 6c. Silhouette (left) and resampling stability, mean pairwise ARI
    between session-bootstrap fits with 95% interval (right), by k."""
    ks_ = sorted(sil)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.8, 1.9))
    a1.plot(ks_, [sil[k] for k in ks_], "o-", color="black", ms=3, lw=0.8)
    a1.plot([k_sel], [sil[k_sel]], "o", color="#d62728", ms=5, zorder=5)
    a1.set_ylabel("Silhouette", fontsize=FONTSIZE)
    m = np.array([stab[k]["mean_ari"] for k in ks_])
    lo = m - np.array([stab[k]["ci95_low"] for k in ks_]); hi = np.array([stab[k]["ci95_high"] for k in ks_]) - m
    a2.errorbar(ks_, m, yerr=[lo, hi], fmt="o-", color="black", ms=3, lw=0.8, capsize=2, elinewidth=0.6)
    a2.plot([k_sel], [stab[k_sel]["mean_ari"]], "o", color="#d62728", ms=5, zorder=5)
    a2.set_ylabel("Stability (ARI)", fontsize=FONTSIZE); a2.set_ylim(None, 1.02)
    for ax in (a1, a2):
        ax.set_xticks(ks_); ax.set_xlabel("Number of clusters k", fontsize=FONTSIZE)
        ax.axvline(k_sel, color="#d62728", ls=":", lw=0.6, zorder=0); clean_axes(ax)
    record(out_path, pd.DataFrame({"k": ks_, "silhouette": [sil[k] for k in ks_], "stability_mean_ari": m,
                                   "stability_ci95_low": [stab[k]["ci95_low"] for k in ks_],
                                   "stability_ci95_high": [stab[k]["ci95_high"] for k in ks_]}),
           note="One row per k: silhouette of K-means on all 80-20 trials; stability = mean pairwise ARI across "
                "session-bootstrap fits, with 2.5/97.5 percentiles")
    fig.tight_layout()
    _save(fig, out_path)


def plot_occupancy(occ, states, state_colors, animals, animal_colors, out_path, seed=42, config=None,
                   block=(1.9, 1.8)):
    """Fig 6c (submitted 6c): percentage of each animal's trials in each state. Bars = mean across animals
    (state colour), black SEM, one dot per animal at the bar centre (animal colour), as submitted."""
    rng = np.random.default_rng(seed)
    occ = occ.assign(percent=occ["fraction"] * 100)
    fig, (ax,) = block_figure(block, [(0.42, 0.62, 1.52, 1.13)])
    x = np.arange(len(states))
    vals = [occ[occ["state"] == s].set_index("animal").reindex(animals)["percent"].to_numpy() for s in states]
    m, e = bars_with_dots(ax, x, vals, [state_colors[s] for s in states],
                          [[animal_colors[a] for a in animals]] * len(states), rng, jit=0.0, s=14)
    summ = pd.DataFrame({"state": states, "mean": m, "sem": e, "n_animals": [int(np.isfinite(v).sum()) for v in vals]})
    _state_xticks(ax, x, states)
    ax.set_xlim(-0.6, len(states) - 0.4)
    ax.set_ylabel("state occupancy (%)", fontsize=FONTSIZE, labelpad=2)
    ax.set_ylim(0, 60); ax.set_yticks([0, 20, 40, 60])
    clean_axes(ax); _ticks8(ax)
    if config is not None:
        animal_dot_legend(ax, animals, animal_colors, config, loc="upper right")
    record(out_path, occ, suffix="animal_values", note="One row per (animal, state): percent of the animal's trials (dots)")
    record(out_path, summ, suffix="state_means",
           note="One row per state: mean (bar) and SEM (error bar) across animals of percent of trials")
    save_block(fig, out_path)


def plot_hmm_transitions(trans, model_dwell, dwell_animals, states, state_colors, animals, animal_colors, out_path,
                         seed=42, block=(3.7, 1.9)):
    """Fig 6d (submitted 6d and 6e side by side). Left: transition matrix of the pooled categorical HMM
    (rows = from; Blues, probability in each cell). Right: dwell time per state -- bar = mean across animals
    of the dwell of each animal's Viterbi-decoded state sequence, 1 / (1 - p_self) (dots = animals);
    open black diamond = expected dwell 1 / (1 - p_ii) of the pooled model."""
    rng = np.random.default_rng(seed)
    T = np.array([[trans[a][b] for b in states] for a in states])
    mw = 1.08
    fig, (a1, cb, a2) = block_figure(block, [(0.74, 0.44, mw, mw), (0.74 + mw + 0.10, 0.44, 0.06, 0.78),
                                             (2.86, 0.62, 0.84, 1.12)])
    im = a1.imshow(T, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(len(states)):
        for j in range(len(states)):
            a1.text(j, i, f"{T[i, j]:.3f}", ha="center", va="center", fontsize=FONTSIZE,
                    color="white" if T[i, j] > 0.55 else "black")
    a1.set_xticks(range(len(states))); a1.set_yticks(range(len(states)))
    a1.set_xticklabels(states, fontsize=FONTSIZE, rotation=20, ha="right", rotation_mode="anchor")
    a1.set_yticklabels(states, fontsize=FONTSIZE)
    a1.text(0.0, 1.03, "From state", transform=a1.transAxes, ha="right", va="bottom", fontsize=FONTSIZE,
            fontweight="bold")
    a1.text(1.0, -0.30, "To state", transform=a1.transAxes, ha="right", va="top", fontsize=FONTSIZE,
            fontweight="bold")
    cbar = fig.colorbar(im, cax=cb, ticks=[0, 0.5, 1.0])
    cbar.outline.set_linewidth(0.5)
    cb.tick_params(labelsize=FONTSIZE - 1, length=2, width=0.5)
    cb.text(0.0, 1.06, "probability", transform=cb.transAxes, ha="left", va="bottom", fontsize=FONTSIZE - 1)

    x = np.arange(len(states))
    vals = [dwell_animals[dwell_animals["state"] == s].set_index("animal").reindex(animals)["dwell_trials"].to_numpy()
            for s in states]
    m, e = bars_with_dots(a2, x, vals, [state_colors[s] for s in states],
                          [[animal_colors[a] for a in animals]] * len(states), rng, jit=0.12, s=11)
    a2.scatter(x + 0.4, [model_dwell[s] for s in states], marker="D", s=13, facecolor="white", edgecolor="black",
               linewidths=0.7, zorder=8, label="model")
    summ = pd.DataFrame({"state": states, "mean": m, "sem": e, "n_animals": [int(np.isfinite(v).sum()) for v in vals]})
    _state_xticks(a2, x, states)
    a2.set_xlim(-0.6, len(states) - 0.4)
    a2.set_ylabel("dwell time (trials)", fontsize=FONTSIZE, labelpad=2)
    a2.set_ylim(0, 10); a2.set_yticks([0, 5, 10])
    a2.legend(fontsize=SMALL_FS, frameon=False, loc="upper right", handletextpad=0.1, borderaxespad=0.1,
              bbox_to_anchor=(1.05, 1.06))
    clean_axes(a2); _ticks8(a2); _ticks8(a1)
    record(out_path, pd.DataFrame([{"from_state": a, "to_state": b, "probability": trans[a][b]} for a in states
                                   for b in states]), suffix="transition_matrix",
           note="One row per heat-map cell: transition probability of the pooled categorical HMM")
    record(out_path, dwell_animals, suffix="dwell_animals",
           note="One row per (animal, state): self-transition probability of the animal's Viterbi-decoded state "
                "sequence (within sessions) and dwell = 1/(1 - p_self) (dots)")
    record(out_path, summ.assign(model_dwell=[model_dwell[s] for s in states]), suffix="dwell_summary",
           note="One row per state: mean (bar) and SEM (error bar) across animals of decoded dwell; model_dwell = "
                "1/(1 - p_ii) of the pooled model (open diamond)")
    save_block(fig, out_path)


def plot_validation(fold_ari, agree, rf_scores, animals, animal_colors, out_path, seed=42):
    """Fig 6f. (i) held-out reproducibility: ARI between held-out sessions
    labelled by the model fitted on the other folds and a fresh K-means on
    the held-out sessions alone (one dot per fold); (ii) K-means vs held-out
    HMM per animal: ARI and fraction of trials with the same state (dash =
    agreement expected by chance from the marginals); (iii) Random Forest
    balanced accuracy recovering the four K-means states from lagged
    behaviour, held out by session (dashed = chance, 0.25)."""
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(1, 3, figsize=(5.0, 2.1), gridspec_kw={"width_ratios": [0.6, 1.1, 0.7]})
    a1, a2, a3 = axes

    v = fold_ari["ari"].to_numpy()
    a1.scatter(jitter(rng, len(v)), v, s=12, color="#7f7f7f", zorder=5)
    mean_with_error(a1, [0], [v.mean()], [v.std(ddof=1) / np.sqrt(len(v))], colors="black", width=0.5)
    a1.set_xticks([0]); a1.set_xticklabels(["Folds"], fontsize=FONTSIZE - 1); a1.set_xlim(-0.6, 0.6)
    a1.set_ylim(0, 1.02); a1.set_ylabel("Held-out ARI", fontsize=FONTSIZE)
    a1.set_title("Reproducibility", fontsize=FONTSIZE - 1)

    for j, col in enumerate(["ari", "frac_matched"]):
        for a in animals:
            r = agree[agree["animal"] == a]
            a2.scatter(j + jitter(rng, 1), r[col], s=12, color=animal_colors[a], edgecolor="white", linewidth=0.3,
                       zorder=5)
        mean_with_error(a2, [j], [agree[col].mean()], [agree[col].sem()], colors="black", width=0.5)
    a2.hlines(agree["frac_matched_chance"].mean(), 0.7, 1.3, color="#7f7f7f", ls="--", lw=0.7)
    a2.set_xticks([0, 1]); a2.set_xticklabels(["ARI", "Same\nstate"], fontsize=FONTSIZE - 1)
    a2.set_ylim(0, 1.02); a2.set_ylabel("K-means vs HMM", fontsize=FONTSIZE)
    a2.set_title("HMM agreement", fontsize=FONTSIZE - 1)

    for a in animals:
        r = rf_scores[rf_scores["animal"] == a]
        a3.scatter(jitter(rng, 1), r["balanced_accuracy"], s=12, color=animal_colors[a], edgecolor="white",
                   linewidth=0.3, zorder=5)
    mean_with_error(a3, [0], [rf_scores["balanced_accuracy"].mean()], [rf_scores["balanced_accuracy"].sem()],
                    colors="black", width=0.5)
    a3.axhline(rf_scores["chance_balanced"].iloc[0], color="#7f7f7f", ls="--", lw=0.7)
    a3.set_xticks([0]); a3.set_xticklabels(["RF"], fontsize=FONTSIZE - 1); a3.set_xlim(-0.6, 0.6)
    a3.set_ylim(0, 1.02); a3.set_ylabel("Balanced accuracy", fontsize=FONTSIZE)
    a3.set_title("Recovery", fontsize=FONTSIZE - 1)
    for ax in axes:
        clean_axes(ax)
    a3.legend(handles=[Line2D([0], [0], color=animal_colors[a], lw=1.6, label=a) for a in animals], fontsize=5,
              frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), handlelength=1.2)
    record(out_path, fold_ari, suffix="i_heldout_folds",
           note="(i) One row per session fold: ARI between held-out sessions labelled by the model fitted on the "
                "other folds and K-means fitted to the held-out sessions alone")
    record(out_path, agree, suffix="ii_kmeans_vs_hmm_animals",
           note="(ii) One row per animal: ARI (3 states) and fraction of trials with the same state name between "
                "K-means and the held-out categorical HMM; frac_matched_chance = sum of products of the marginals")
    record(out_path, rf_scores, suffix="iii_rf_animals",
           note="(iii) One row per animal: Random Forest balanced accuracy (4 K-means states) on held-out sessions; "
                "chance_balanced = 1/4")
    fig.tight_layout()
    _save(fig, out_path)


def plot_wsls_by_state(wsls, states, state_colors, animals, animal_colors, tests, out_path, title=None, seed=42):
    """Fig 6g. Win-stay (left) and lose-switch (right) per state: animal dots,
    mean +/- SEM; bracket = paired t-test Exploitation vs Exploration
    (`tests[metric]`, n = animals)."""
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(1, 2, figsize=(5.0, 2.2))
    summaries = []
    for ax, (col, lab) in zip(axes, [("win_stay", "Win-stay"), ("lose_switch", "Lose-switch")]):
        summ = _animal_dots_by_state(ax, wsls, col, states, animals, animal_colors, rng)
        mean_with_error(ax, np.arange(len(states)), summ["mean"], summ["sem"],
                        colors=[state_colors[s] for s in states], width=0.55)
        i, j = states.index("Exploitation"), states.index("Exploration")
        ax.plot([i, i, j, j], [1.03, 1.06, 1.06, 1.03], color="black", lw=0.6)
        t = tests[col]
        ax.text((i + j) / 2, 1.07, f"t({t['df']}) = {t['t']:.1f}\n{_fmt_p(t['p'])}", ha="center", va="bottom",
                fontsize=FONTSIZE - 2, linespacing=1.0)
        ax.set_xticks(range(len(states))); ax.set_xticklabels([SHORT[s] for s in states], fontsize=FONTSIZE - 1)
        ax.set_ylim(0, 1.25); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_ylabel(f"P({lab.lower()})", fontsize=FONTSIZE)
        clean_axes(ax)
        summaries.append(summ.assign(metric=col))
    if title:
        fig.suptitle(title, fontsize=FONTSIZE - 1, y=1.02)
    axes[1].legend(handles=[Line2D([0], [0], color=animal_colors[a], lw=1.6, label=a) for a in animals], fontsize=5,
                   frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), handlelength=1.2)
    record(out_path, wsls, suffix="animal_values",
           note="One row per (animal, state): win-stay = P(stay | previous trial rewarded), lose-switch = "
                "P(switch | previous trial unrewarded) over the animal's trials in the state (dots)")
    record(out_path, pd.concat(summaries), suffix="state_means",
           note="One row per (metric, state): mean and SEM across animals")
    fig.tight_layout()
    _save(fig, out_path)


# ============================================================== Supplementary Figure 4
def plot_model_selection_detail(crit, sil, stab, k_sel, out_path):
    """Supp Fig 4a. Inertia (elbow), silhouette, Davies-Bouldin (lower is
    better), Calinski-Harabasz (higher is better) and resampling stability by
    k; k = 3 in red."""
    ks_ = sorted(sil)
    rows = [("Inertia (WCSS)", [crit[k]["inertia"] for k in ks_], None),
            ("Silhouette", [sil[k] for k in ks_], None),
            ("Davies-Bouldin", [crit[k]["davies_bouldin"] for k in ks_], None),
            ("Calinski-Harabasz", [crit[k]["calinski_harabasz"] for k in ks_], None),
            ("Stability (ARI)", [stab[k]["mean_ari"] for k in ks_],
             ([stab[k]["mean_ari"] - stab[k]["ci95_low"] for k in ks_],
              [stab[k]["ci95_high"] - stab[k]["mean_ari"] for k in ks_]))]
    scale = {"Inertia (WCSS)": 1e3, "Calinski-Harabasz": 1e3}   # drawn in thousands, recorded raw
    fig, axes = plt.subplots(1, 5, figsize=(7.4, 1.8))
    for ax, (lab, vals, err) in zip(axes, rows):
        if lab in scale:
            vals = [v / scale[lab] for v in vals]
            ax.set_ylabel("x 10\u00b3", fontsize=FONTSIZE - 1)
        if err is None:
            ax.plot(ks_, vals, "o-", color="black", ms=3, lw=0.8)
        else:
            ax.errorbar(ks_, vals, yerr=err, fmt="o-", color="black", ms=3, lw=0.8, capsize=2, elinewidth=0.6)
        ax.plot([k_sel], [vals[ks_.index(k_sel)]], "o", color="#d62728", ms=5, zorder=5)
        ax.axvline(k_sel, color="#d62728", ls=":", lw=0.6, zorder=0)
        ax.set_xticks(ks_); ax.set_xlabel("k", fontsize=FONTSIZE); ax.set_title(lab, fontsize=FONTSIZE - 1)
        ax.tick_params(labelsize=FONTSIZE - 1); clean_axes(ax)
    record(out_path, pd.DataFrame({"k": ks_, **{lab: vals for lab, vals, _ in rows},
                                   "stability_ci95_low": [stab[k]["ci95_low"] for k in ks_],
                                   "stability_ci95_high": [stab[k]["ci95_high"] for k in ks_]}),
           note="One row per k: K-means criteria on standardised features of all 80-20 trials")
    fig.tight_layout()
    _save(fig, out_path)


def plot_contingency(ct, ari, frac, out_path, row_label="Previous K-means (4 features, k = 4)",
                     col_label="Current K-means (3 features, k = 3, Bias split by side)"):
    """Supp Fig 4b. Contingency of the previous 4-feature K-means against the
    current states: colour = fraction of each previous cluster's trials,
    text = trial counts."""
    frac_rows = ct.div(ct.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(2.9, 2.6))
    im = ax.imshow(frac_rows.values, cmap="Greys", vmin=0, vmax=1)
    for i in range(ct.shape[0]):
        for j in range(ct.shape[1]):
            ax.text(j, i, f"{ct.values[i, j]:,}", ha="center", va="center", fontsize=FONTSIZE - 2,
                    color="white" if frac_rows.values[i, j] > 0.55 else "black")
    ax.set_xticks(range(ct.shape[1])); ax.set_xticklabels([SHORT[s] for s in ct.columns], fontsize=FONTSIZE - 1)
    ax.set_yticks(range(ct.shape[0])); ax.set_yticklabels([SHORT[s].replace("\n", " ") for s in ct.index],
                                                           fontsize=FONTSIZE - 1)
    ax.set_xlabel(col_label, fontsize=FONTSIZE - 2); ax.set_ylabel(row_label, fontsize=FONTSIZE - 2)
    ax.set_title(f"ARI = {ari:.3f}; same state {frac * 100:.1f}%", fontsize=FONTSIZE - 1)
    fig.colorbar(im, ax=ax, shrink=0.75, label="Fraction of row").ax.tick_params(labelsize=FONTSIZE - 2)
    long = ct.stack().rename("n_trials").reset_index()
    long.columns = ["previous_state", "current_state", "n_trials"]
    long["fraction_of_row"] = frac_rows.stack().values
    record(out_path, long, note="One row per contingency cell: trials labelled previous_state by the 4-feature k = 4 "
                                "K-means and current_state by the current K-means")
    _save(fig, out_path)


def plot_hmm_emissions(marginals, expected, features, states, state_colors, out_path):
    """Supp Fig 4c. Marginal emission distribution of each feature for each
    HMM state (probability of each lattice level); triangles = expected
    feature value under the state's emission distribution."""
    fig, axes = plt.subplots(1, len(features), figsize=(2.1 * len(features), 2.0), sharey=True)
    rows = []
    for ax, f in zip(axes, features):
        for s in states:
            lv = [float(x) for x in marginals[f][s]]
            pr = list(marginals[f][s].values())
            ax.plot(lv, pr, "o-", color=state_colors[s], ms=2.5, lw=0.9, label=s)
            ax.plot([expected[s][f]], [-0.04], marker="^", color=state_colors[s], ms=4, clip_on=False)
            rows += [{"feature": f, "state": s, "level": l, "probability": p, "expected_value": expected[s][f]}
                     for l, p in zip(lv, pr)]
        ax.set_xlabel(FEATURE_LABELS.get(f, f), fontsize=FONTSIZE); ax.set_xlim(-0.05, 1.05); ax.set_ylim(0, None)
        clean_axes(ax)
    axes[0].set_ylabel("P(level | HMM state)", fontsize=FONTSIZE)
    axes[0].legend(fontsize=FONTSIZE - 2, frameon=False, loc="upper right")
    record(out_path, pd.DataFrame(rows), note="One row per (feature, HMM state, lattice level): marginal emission "
                                              "probability; expected_value = sum of level x probability (triangle)")
    fig.tight_layout()
    _save(fig, out_path)


def plot_rf_detail(cm_counts, cm_frac, importances, out_path):
    """Supp Fig 4d. Left: Random Forest confusion matrix on held-out sessions
    (row-normalised; text = trials). Right: impurity-based feature
    importance, mean +/- SD over the five folds (dots = folds)."""
    states = list(cm_frac.index)
    feats = [c for c in importances.columns if c != "fold"]
    order = importances[feats].mean().sort_values().index.tolist()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.6, 2.4), gridspec_kw={"width_ratios": [1, 1]})
    im = a1.imshow(cm_frac.values, cmap="Greys", vmin=0, vmax=1)
    for i in range(len(states)):
        for j in range(len(states)):
            a1.text(j, i, f"{cm_frac.values[i, j]:.2f}\n({cm_counts.values[i, j]:,})", ha="center", va="center",
                    fontsize=FONTSIZE - 3, color="white" if cm_frac.values[i, j] > 0.55 else "black")
    a1.set_xticks(range(len(states))); a1.set_xticklabels([SHORT[s] for s in states], fontsize=FONTSIZE - 1)
    a1.set_yticks(range(len(states))); a1.set_yticklabels([SHORT[s].replace("\n", " ") for s in states],
                                                          fontsize=FONTSIZE - 1)
    a1.set_xlabel("Predicted (RF)", fontsize=FONTSIZE); a1.set_ylabel("K-means state", fontsize=FONTSIZE)
    fig.colorbar(im, ax=a1, shrink=0.75).ax.tick_params(labelsize=FONTSIZE - 2)
    y = np.arange(len(order))
    m, sd = importances[order].mean(), importances[order].std(ddof=1)
    for i, f in enumerate(order):
        a2.scatter(importances[f], np.full(len(importances), i), s=5, color="#9e9e9e", zorder=3)
    a2.errorbar(m, y, xerr=sd, fmt="o", color="black", ms=3, capsize=2, elinewidth=0.6, zorder=5)
    a2.set_yticks(y); a2.set_yticklabels([f.replace("_", " ") for f in order], fontsize=FONTSIZE - 2)
    a2.set_xlabel("Feature importance", fontsize=FONTSIZE); clean_axes(a2)
    long = cm_counts.stack().rename("n_trials").reset_index()
    long.columns = ["kmeans_state", "rf_predicted_state", "n_trials"]
    long["fraction_of_row"] = cm_frac.stack().values
    record(out_path, long, suffix="confusion",
           note="One row per confusion cell: held-out trials (all five session folds) by K-means state and RF prediction")
    record(out_path, importances, suffix="importances",
           note="One row per fold: impurity-based importance of each lagged predictor (dots); mean +/- SD over folds")
    fig.tight_layout()
    _save(fig, out_path)
