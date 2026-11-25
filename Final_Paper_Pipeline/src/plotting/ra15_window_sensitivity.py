"""RA15 figure (added 2026-11-24): sensitivity of the K-means states to the rolling-window length.

a: silhouette by k, one line per window; b: resampling stability by k, one line per window;
c: fraction of trials with the same state name as at the reference window (bars with animal dots; chance from the
   two marginals as an open marker); d: adjusted Rand index with the reference window;
e: state occupancy per state and window; f: mean dwell (run length) per state and window.
House style of the restyled paper figures (src/plotting/ra14_ideal_observer.py): 8 pt Arial, bars with individual
animal dots in each animal's colour; in e-f the reference window's bar has a black outline, the others grey, and
stars mark a paired t-test across animals vs the reference window (Holm-adjusted within the panel).
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .style import clean_axes, jitter
from ..io.source_data import record

WINDOW_GREYS = ["#c6dbef", "#6baed6", "#2171b5", "#08306b"]   # light -> dark with window length (a-b lines)


def _stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def _bars_with_dots(ax, x, wide, colors, animal_colors, rng, fs, lw, width=0.6, alpha=0.35, edge=None):
    """wide: animal x column frame; one bar (mean +/- SEM) per column at positions x, animal dots on top."""
    for xi, (c, col) in zip(x, zip(wide.columns, colors)):
        v = wide[c].dropna()
        ax.bar(xi, v.mean(), width, color=col, alpha=alpha, edgecolor=(edge or {}).get(c, "black"), linewidth=lw, zorder=2)
        ax.errorbar(xi, v.mean(), yerr=v.sem(), fmt="none", color="black", lw=lw, capsize=1.5, zorder=4)
        ax.scatter(xi + jitter(rng, len(v), width * 0.25), v.values, s=5, color=[animal_colors.get(a, "#888888") for a in v.index],
                   edgecolor="white", linewidth=0.25, zorder=3)


def plot_ra15(sel, agree_animal, agree_pooled, long, tests, windows, ref, states, config, out_path):
    """sel: {window: model_selection dict}; agree_animal: frame (window, animal, frac_same_4state,
    frac_same_chance_4state, ari_4state); agree_pooled: {window: pooled dict}; long: per-animal metrics with a
    `window` column (occupancy as `fraction`, `dwell_mean`); tests: window_tests output (keys 'fraction',
    'dwell_mean')."""
    p = config["plotting"]; fs = p["fontsize"]; lw = p["line_width"]
    ac = p["animal_colors"]; sc = p["state_colors_kmeans"]
    rng = np.random.default_rng(config["random_seed"])
    W, H = 7.2, 3.9
    fig = plt.figure(figsize=(W, H))
    top_y, bot_y, ah = 2.45, 0.55, 1.1
    axa = fig.add_axes([0.45 / W, top_y / H, 1.25 / W, ah / H])
    axb = fig.add_axes([2.3 / W, top_y / H, 1.25 / W, ah / H])
    axc = fig.add_axes([4.0 / W, top_y / H, 1.25 / W, ah / H])
    axd = fig.add_axes([5.85 / W, top_y / H, 1.25 / W, ah / H])
    axe = fig.add_axes([0.45 / W, bot_y / H, 3.0 / W, ah / H])
    axf = fig.add_axes([4.1 / W, bot_y / H, 3.0 / W, ah / H])
    others = [w for w in windows if w != ref]

    # a-b: model selection by window
    rows_ab = []
    for i, w in enumerate(windows):
        s = sel[w]; ks_ = sorted(int(k) for k in s["silhouette_by_k"])
        sil = [s["silhouette_by_k"][k] for k in ks_]; stab = [s["stability_by_k"][k]["mean_ari"] for k in ks_]
        kw = dict(color=WINDOW_GREYS[i % len(WINDOW_GREYS)], lw=1.4 if w == ref else 0.9, marker="o", ms=2.5,
                  label=f"{w}{' (paper)' if w == ref else ''}")
        axa.plot(ks_, sil, **kw); axb.plot(ks_, stab, **kw)
        rows_ab += [{"window": w, "k": k, "silhouette": a, "stability_mean_ari": b,
                     "stability_ci95_low": s["stability_by_k"][k]["ci95_low"], "stability_ci95_high": s["stability_by_k"][k]["ci95_high"]}
                    for k, a, b in zip(ks_, sil, stab)]
    for ax, lab in [(axa, "silhouette"), (axb, "resampling stability\n(mean ARI)")]:
        ax.axvline(3, color="black", lw=lw, ls=":", zorder=0)
        ax.set_xticks(ks_); ax.set_xlabel("k", fontsize=fs); ax.set_ylabel(lab, fontsize=fs)
    axa.legend(title="window (trials)", fontsize=fs - 2, title_fontsize=fs - 2, frameon=False, loc="lower left",
               bbox_to_anchor=(-0.05, 1.02), ncol=4, handlelength=1.0, borderaxespad=0.0, columnspacing=0.5, handletextpad=0.3)

    # c-d: agreement with the reference window
    piv = {m: agree_animal.pivot(index="animal", columns="window", values=m)[others]
           for m in ("frac_same_4state", "frac_same_chance_4state", "ari_4state")}
    x = np.arange(len(others))
    _bars_with_dots(axc, x, piv["frac_same_4state"], ["#4d4d4d"] * len(others), ac, rng, fs, lw)
    axc.hlines([agree_pooled[w]["frac_same_chance_4state"] for w in others], x - 0.3, x + 0.3, color="black", lw=0.8,
               ls="--", zorder=5)
    axc.set_ylim(0, 1); axc.set_ylabel(f"same state as\n{ref}-trial window", fontsize=fs)
    axc.text(x[0], agree_pooled[others[0]]["frac_same_chance_4state"] + 0.02, "chance", fontsize=fs - 2,
             ha="center", va="bottom")
    _bars_with_dots(axd, x, piv["ari_4state"], ["#4d4d4d"] * len(others), ac, rng, fs, lw)
    axd.set_ylim(0, 1); axd.set_ylabel(f"adjusted Rand index\nvs {ref}-trial window", fontsize=fs)
    for ax in (axc, axd):
        ax.set_xticks(x); ax.set_xticklabels([str(w) for w in others]); ax.set_xlabel("window (trials)", fontsize=fs)
    rows_cd = agree_animal[["window", "animal", "n_trials", "frac_same_4state", "frac_same_chance_4state", "ari_4state",
                            "frac_same_3state", "ari_3state"]]

    # e-f: occupancy and dwell per state and window
    nw = len(windows); gap = 1.0; bw = 0.8 / nw
    for ax, metric, scale, ylab in [(axe, "fraction", 100.0, "occupancy (% of trials)"),
                                    (axf, "dwell_mean", 1.0, "mean dwell (trials)")]:
        ymax = 0
        for j, st in enumerate(states):
            wide = long[long["state"] == st].pivot(index="animal", columns="window", values=metric)[windows] * scale
            xs = j * gap + (np.arange(nw) - (nw - 1) / 2) * bw
            _bars_with_dots(ax, xs, wide, [sc[st]] * nw, ac, rng, fs, lw, width=bw * 0.9,
                            edge={w: ("black" if w == ref else "#9a9a9a") for w in windows})
            ymax = max(ymax, wide.max().max())
            for xi, w in zip(xs, windows):
                if w == ref:
                    continue
                t = tests[metric][f"{st}|{w}_vs_{ref}"]
                s = _stars(t["p_holm_within_metric"])
                if s:
                    ax.text(xi, wide[w].max() * 1.02, s, ha="center", va="bottom", fontsize=fs - 2)
            for xi, w in zip(xs, windows):
                ax.text(xi, -0.04, str(w), ha="center", va="top", fontsize=fs - 3, transform=ax.get_xaxis_transform())
        ax.set_xticks(np.arange(len(states)) * gap)
        ax.set_xticklabels(states, fontsize=fs - 1); ax.tick_params(axis="x", length=0, pad=9)
        ax.set_ylim(0, ymax * 1.15); ax.set_ylabel(ylab, fontsize=fs)
    axe.text(-0.5, -0.04, "window:", ha="right", va="top", fontsize=fs - 3, transform=axe.get_xaxis_transform())

    for ax, letter in zip((axa, axb, axc, axd, axe, axf), "abcdef"):
        clean_axes(ax); ax.tick_params(labelsize=fs - 1, length=p["tick_length"])
        ax.text(-0.32 if ax in (axe, axf) else -0.42, 1.08 if ax in (axe, axf) else 1.24, letter, transform=ax.transAxes, fontsize=fs + 1,
                fontweight="bold", va="bottom")
    if ac:
        h = [Line2D([], [], marker="o", ls="", ms=3, color=ac[a]) for a in sorted(long["animal"].unique())]
        axf.legend(h, sorted(long["animal"].unique()), fontsize=fs - 2, frameon=False, loc="upper right",
                   bbox_to_anchor=(1.02, 1.12), ncol=5, handletextpad=0.1, columnspacing=0.6)

    record(out_path, pd.DataFrame(rows_ab), suffix="model_selection",
           note="Panels a-b: silhouette (8,000-trial sample) and resampling stability (mean pairwise ARI over 30 session "
                "resamples, 2.5-97.5 percentiles) of K-means on the standardised features, per window and k (as Fig 6c).")
    record(out_path, rows_cd, suffix="agreement",
           note=f"Panels c-d: per animal, trials labelled at both windows; fraction with the same state name as at the "
                f"{ref}-trial window (4 states, Left/Right Bias split; 3-state merged also given), the fraction expected by "
                "chance from the two marginals, and the adjusted Rand index.")
    record(out_path, long[["window", "animal", "state", "fraction", "n_trials_state", "dwell_mean", "n_runs"]],
           suffix="occupancy_dwell",
           note="Panels e-f: per animal, state and window; occupancy = fraction of the animal's labelled trials, dwell = "
                "mean run length of consecutive trials in the state within a session.")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------ Supplementary Figure S4 panel (added 2026-11-25)
# The same content as plot_ra15 as ONE lettered panel of Supp Fig S4, in the house style of the restyled Figures 6-8
# (src/plotting/fig6_kmeans.py, fig9_cross_species.py *_mock): Arial, 8 pt tick and axis labels, frameless 6-7 pt
# legends, lower-case axis labels, state-coloured state titles, bars with one dot per animal (two-letter names),
# black mean +/- SEM (capsize 3), the chance level as a grey open diamond, stars (or ns) over a plain line from the
# Holm-adjusted p already in the manifest. No sub-letters: the panel letter is added when S4 is assembled.
# Windows are a grey ramp (light = short) with one shared legend; the block (config ra15.s4_block_in) is the whole
# panel without its letter.
S4_WINDOW_COLORS = {3: "#BDBDBD", 5: "#7A7A7A", 7: "#3F3F3F", 10: "#000000"}
S4_TFS, S4_LEG = 8, 7


def _s4_finish(ax, config):
    p = config["plotting"]
    clean_axes(ax)
    for s in ("left", "bottom"):
        ax.spines[s].set_linewidth(p["line_width"])
    ax.tick_params(axis="both", labelsize=S4_TFS, length=p["tick_length"], width=p["line_width"])


def _s4_star_line(ax, x1, x2, y, p, dy):
    """Plain horizontal line from x1 to x2 at y with stars (8 pt) or ns (6 pt) above."""
    from .fig6_kmeans import stars
    ax.plot([x1, x2], [y, y], color="black", lw=0.6, solid_capstyle="butt", clip_on=False)
    s = stars(p)
    ax.text((x1 + x2) / 2, y + (0.0 if s != "ns" else 0.25) * dy, s, ha="center", va="bottom",
            fontsize=S4_TFS if s != "ns" else 6, clip_on=False, linespacing=0.8)


def _s4_bold_ref(ax, ref):
    for t in ax.get_xticklabels():
        if t.get_text() == str(ref):
            t.set_fontweight("bold")


def plot_ra15_s4(sel, agree_animal, long, tests, windows, ref, states, config, out_path):
    """Supp Fig S4 panel: window sensitivity of the K-means states.
    Top: silhouette and resampling stability by k (one line per window); fraction of trials with the same state
    as at the reference window and adjusted Rand index vs the reference window (dots = animals, chance from the two
    marginals as a grey open diamond). Bottom: occupancy and mean dwell per state (state-coloured titles) and window,
    stars vs the reference window (paired t across animals, Holm within metric, from `tests`).
    sel: {window: model_selection dict}; agree_animal: per-animal agreement frame with a `window` column;
    long: per-animal metrics with a `window` column; tests: window_tests output (keys 'fraction', 'dwell_mean')."""
    from matplotlib.legend_handler import HandlerTuple
    from .fig6_kmeans import bars_with_dots
    from .style import abbrev, mean_with_error, NULL_GREY
    from ..features.history_encoding import sort_animals
    p = config["plotting"]; ac = p["animal_colors"]; sc = p["state_colors_kmeans"]
    rng = np.random.default_rng(config["random_seed"])
    W, H = config["ra15"]["s4_block_in"]
    fig = plt.figure(figsize=(W, H))

    def ax_in(l, b, w, h, **kw):
        return fig.add_axes([l / W, b / H, w / W, h / H], **kw)

    others = [w for w in windows if w != ref]
    animals = sort_animals(sorted(long["animal"].unique()), p["animal_order"])
    wcol = {w: S4_WINDOW_COLORS.get(w, "black") for w in windows}

    # ---- top row: model selection by window (a-b of RA15), agreement with the reference window (c-d)
    tb, th = 2.2, 1.45
    axa = ax_in(0.42, tb, 1.22, th); axb = ax_in(2.16, tb, 1.22, th)
    axc = ax_in(3.98, tb, 0.88, th); axd = ax_in(5.4, tb, 0.88, th)
    rows_ab = []
    for w in windows:
        s = sel[w]; ks_ = sorted(int(k) for k in s["silhouette_by_k"])
        sil = [s["silhouette_by_k"][k] for k in ks_]; stab = [s["stability_by_k"][k]["mean_ari"] for k in ks_]
        kw = dict(color=wcol[w], lw=1.5 if w == ref else 0.9, marker="o", ms=3.0 if w == ref else 2.4,
                  zorder=4 if w == ref else 3)
        axa.plot(ks_, sil, **kw); axb.plot(ks_, stab, **kw)
        rows_ab += [{"window": w, "k": k, "silhouette": a, "stability_mean_ari": b,
                     "stability_ci95_low": s["stability_by_k"][k]["ci95_low"],
                     "stability_ci95_high": s["stability_by_k"][k]["ci95_high"]} for k, a, b in zip(ks_, sil, stab)]
    for ax, lab in [(axa, "silhouette"), (axb, "resampling stability\n(ARI)")]:
        ax.axvline(int(config["kmeans_states"]["k"]), color="black", lw=0.6, ls=":", zorder=0)
        ax.set_xticks(ks_); ax.set_xlim(ks_[0] - 0.3, ks_[-1] + 0.3)
        ax.set_xlabel("number of clusters k", fontsize=S4_TFS, labelpad=2)
        ax.set_ylabel(lab, fontsize=S4_TFS, labelpad=2)
        ax.yaxis.set_major_locator(plt.MaxNLocator(4))
        _s4_finish(ax, config)
    axb.set_ylim(None, 1.02)
    lo_, hi_ = axa.get_ylim(); axa.set_yticks(np.arange(np.ceil(lo_ * 10) / 10, hi_ + 1e-9, 0.1))

    x = np.arange(len(others))
    agree = agree_animal.copy()
    piv = {m: agree.pivot(index="animal", columns="window", values=m).reindex(animals)[others]
           for m in ("frac_same_4state", "frac_same_chance_4state", "ari_4state")}
    grows_cd = []
    for ax, m, lab in [(axc, "frac_same_4state", f"same state as\n{ref}-trial window (fraction)"),
                       (axd, "ari_4state", f"adjusted Rand index\nvs {ref}-trial window")]:
        wide = piv[m]
        for xi, w in zip(x, others):
            v = wide[w]
            ax.scatter(xi + jitter(rng, len(v), 0.14), v.to_numpy(), s=11, c=[ac.get(a, "#888888") for a in v.index],
                       edgecolors="white", linewidths=0.3, zorder=5)
            mean_with_error(ax, [xi], [v.mean()], [v.sem()], colors="black", lw=0.75, width=0.5, capsize=3, zorder=8)
            g = {"metric": m, "window": w, "mean": v.mean(), "sem": v.sem(), "n_animals": int(v.notna().sum())}
            if m == "frac_same_4state":
                ch = piv["frac_same_chance_4state"][w]
                ax.scatter([xi], [ch.mean()], marker="D", s=16, facecolor="white", edgecolor=NULL_GREY,
                           linewidths=0.9, zorder=6)
                g.update({"chance_mean": ch.mean(), "chance_sem": ch.sem()})
            grows_cd.append(g)
        ax.set_xticks(x); ax.set_xticklabels([str(w) for w in others]); ax.set_xlim(-0.55, len(others) - 0.45)
        ax.set_ylim(0, 1); ax.set_yticks([0, 0.5, 1]); ax.set_yticklabels(["0", "0.5", "1"])
        ax.set_xlabel("window (trials)", fontsize=S4_TFS, labelpad=2)
        ax.set_ylabel(lab, fontsize=S4_TFS, labelpad=2)
        _s4_finish(ax, config)
    rows_cd = agree_animal[["window", "animal", "n_trials", "frac_same_4state", "frac_same_chance_4state", "ari_4state",
                            "frac_same_3state", "ari_3state"]]

    # ---- shared legend (top right): windows, chance, mean, animals
    h_w = [Line2D([0], [0], color=wcol[w], lw=1.5 if w == ref else 0.9, marker="o", ms=3.0 if w == ref else 2.4,
                  label=f"{w}{' (paper)' if w == ref else ''}") for w in windows]
    lx = 6.42
    l1 = fig.legend(handles=h_w, loc="upper left", bbox_to_anchor=(lx / W, (tb + th + 0.12) / H), frameon=False,
                    fontsize=S4_LEG, title="window (trials)", title_fontsize=S4_LEG, alignment="left",
                    handlelength=1.6, handletextpad=0.4, labelspacing=0.25, borderaxespad=0, borderpad=0)
    h_a = [Line2D([0], [0], marker="o", ls="none", mfc=ac.get(a, "#888888"), mec="white", mew=0.3, ms=3.6, label=n)
           for a, n in zip(animals, abbrev(animals, config))]
    h_x = [Line2D([0], [0], marker="D", ls="none", mfc="white", mec=NULL_GREY, mew=0.9, ms=3.5, label="chance")]
    l2 = fig.legend(handles=h_a + h_x, loc="upper left", bbox_to_anchor=(lx / W, (tb + th - 0.72) / H),
                    frameon=False, fontsize=S4_LEG, ncol=2, title="marmoset", title_fontsize=S4_LEG, alignment="left",
                    handlelength=0.8, handletextpad=0.2, labelspacing=0.25, columnspacing=0.6, borderaxespad=0,
                    borderpad=0)

    # ---- bottom row: occupancy and dwell per state (one small axis per state), x = window
    bb, bh, bw, gap = 0.36, 1.22, 0.76, 0.07
    lefts = {"fraction": 0.42, "dwell_mean": 0.42 + 4 * bw + 3 * gap + 0.5}
    labels = {"fraction": "fraction of trials", "dwell_mean": "dwell time (trials)"}
    xw = np.arange(len(windows))
    tests_rows, sum_rows, xlabs = [], [], []
    for metric in ("fraction", "dwell_mean"):
        axes = [ax_in(lefts[metric] + j * (bw + gap), bb, bw, bh) for j in range(len(states))]
        top_all = 0.0
        wides = {}
        for ax, st in zip(axes, states):
            wide = long[long["state"] == st].pivot(index="animal", columns="window", values=metric).reindex(animals)[windows]
            wides[st] = wide
            m_, e_ = bars_with_dots(ax, xw, [wide[w].to_numpy() for w in windows], [sc[st]] * len(windows),
                                    [[ac.get(a, "#888888") for a in wide.index]] * len(windows), rng, jit=0.14,
                                    width=0.72, s=7)
            top_all = max(top_all, np.nanmax(wide.to_numpy()), np.nanmax(m_ + e_))
            sum_rows += [{"metric": metric, "state": st, "window": w, "mean": mi, "sem": ei,
                          "n_animals": int(wide[w].notna().sum())} for w, mi, ei in zip(windows, m_, e_)]
        span = top_all
        dy = 0.04 * span
        tiers = {w: top_all + (0.07 + 0.17 * i) * span for i, w in enumerate(others)}   # one line height per contrast
        ir = windows.index(ref)
        for j, (ax, st) in enumerate(zip(axes, states)):
            for w in others:
                t = tests[metric][f"{st}|{w}_vs_{ref}"]
                iw = windows.index(w)
                lo, hi = sorted((ir, iw))
                _s4_star_line(ax, lo + 0.06, hi - 0.06, tiers[w], t["p_holm_within_metric"], dy)
                tests_rows.append({"metric": metric, "state": st, "contrast": f"{w} vs {ref}", "t": t["t"],
                                   "df": t["df"], "p": t["p"], "p_holm_within_metric": t["p_holm_within_metric"],
                                   "p_shown": t["p_holm_within_metric"]})
            ax.set_ylim(0, top_all * (1.07 + 0.17 * len(others)))
            ax.set_xticks(xw); ax.set_xticklabels([str(w) for w in windows]); ax.set_xlim(-0.6, len(windows) - 0.4)
            ax.yaxis.set_major_locator(plt.MaxNLocator(3 if metric == "fraction" else 4))
            ax.set_title(st, fontsize=S4_TFS, fontweight="bold", color=sc.get(st, "black"), pad=2)
            _s4_finish(ax, config)
            _s4_bold_ref(ax, ref)
            if j:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel(labels[metric], fontsize=S4_TFS, labelpad=2)
        for ax in axes[1:]:
            ax.set_ylim(axes[0].get_ylim()); ax.set_yticks(axes[0].get_yticks()); ax.set_yticklabels([])
        ax0, ax3 = axes[0], axes[-1]
        xc = (lefts[metric] + (len(states) * bw + (len(states) - 1) * gap) / 2) / W
        xlabs.append(fig.text(xc, 0.02 / H, "window (trials)", ha="center", va="bottom", fontsize=S4_TFS))

    record(out_path, pd.DataFrame(rows_ab), suffix="model_selection",
           note="Lines: silhouette (8,000-trial sample) and resampling stability (mean pairwise ARI over 30 session "
                "resamples; 2.5-97.5 percentiles given, not drawn) of K-means on the standardised features, per window "
                "(trials) and k (as Fig 6c); dotted line = k used in the paper")
    record(out_path, rows_cd, suffix="agreement",
           note=f"Dots: per animal, trials labelled at both windows; fraction with the same state name as at the "
                f"{ref}-trial window (4 states, Left/Right Bias split; 3-state merged also given), the fraction expected by "
                "chance from the two marginals, and the adjusted Rand index (ARI)")
    record(out_path, pd.DataFrame(grows_cd), suffix="agreement_means",
           note="Black marks: mean and SEM across animals of the per-animal agreement and ARI; grey open diamond = mean "
                "across animals of the per-animal chance agreement")
    record(out_path, long[["window", "animal", "state", "fraction", "n_trials_state", "dwell_mean", "n_runs"]],
           suffix="occupancy_dwell",
           note="Dots: per animal, state and window; occupancy = fraction of the animal's labelled trials, dwell = mean "
                "run length of consecutive trials in the state within a session")
    record(out_path, pd.DataFrame(sum_rows), suffix="occupancy_dwell_means",
           note="Bars: mean and SEM across animals per metric, state and window")
    record(out_path, pd.DataFrame(tests_rows), suffix="tests_vs_reference",
           note=f"Lines with stars: paired t-test across animals (n = 5), window vs {ref} trials; stars from "
                "p_holm_within_metric (Holm over the 4 states x 3 windows of each metric); ns = p >= 0.05")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.02, bbox_extra_artists=(l1, l2, *xlabs, *fig.axes))
    plt.close(fig)
