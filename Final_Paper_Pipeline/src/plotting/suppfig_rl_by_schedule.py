"""Plotting for the supplementary figure on sticky Q-learning parameters by reward
schedule (Supplementary Figure S7; notebooks/SuppFig_RL_by_schedule.ipynb for panels
a-c, notebooks/reviewer_analyses/RA16_frozen_strategy_learning_rate.ipynb for panel d;
analysis in src/behavior_metrics/rl_by_schedule.py and frozen_strategy_refit.py).

Restyled 2026-11-24 into the house style of the submitted figures (page 08 of the v11
submission, Figure 8c: per-animal points joined across schedules, short titles, stars
over a plain line) and of the new Figures 6-8 panels (fig9_cross_species.*_mock):
Arial, 8 pt tick and axis labels, 6 pt frameless legends, lower-case labels, two-letter
marmoset names (style.abbrev), marmosets in config plotting.animal_colors (circles, white
edge), the mouse cohort of this study in config fig9.pt2026.style (colour, marker, line
style) under the display name config fig9.group_display["mouse_pt2026"], the frozen
strategy in NULL_GREY (95% range as a bar or band, open diamond for its mean). A point
whose parameter sits at a fit bound is drawn open. Significance: ns, *, **, ***, from
the p values the notebooks already computed (no new tests). Each panel fills a block of
config suppfig7.blocks_in (inches, whole panel incl. labels and legend, without its
letter): axes are placed in inches and the file is saved with bbox_inches="tight".
Every panel writes its Source Data with `record`.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.legend_handler import HandlerTuple
from matplotlib.ticker import MaxNLocator

from .style import clean_axes, mean_with_error, abbrev, NULL_GREY
from ..io.source_data import record
from ..features.history_encoding import sort_animals

FS = 8           # tick and axis labels, titles, stars
LEG = 6          # legends, "ns"
PAR = ["alpha", "beta", "kappa"]
PAR_LAB = {"alpha": "learning rate (α)", "beta": "inverse temperature (β)", "kappa": "choice-kernel weight (κ)"}
MEAN_LW = 0.75   # mean +/- SEM marks (capsize 3)


# ----------------------------------------------------------------------- helpers
def _stars(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "n.d."
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def _disp(config):
    """Display name of this study's mouse cohort (config fig9.group_display)."""
    return config["fig9"].get("group_display", {}).get("mouse_pt2026", "mouse (this study)")


def _sched(c):
    return c.replace("-", "/")


def _blk(config, key):
    W, H = config["suppfig7"]["blocks_in"][key]
    return plt.figure(figsize=(W, H))


def _ax(fig, l, b, w, h):
    W, H = fig.get_size_inches()
    return fig.add_axes([l / W, b / H, w / W, h / H])


def _finish(ax, config):
    p = config["plotting"]
    clean_axes(ax)
    for s in ("left", "bottom"):
        ax.spines[s].set_linewidth(p["line_width"])
    ax.tick_params(axis="both", labelsize=FS, length=p["tick_length"], width=p["line_width"], pad=2)


def _pt(ax, x, y, marker, color, open_, s=14, z=5):
    """Filled point (white edge, as submitted 6c/8c) or open point (value at a fit bound)."""
    if open_:
        ax.scatter([x], [y], marker=marker, s=s, facecolors="white", edgecolors=color, linewidths=0.8, zorder=z + 1)
    else:
        ax.scatter([x], [y], marker=marker, s=s, facecolors=color, edgecolors="white", linewidths=0.3, zorder=z)


def _star_line(ax, x1, x2, y, p, dy):
    """Significance as on submitted page 08: a plain line, stars (8 pt) or ns (6 pt) above."""
    ax.plot([x1, x2], [y, y], color="black", lw=0.6, solid_capstyle="butt", clip_on=False, zorder=12)
    st = _stars(p)
    small = st in ("ns", "n.d.")
    ax.text((x1 + x2) / 2, y + (0.012 if not small else 0.025) * dy, st, ha="center", va="bottom",
            fontsize=LEG if small else FS, clip_on=False, linespacing=0.8)


def _yticks(ax, lo, hi, n=4):
    """Ticks inside the data range only (the space above it holds the significance lines)."""
    t = MaxNLocator(n, steps=[1, 2, 2.5, 5, 10]).tick_values(lo, hi)
    span = hi - lo
    ax.set_yticks([v for v in t if lo - 0.02 * span <= v <= hi + 0.02 * span])


def _strategy_bar(ax, x, mean, lo, hi, lw=2.4):
    ax.plot([x, x], [lo, hi], color=NULL_GREY, lw=lw, solid_capstyle="butt", zorder=2)
    if mean is not None:
        ax.scatter([x], [mean], marker="D", s=11, facecolors="white", edgecolors=NULL_GREY, linewidths=0.8, zorder=3)


def _animal_handles(animals, config, s=3.6):
    ac = config["plotting"]["animal_colors"]
    return [Line2D([0], [0], marker="o", ls="none", markerfacecolor=ac.get(a, "#888888"), markeredgecolor="white",
                   markeredgewidth=0.3, markersize=s, label=lab) for a, lab in zip(animals, abbrev(animals, config))]


def _mouse_handle(pt_style, config, line=True, s=3.6):
    return Line2D([0], [0], marker=pt_style["marker"], ls=pt_style["linestyle"] if line else "none", lw=0.6,
                  color=pt_style["color"], markerfacecolor=pt_style["color"], markeredgecolor="white",
                  markeredgewidth=0.3, markersize=s, label=_disp(config))


def _mean_handle():
    return Line2D([0], [0], color="black", marker="_", ls="none", markersize=5, markeredgewidth=1.3)


def _bound_handle():
    return (Line2D([0], [0], color="black", lw=0.5, ls=":"),
            Line2D([0], [0], marker="o", ls="none", markerfacecolor="white", markeredgecolor="#555555",
                   markeredgewidth=0.8, markersize=3.4))


def _strategy_handle():
    return (Line2D([0], [0], color=NULL_GREY, lw=2.0, solid_capstyle="butt"),
            Line2D([0], [0], marker="D", ls="none", markerfacecolor="white", markeredgecolor=NULL_GREY,
                   markeredgewidth=0.8, markersize=3.4))


def _legend_row(fig, handles, labels, y_in, ncol=None):
    """One frameless 6 pt legend row centred under the panel, its top at y_in inches."""
    W, H = fig.get_size_inches()
    return fig.legend(handles=handles, labels=labels, loc="upper center", bbox_to_anchor=(0.5, y_in / H),
                      ncol=ncol or len(handles), frameon=False, fontsize=LEG, handletextpad=0.3, columnspacing=1.0,
                      borderaxespad=0, borderpad=0, handlelength=1.6,
                      handler_map={tuple: HandlerTuple(ndivide=1, pad=0)})


def _legend_col(fig, x_in, y_in, animals, config, extra):
    """Marmoset animals (two-letter names) under a 'marmoset' heading, then (handle, label) pairs;
    top-left corner at (x_in, y_in) inches."""
    W, H = fig.get_size_inches()
    h1 = _animal_handles(animals, config)
    l1 = fig.legend(handles=h1, loc="upper left", bbox_to_anchor=(x_in / W, y_in / H), frameon=False, fontsize=LEG,
                    title="marmoset", title_fontsize=LEG, alignment="left", handletextpad=0.2, labelspacing=0.25,
                    borderaxespad=0, borderpad=0)
    if not extra:
        return (l1,)
    y2 = y_in - ((len(h1) + 1) * 0.105 + 0.06)
    l2 = fig.legend(handles=[h for h, _ in extra], labels=[t for _, t in extra], loc="upper left",
                    bbox_to_anchor=(x_in / W, y2 / H), frameon=False, fontsize=LEG, handletextpad=0.3,
                    labelspacing=0.35, borderaxespad=0, borderpad=0, handlelength=1.9,
                    handler_map={tuple: HandlerTuple(ndivide=1, pad=0)})
    return (l1, l2)


def _save(fig, out_path, extra=()):
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.01, dpi=300, bbox_extra_artists=tuple(extra) or None)
    plt.close(fig)


# ======================================================================= a
def plot_parameters_by_schedule(marm, marm_pin, marm_tests, pt_fits, pt_pin, pt_tests, practice_mouse, practice_arm,
                                arms, sched_marm, pt_style, config, out_path, bounds, marm_pairs=None):
    """Rows: marmosets (100/0, 90/10, 80/20; one line per animal) and one row per
    mouse switch group (baseline 80/20 -> switch -> return to 80/20; one line per
    mouse). Columns: alpha, beta, kappa. Open points: parameter at a fit bound. Black
    marks right of each schedule: mean +/- SEM. At the mouse return: each mouse's
    frozen-baseline-refit 95% range (thin grey bar behind its point) and the group
    mean's 95% range with its mean (wide grey bar, open diamond, right).
    Significance lines: marmosets, the paired tests between schedules (Holm across the
    three parameters); mice, switch vs baseline and return vs baseline (paired, Holm)
    and the return vs the frozen baseline strategy (empirical p of the group mean).

    marm: DataFrame (condition, Animal_Name, alpha, beta, kappa); marm_pin: set of
    (condition, animal, parameter) at a bound; marm_tests: {pair_label: {p: paired}},
    in the order of marm_pairs ([[schedule_a, schedule_b], ...]; if None, parsed from the
    labels "a/b → c/d"). pt_fits: {"baseline"|"switch"|"return": DataFrame indexed by
    mouse}; pt_pin: set of (phase, mouse, parameter); pt_tests: {arm: {comparison: {p:
    paired}}}; practice_mouse / practice_arm: rl_by_schedule.practice_control outputs."""
    ac = config["plotting"]["animal_colors"]
    disp = _disp(config)
    animals = sort_animals(sorted(marm["Animal_Name"].unique()), config["plotting"]["animal_order"])
    if marm_pairs is None:
        marm_pairs = [[s.strip().replace("/", "-") for s in lab.split("→")] for lab in marm_tests]
    xs = {c: i for i, c in enumerate(sched_marm)}
    arm_list = list(arms)
    nrow = 1 + len(arm_list)
    col, mk = pt_style["color"], pt_style["marker"]

    fig = _blk(config, "a")
    W, H = fig.get_size_inches()
    L, WA, GAP = 0.80, 1.80, 0.52
    HA, STEP = 1.25, 1.74
    B0 = 0.80
    lefts = [L + j * (WA + GAP) for j in range(3)]
    bottoms = [B0 + (nrow - 1 - i) * STEP for i in range(nrow)]
    axes = np.array([[_ax(fig, lefts[j], bottoms[i], WA, HA) for j in range(3)] for i in range(nrow)])
    XM = 0.28      # mean +/- SEM offset
    XF = 2.56      # frozen-strategy group bar at the mouse return
    rows, grows, srows = [], [], []
    col_vals = {p: [] for p in PAR}

    # ---- marmosets
    for j, p in enumerate(PAR):
        ax = axes[0, j]
        for k, a in enumerate(animals):
            d = marm[marm["Animal_Name"] == a].set_index("condition").reindex(sched_marm)
            off = (k - (len(animals) - 1) / 2) * 0.045
            c_ = ac.get(a, "#888888")
            ax.plot([xs[c] + off for c in sched_marm], d[p], color=c_, lw=0.8, alpha=0.8, zorder=3)
            for c in sched_marm:
                _pt(ax, xs[c] + off, d.loc[c, p], "o", c_, (c, a, p) in marm_pin, s=14)
                rows.append({"row": "marmoset", "parameter": p, "schedule": c, "phase": c, "Animal_Name": a,
                             "value": d.loc[c, p], "at_fit_bound": (c, a, p) in marm_pin})
        m = marm.pivot(index="Animal_Name", columns="condition", values=p)[sched_marm]
        col_vals[p] += list(m.to_numpy().ravel())
        sem = (m.std(ddof=1) / np.sqrt(len(m))).to_numpy()
        mean_with_error(ax, [xs[c] + XM for c in sched_marm], m.mean().to_numpy(), sem, colors="black", width=0.15,
                        capsize=3, lw=MEAN_LW)
        col_vals[p] += list(m.mean().to_numpy() + sem)
        for c in sched_marm:
            grows.append({"row": "marmoset", "parameter": p, "schedule": c, "mean": m[c].mean(),
                          "sem": m[c].std(ddof=1) / np.sqrt(len(m)), "n_animals": int(m[c].notna().sum())})
        ax.set_xticks(range(len(sched_marm)))
        ax.set_xticklabels([_sched(c) for c in sched_marm])
        ax.set_xlim(-0.35, len(sched_marm) - 1 + 0.5)

    # ---- mouse switch groups
    for i, arm in enumerate(arm_list):
        mice = sorted(arms[arm])
        jit = dict(zip(mice, np.linspace(-0.12, 0.12, len(mice))))
        for j, p in enumerate(PAR):
            ax = axes[1 + i, j]
            Y = []
            for m_ in mice:
                ys = [pt_fits["baseline"].loc[m_, p], pt_fits["switch"].loc[m_, p], pt_fits["return"].loc[m_, p]]
                Y.append(ys)
                x3 = np.arange(3) + jit[m_]
                lo, hi = practice_mouse[m_][p]["null_ci95"]
                col_vals[p] += [lo, hi] + list(ys)
                ax.plot([x3[2], x3[2]], [lo, hi], color=NULL_GREY, lw=1.0, solid_capstyle="butt", alpha=0.8, zorder=1)
                ax.plot(x3, ys, color=col, lw=0.5, alpha=0.45, ls=pt_style["linestyle"], zorder=2)
                for x, y, ph in zip(x3, ys, ("baseline", "switch", "return")):
                    _pt(ax, x, y, mk, col, (ph, m_, p) in pt_pin, s=11)
                    rows.append({"row": f"{disp}, {arm} group", "parameter": p,
                                 "schedule": arm if ph == "switch" else "80-20", "phase": ph, "Animal_Name": m_,
                                 "value": y, "at_fit_bound": (ph, m_, p) in pt_pin,
                                 "frozen_baseline_refit_ci95_low": lo if ph == "return" else np.nan,
                                 "frozen_baseline_refit_ci95_high": hi if ph == "return" else np.nan})
            Y = np.array(Y, float)
            sem = Y.std(0, ddof=1) / np.sqrt(len(Y))
            mean_with_error(ax, np.arange(3) + XM, Y.mean(0), sem, colors="black", width=0.15, capsize=3, lw=MEAN_LW)
            col_vals[p] += list(Y.mean(0) + sem)
            pa = practice_arm[arm][p]
            _strategy_bar(ax, XF, pa["null_group_mean"], *pa["null_group_ci95"])
            col_vals[p] += list(pa["null_group_ci95"])
            for k, ph in enumerate(("baseline", "switch", "return")):
                grows.append({"row": f"{disp}, {arm} group", "parameter": p,
                              "schedule": arm if ph == "switch" else "80-20",
                              "phase": ph, "mean": Y[:, k].mean(), "sem": Y[:, k].std(ddof=1) / np.sqrt(len(Y)),
                              "n_animals": len(Y),
                              "frozen_baseline_refit_group_mean": pa["null_group_mean"] if ph == "return" else np.nan,
                              "frozen_baseline_refit_group_ci95_low": pa["null_group_ci95"][0] if ph == "return" else np.nan,
                              "frozen_baseline_refit_group_ci95_high": pa["null_group_ci95"][1] if ph == "return" else np.nan,
                              "p_return_vs_frozen_baseline": pa["p_two_sided_group"] if ph == "return" else np.nan})
            ax.set_xticks(range(3))
            ax.set_xticklabels(["80/20\nbaseline", f"{_sched(arm)}\nswitch", "80/20\nreturn"], linespacing=1.0)
            ax.set_xlim(-0.35, XF + 0.2)

    # ---- shared y per column, significance lines above the data
    for j, p in enumerate(PAR):
        v = np.asarray(col_vals[p], float)
        lo, hi = np.nanmin(v), np.nanmax(v)
        if p == "alpha":
            hi = max(hi, bounds["alpha"][1])
        span = hi - lo
        y1, y2 = hi + 0.09 * span, hi + 0.25 * span
        for i in range(nrow):
            ax = axes[i, j]
            ax.set_ylim(lo - 0.05 * span, hi + 0.40 * span)
            _yticks(ax, lo, hi)
            if p == "alpha":
                ax.axhline(bounds["alpha"][1], color="black", lw=0.5, ls=":", zorder=0)
        # marmosets
        ax = axes[0, j]
        for (a_, b_), (lab, t) in zip(marm_pairs, marm_tests.items()):
            i0, i1 = sorted((xs[a_], xs[b_]))
            adj = i1 - i0 == 1
            pv = t[p].get("p_holm")
            _star_line(ax, i0 + (0.06 if adj else 0), i1 - (0.06 if adj else 0), y1 if adj else y2, pv, span)
            srows.append({"row": "marmoset", "parameter": p, "comparison": f"{_sched(a_)} vs {_sched(b_)}",
                          "test": "paired t-test across marmosets, Holm-corrected across alpha, beta, kappa",
                          "p": pv, "stars": _stars(pv), "drawn": True})
        # mice
        for i, arm in enumerate(arm_list):
            ax = axes[1 + i, j]
            t = pt_tests[arm]
            pa = practice_arm[arm][p]
            draw = [("switch_vs_baseline", 0.06, 0.94, y1), ("return_vs_baseline", 0.0, 2.0, y2)]
            for key, x0, x1, yy in draw:
                pv = t[key][p].get("p_holm")
                _star_line(ax, x0, x1, yy, pv, span)
                srows.append({"row": f"{disp}, {arm} group", "parameter": p, "comparison": key.replace("_", " "),
                              "test": "paired t-test across mice, Holm-corrected across alpha, beta, kappa",
                              "p": pv, "stars": _stars(pv), "drawn": True})
            for key in t:
                if key not in dict((d[0], 1) for d in draw):
                    pv = t[key][p].get("p_holm")
                    srows.append({"row": f"{disp}, {arm} group", "parameter": p, "comparison": key.replace("_", " "),
                                  "test": "paired t-test across mice, Holm-corrected across alpha, beta, kappa",
                                  "p": pv, "stars": _stars(pv), "drawn": False})
            pv = pa["p_two_sided_group"]
            _star_line(ax, 2.06, XF + 0.04, y1, pv, span)
            srows.append({"row": f"{disp}, {arm} group", "parameter": p,
                          "comparison": "return vs frozen baseline strategy (group mean)",
                          "test": "two-sided empirical p of the observed return group mean against the frozen "
                                  "baseline refits' group means; "
                                  f"{pa['n_mice_outside_own_ci95']}/{pa['n_mice']} mice outside their own 95% range",
                          "p": pv, "stars": _stars(pv), "drawn": True})

    for ax in axes.ravel():
        _finish(ax, config)
    for j, p in enumerate(PAR):
        axes[0, j].set_title(PAR_LAB[p], fontsize=FS, pad=4)
    row_names = ["marmoset"] + [f"{disp}\n{_sched(arm)} group" for arm in arm_list]
    texts = []
    for i in range(nrow):
        axes[i, 0].set_ylabel("fitted value", fontsize=FS, labelpad=2)
        texts += [fig.text(0.06 / W, (bottoms[i] + HA / 2) / H, row_names[i], rotation=90, ha="left", va="center",
                 fontsize=FS, linespacing=1.1)]

    h = _animal_handles(animals, config)
    labs = [x.get_label() for x in h]
    h += [_mouse_handle(pt_style, config), _mean_handle(), _bound_handle(), _strategy_handle()]
    labs += [disp, "mean ± s.e.m.", "at the fit bound (open)", "frozen baseline strategy refitted (mean, 95%)"]
    leg = _legend_row(fig, h, labs, 0.17)
    record(out_path, pd.DataFrame(rows), suffix="animal_values",
           note="One row per (row, parameter, phase/schedule, animal): fitted sticky Q-learning parameter (dots/lines); "
                "at_fit_bound = open point (the fitted value is the bound, i.e. a lower bound on the parameter); mouse "
                "(this study) return rows give the mouse's frozen-baseline-refit 95% range (thin grey bars)")
    record(out_path, pd.DataFrame(grows), suffix="group_means",
           note="One row per (row, parameter, phase/schedule): mean and SEM across animals (black marks); at the mouse "
                "return, the frozen-baseline refit distribution of the group mean (95% range, wide grey bar; mean, open "
                "diamond) and its empirical p")
    record(out_path, pd.DataFrame(srows), suffix="significance",
           note="One row per (row, parameter, comparison): p value already computed by the notebook and its stars "
                "(ns p >= 0.05, * < 0.05, ** < 0.01, *** < 0.001); drawn = shown as a line with stars on the panel")
    _save(fig, out_path, [leg] + texts)


# ======================================================================= b
def plot_recovery(by_animal, summary, schedules, pt_style, config, out_path, bounds, cross_label=None):
    """Rows: alpha, beta, kappa. Columns: schedules (100/0 -> 70/30). x = generating
    value (the animal's fit at that schedule, simulated on its own sessions), y =
    mean recovered value over simulations with its 95% range; identity line (dotted).
    Marmosets in their colours (circles), mice of this study in the cohort's colour and
    marker. Rows of `by_animal` with source == "cross" (marmoset 80/20 fits simulated on
    100/0 sessions) are drawn as open circles. The per-schedule summaries (refits at a
    bound, median |recovered - generating|) are written to Source Data, not on the panel."""
    ac = config["plotting"]["animal_colors"]
    disp = _disp(config)
    nc = len(schedules)
    fig = _blk(config, "b")
    W, H = fig.get_size_inches()
    L, WA, GAP = 0.80, 1.36, 0.32
    HA, STEP, B0 = 1.27, 1.56, 0.74
    lefts = [L + j * (WA + GAP) for j in range(nc)]
    bottoms = [B0 + (2 - i) * STEP for i in range(3)]
    rows, srows, texts = [], [], []
    for j, c in enumerate(schedules):
        for i, p in enumerate(PAR):
            ax = _ax(fig, lefts[j], bottoms[i], WA, HA)
            d = by_animal[by_animal["schedule"] == c]
            vals = []
            for _, r in d.iterrows():
                is_m = r["group"] == "marmoset"
                color = ac.get(r["Animal_Name"], "#888888") if is_m else pt_style["color"]
                marker = "o" if is_m else pt_style["marker"]
                open_ = r["source"] == "cross"
                x, y = r[f"gen_{p}"], r[f"rec_{p}_mean"]
                ax.plot([x, x], [r[f"rec_{p}_ci95_low"], r[f"rec_{p}_ci95_high"]], color=color, lw=0.5, alpha=0.7,
                        zorder=3)
                _pt(ax, x, y, marker, color, open_, s=12 if is_m else 9)
                vals += [x, r[f"rec_{p}_ci95_low"], r[f"rec_{p}_ci95_high"]]
                rows.append({"schedule": c, "parameter": p, "group": r["group"], "source": r["source"],
                             "phase": r.get("phase", ""), "Animal_Name": r["Animal_Name"], "generating": x,
                             "recovered_mean": y, "recovered_ci95_low": r[f"rec_{p}_ci95_low"],
                             "recovered_ci95_high": r[f"rec_{p}_ci95_high"], "n_sims": r["n_sims"],
                             "frac_refits_at_bound": r[f"frac_rec_{p}_at_bound"]})
            lo, hi = np.nanmin(vals), np.nanmax(vals)
            pad = 0.08 * (hi - lo + 1e-3)
            lim = (lo - pad, hi + pad)
            ax.plot(lim, lim, color="black", lw=0.5, ls=":", zorder=1)
            ax.set_xlim(lim); ax.set_ylim(lim)
            ax.xaxis.set_major_locator(MaxNLocator(3, steps=[1, 2, 2.5, 5, 10]))
            ax.yaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 2.5, 5, 10]))
            if p == "alpha":
                ax.axhline(bounds["alpha"][1], color="#999999", lw=0.4, ls="--", zorder=0)
            for g in ("marmoset", "mouse_pt2026"):
                for src in ("own", "cross"):
                    k = f"{g}|{c}|{src}"
                    if k in summary:
                        s = summary[k]
                        srows.append({"schedule": c, "parameter": p, "group": "marmoset" if g == "marmoset" else disp,
                                      "source": src, "frac_refits_at_bound": s[p]["frac_refits_at_bound"],
                                      "median_abs_error": s[p]["median_abs_error"]})
            if i == 0:
                ax.set_title(_sched(c), fontsize=FS, pad=4)
            if i == 2:
                ax.set_xlabel("fitted value", fontsize=FS, labelpad=2)
            if j == 0:
                ax.set_ylabel("recovered value", fontsize=FS, labelpad=2)
                texts.append(fig.text(0.06 / W, (bottoms[i] + HA / 2) / H, PAR_LAB[p], rotation=90, ha="left",
                                      va="center", fontsize=FS))
            _finish(ax, config)
    animals = sort_animals(sorted(by_animal.loc[by_animal["group"] == "marmoset", "Animal_Name"].unique()),
                           config["plotting"]["animal_order"])
    h = _animal_handles(animals, config)
    labs = [x.get_label() for x in h]
    h += [_mouse_handle(pt_style, config, line=False)]
    labs += [disp]
    if cross_label:
        h += [Line2D([0], [0], marker="o", ls="none", markerfacecolor="white", markeredgecolor="#555555",
                     markeredgewidth=0.8, markersize=3.4)]
        labs += [f"marmoset, {cross_label}"]
    h += [Line2D([0], [0], color="#555555", lw=0.5)]
    labs += ["recovered: mean, 95% range"]
    h += [Line2D([0], [0], color="black", lw=0.5, ls=":"), Line2D([0], [0], color="#999999", lw=0.5, ls="--")]
    labs += ["identity", "fit bound (α)"]
    leg = _legend_row(fig, h, labs, 0.17)
    record(out_path, pd.DataFrame(rows),
           note="One row per (schedule, parameter, animal, source): generating value (the animal's fit at that schedule, "
                "or for source=cross its 80-20 fit) simulated on the animal's own sessions of the schedule and refitted; "
                "mean and 95% range of the recovered value over simulations; fraction of refits at a fit bound")
    record(out_path, pd.DataFrame(srows), suffix="summary",
           note="One row per (schedule, parameter, group, source): share of refits at a fit bound and median |recovered - "
                "generating| over animals (previously printed on the panel)")
    _save(fig, out_path, [leg] + texts)


# ======================================================================= c
def plot_alpha_profile(prof, schedules, config, out_path, threshold=1.92, ymax=20.0):
    """One axis per schedule: profile negative log-likelihood of alpha (beta, kappa
    re-optimised) minus its minimum, one line per marmoset; dotted line at
    `threshold` (approximate 95% profile interval). Values above `ymax` are clipped
    at the top edge (top tick labelled '≥ ymax')."""
    ac = config["plotting"]["animal_colors"]
    animals = sort_animals(sorted(prof["Animal_Name"].unique()), config["plotting"]["animal_order"])
    fig = _blk(config, "c")
    W, H = fig.get_size_inches()
    L, WA, GAP = 0.62, 1.78, 0.22
    B, HA = 0.42, 1.56
    for k, c in enumerate(schedules):
        ax = _ax(fig, L + k * (WA + GAP), B, WA, HA)
        for a in animals:
            g = prof[(prof["condition"] == c) & (prof["Animal_Name"] == a)].sort_values("alpha")
            ax.plot(g["alpha"], np.minimum(g["delta_nll"], ymax), color=ac.get(a, "#888888"), lw=0.8, marker="o",
                    ms=2.2, mec="white", mew=0.2, zorder=3)
        ax.axhline(threshold, color="black", lw=0.5, ls=":", zorder=1)
        ax.set_ylim(-0.6, ymax * 1.04)
        ax.set_xlim(prof["alpha"].min() - 0.03, 1.03)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        yt = np.arange(0, ymax + 1e-9, 5)
        ax.set_yticks(yt)
        if k == 0:
            ax.set_yticklabels([f"{v:g}" if v < ymax else f"≥{v:g}" for v in yt])
            ax.set_ylabel("Δ negative log-likelihood", fontsize=FS, labelpad=2)
        else:
            ax.set_yticklabels([])
        ax.set_title(_sched(c), fontsize=FS, pad=4)
        ax.set_xlabel("learning rate (α)", fontsize=FS, labelpad=2)
        _finish(ax, config)
    legs = _legend_col(fig, L + 3 * WA + 2 * GAP + 0.18, B + HA, animals, config,
                       [(Line2D([0], [0], color="black", lw=0.5, ls=":"), f"95% profile\ninterval (Δ = {threshold:g})")])
    record(out_path, prof[["condition", "Animal_Name", "alpha", "beta", "kappa", "nll", "fit_nll", "delta_nll"]],
           note="One row per (schedule, marmoset, alpha on the grid): beta and kappa re-optimised at that fixed alpha, "
                "negative log-likelihood and its difference from the minimum (lines; drawn clipped at "
                f"{ymax:g}; dotted = {threshold:g}, approximate 95% profile interval)")
    _save(fig, out_path, legs)


# ======================================================================= d (added 2026-11-24, RA16)
def plot_alpha_vs_frozen_strategy(rows_spec, pt_style, config, out_path, bound_hi, bound_tol=1e-3):
    """Panel d: the learning rate each animal shows at each schedule (points and lines as in a;
    black marks = mean +/- SEM) against the learning rate obtained by refitting the same model
    to the animal's frozen choice strategy simulated on its own sessions (RA16; grey band = 95%
    CI across animals of the refit mean, grey dashed line and open diamonds = its mean). One
    axis per row of a: marmosets, then the mouse switch groups. Significance lines: the
    animals' change between two schedules vs the frozen strategy's change (paired p).

    rows_spec: list of dicts with title (one line; wrapped after ", " on the panel), xlabels,
    phases (column keys), real (DataFrame animals x phases), refit (DataFrame animals x phases,
    mean over simulations), is_marmoset, steps (list of (label, i0, i1, p): a line from phase
    i0 to phase i1 with the stars of p)."""
    ac = config["plotting"]["animal_colors"]
    disp = _disp(config)
    n_ax = len(rows_spec)
    fig = _blk(config, "d")
    W, H = fig.get_size_inches()
    L, WA, GAP = 0.55, 1.73, 0.22
    B, HA = 0.56, 1.67
    axes = [_ax(fig, L + k * (WA + GAP), B, WA, HA) for k in range(n_ax)]
    rows, grows, srows, allv = [], [], [], [bound_hi]
    for ax, r in zip(axes, rows_spec):
        ph = r["phases"]; x = np.arange(len(ph)); real, refit = r["real"][ph], r["refit"][ph]
        animals = list(real.index)
        n = len(animals)
        for k, a in enumerate(animals):
            off = (k - (n - 1) / 2) * (0.045 if r["is_marmoset"] else 0.03)
            color = ac.get(a, "#888888") if r["is_marmoset"] else pt_style["color"]
            marker = "o" if r["is_marmoset"] else pt_style["marker"]
            ax.plot(x + off, real.loc[a].values, color=color, lw=0.8 if r["is_marmoset"] else 0.5,
                    alpha=0.8 if r["is_marmoset"] else 0.45, ls="-" if r["is_marmoset"] else pt_style["linestyle"],
                    zorder=3)
            for xi, (p_, v) in zip(x + off, real.loc[a].items()):
                _pt(ax, xi, v, marker, color, v >= bound_hi - bound_tol, s=14 if r["is_marmoset"] else 11)
                rows.append({"panel": r["title"], "phase": p_, "Animal_Name": a, "alpha_animal": float(v),
                             "alpha_frozen_strategy_refit": float(refit.loc[a, p_]), "at_fit_bound": bool(v >= bound_hi - bound_tol)})
            allv += list(real.loc[a].values)
        m, se = refit.mean(), refit.std(ddof=1) / np.sqrt(n)
        ax.fill_between(x, (m - 1.96 * se).values, (m + 1.96 * se).values, color=NULL_GREY, alpha=0.45, lw=0, zorder=1)
        ax.plot(x, m.values, ls="--", color=NULL_GREY, lw=1.0, zorder=2)
        ax.scatter(x, m.values, marker="D", s=11, facecolors="white", edgecolors=NULL_GREY, linewidths=0.8, zorder=2.5)
        allv += list((m - 1.96 * se).values) + list((m + 1.96 * se).values)
        rm, rse = real.mean(), real.std(ddof=1) / np.sqrt(n)
        mean_with_error(ax, x + 0.3, rm.to_numpy(), rse.to_numpy(), colors="black", width=0.15, capsize=3, lw=MEAN_LW)
        allv += list((rm + rse).values)
        for p_ in ph:
            grows.append({"panel": r["title"], "phase": p_, "n_animals": n, "alpha_animal_mean": float(rm[p_]),
                          "alpha_animal_sem": float(rse[p_]), "alpha_refit_mean": float(m[p_]),
                          "alpha_refit_ci95_low": float(m[p_] - 1.96 * se[p_]), "alpha_refit_ci95_high": float(m[p_] + 1.96 * se[p_])})
        ax.axhline(bound_hi, color="black", lw=0.5, ls=":", zorder=0)
        ax.set_xticks(x); ax.set_xticklabels(r["xlabels"], linespacing=1.0)
        ax.set_xlim(-0.35, len(ph) - 1 + 0.5)
        ax.set_title(r["title"].replace(", ", "\n"), fontsize=FS, pad=4, linespacing=1.1)
    lo, hi = np.nanmin(allv), np.nanmax(allv)
    span = hi - lo
    y1, y2 = hi + 0.09 * span, hi + 0.25 * span
    for k, (ax, r) in enumerate(zip(axes, rows_spec)):
        ax.set_ylim(lo - 0.05 * span, hi + 0.40 * span)
        _yticks(ax, lo, hi)
        if k:
            ax.set_yticklabels([])
        for lab, i0, i1, pv in r["steps"]:
            i0, i1 = sorted((i0, i1))
            adj = i1 - i0 == 1
            _star_line(ax, i0 + (0.06 if adj else 0), i1 - (0.06 if adj else 0), y1 if adj else y2, pv, span)
            srows.append({"panel": r["title"], "comparison": lab, "from_phase": r["phases"][i0],
                          "to_phase": r["phases"][i1],
                          "test": "paired t-test across animals: animal's change vs its frozen-strategy refit's change",
                          "p": pv, "stars": _stars(pv), "drawn": True})
        _finish(ax, config)
    axes[0].set_ylabel(PAR_LAB["alpha"], fontsize=FS, labelpad=2)
    animals_m = sort_animals([a for r in rows_spec if r["is_marmoset"] for a in r["real"].index],
                             config["plotting"]["animal_order"])
    extra = [(_mouse_handle(pt_style, config), disp), (_mean_handle(), "mean ± s.e.m."),
             ((Patch(facecolor=NULL_GREY, alpha=0.45, edgecolor="none"),
               Line2D([0], [0], color=NULL_GREY, ls="--", lw=1.0),
               Line2D([0], [0], marker="D", ls="none", markerfacecolor="white", markeredgecolor=NULL_GREY,
                      markeredgewidth=0.8, markersize=3.4)), "frozen strategy,\nrefitted (mean, 95% CI)"),
             (_bound_handle(), "at the fit bound (open)")]
    legs = _legend_col(fig, L + n_ax * WA + (n_ax - 1) * GAP + 0.15, B + HA + 0.25, animals_m, config, extra)
    record(out_path, pd.DataFrame(rows), suffix="animal_values",
           note="One row per (panel, phase/schedule, animal): the animal's fitted learning rate (as in panel a) and the mean "
                "over 30 simulations of the learning rate refitted to its frozen choice strategy (fitted at 80/20 for "
                "marmosets, at baseline 80/20 for mice) simulated on its own sessions at that schedule (RA16)")
    record(out_path, pd.DataFrame(grows), suffix="group_means",
           note="One row per (panel, phase/schedule): animals' mean and SEM; frozen-strategy refit mean and 95% CI across animals")
    record(out_path, pd.DataFrame(srows), suffix="significance",
           note="One row per (panel, comparison): p value already computed in RA16 (animal's change between two "
                "schedules vs its frozen-strategy refit's change, paired) and its stars (ns p >= 0.05, * < 0.05, "
                "** < 0.01, *** < 0.001), drawn as a line with stars")
    _save(fig, out_path, legs)
