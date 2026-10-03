#!/usr/bin/env python3
"""Section 2 (mouse) cross-species comparison figures S2_05, S2_05b, S2_06, S2_07, S2_08.

All inputs are the already-computed CSVs of
  analyses/RA6_9010_vs_8020/            (paired deltas, axis points, performance)
  cross_species_comparison/outputs/marmoset_thresholds/  (sticky Q-learning fits)
  cross_species_comparison/matched_volatility_cohort1/   (WCL performance)
Nothing is recomputed from trial data; means/SEMs are taken over the per-animal rows
exactly as the RA6 notebook does (ddof=1 SEM) and cross-checked against
RA6_9010_vs_8020/manifest.json.  The delta-plot style follows the author-approved
`plotting.plot_state_delta_by_arm` (one dot per animal, mean +/- SEM bar, deltas plotted
directly, zero line), rebuilt at poster scale.

Re-run:  python3 build_section2_comparison.py [--ra6 DIR] [--xsp DIR] [--out DIR]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.transforms as mtransforms

POSTER_DIR = "/Users/kevinmastro/Documents/Github/marmoset_decision_making/analyses/poster_2026_states_lifespan"
sys.path.insert(0, POSTER_DIR)
import poster_style as ps  # noqa: E402

REPO = Path("/Users/kevinmastro/Documents/Github/marmoset_decision_making")
RA6_DEFAULT = REPO / "analyses" / "RA6_9010_vs_8020"
XSP_DEFAULT = REPO / "cross_species_comparison"
OUT_DEFAULT = Path(POSTER_DIR) / "section2_mouse" / "figures"

ARROW = "→"
DELTA = "Δ"
MARM = ps.SPECIES_COLORS["marmoset"]
MOUSE = ps.SPECIES_COLORS["mouse"]
COND_X = {"100-0": 0, "90-10": 1, "80-20": 2, "70-30": 3}


def sem(v):
    v = np.asarray(v, float)
    return v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0


# ----------------------------------------------------------------------------
# Shared delta-by-arm drawing (poster-scale port of plotting.plot_state_delta_by_arm)
# ----------------------------------------------------------------------------
def draw_delta_arms(ax, arms, state_col, rng, show_means=True):
    """arms: list of dicts with keys delta_df, id_col, species_color, animal_colors, tick."""
    x = np.arange(len(arms))
    out = []
    for xi, arm in zip(x, arms):
        d = arm["delta_df"]
        vals = d[state_col].values.astype(float)
        m, s = vals.mean(), sem(vals)
        c = arm["species_color"]
        ax.bar(xi, m, width=0.6, color=c, alpha=0.28, edgecolor=c, linewidth=2.0, zorder=2)
        ax.errorbar(xi, m, yerr=s, color=c, capsize=7, elinewidth=2.0, capthick=2.0, zorder=3)
        jitter = rng.normal(0, 0.07, len(vals))
        dot_cols = [arm["animal_colors"].get(i, ps.GREY) for i in d[arm["id_col"]]]
        ax.scatter(xi + jitter, vals, c=dot_cols, edgecolor="black", linewidth=0.8, s=120,
                   alpha=0.95, zorder=4)
        if show_means:
            trans = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
            ax.text(xi, 0.985, f"{m:+.3f}", transform=trans, ha="center", va="top",
                    fontsize=ps.FS_ANNOT, color=c, fontweight="bold")
        out.append(dict(mean=float(m), sem=float(s), n=int(len(vals)),
                        n_neg=int((vals < 0).sum()), n_pos=int((vals > 0).sum())))
    ax.axhline(0, color=ps.GREY, linewidth=1.2, zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels([a["tick"] for a in arms])
    ax.set_xlim(-0.6, len(arms) - 0.4)
    # species group label centred under each run of same-species arms
    trans = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
    i = 0
    while i < len(arms):
        j = i
        while j + 1 < len(arms) and arms[j + 1]["species"] == arms[i]["species"]:
            j += 1
        ax.text((i + j) / 2, -0.28, arms[i]["species"], transform=trans, ha="center", va="top",
                fontsize=ps.FS_LABEL, fontweight="bold", color=arms[i]["species_color"])
        i = j + 1
    ps.despine(ax)
    return out


def animal_legends(fig, x_anchor, y_top):
    """Two stacked legends (marmoset names, mouse ids) to the right of the axes."""
    hm = [Line2D([0], [0], marker="o", linestyle="none", markersize=11, markerfacecolor=ps.MARMOSET_COLORS[a],
                 markeredgecolor="black", markeredgewidth=0.8, label=a) for a in ps.MARMOSET_COHORT]
    hmo = [Line2D([0], [0], marker="o", linestyle="none", markersize=11, markerfacecolor=ps.BERON_MOUSE_COLORS[a],
                  markeredgecolor="black", markeredgewidth=0.8, label=a) for a in sorted(ps.BERON_MOUSE_COLORS)]
    l1 = fig.legend(handles=hm, title="Marmoset (n = 5)", loc="upper left", bbox_to_anchor=(x_anchor, y_top),
                    handletextpad=0.4, labelspacing=0.35, borderaxespad=0, alignment="left")
    l1.get_title().set_color(MARM)
    l1.get_title().set_fontweight("bold")
    l2 = fig.legend(handles=hmo, title="Beron mouse (n = 6)", loc="upper left",
                    bbox_to_anchor=(x_anchor, y_top - 0.42), handletextpad=0.4, labelspacing=0.35, borderaxespad=0,
                    alignment="left")
    l2.get_title().set_color(MOUSE)
    l2.get_title().set_fontweight("bold")
    # NB: fig.legend() already registers both legends on the figure; do not add_artist() again
    # (that duplicated every text/marker of l1 in the SVG).
    return l1, l2


# ----------------------------------------------------------------------------
# S2_05 / S2_05b
# ----------------------------------------------------------------------------
def load_arms(ra6: Path):
    d_m1 = pd.read_csv(ra6 / "paired_marmoset_1000_9010_deltas.csv")
    d_m2 = pd.read_csv(ra6 / "paired_marmoset_9010_8020_deltas.csv")
    d_o1 = pd.read_csv(ra6 / "paired_mouse_9010_8020_deltas.csv")
    d_o2 = pd.read_csv(ra6 / "paired_mouse_8020_7030_deltas.csv")
    arms = [
        dict(key="marmoset_1000_9010", species="Marmoset", tick=f"100-0\n{ARROW} 90-10", delta_df=d_m1,
             id_col="Animal_Name", species_color=MARM, animal_colors=ps.MARMOSET_COLORS),
        dict(key="marmoset_9010_8020", species="Marmoset", tick=f"90-10\n{ARROW} 80-20", delta_df=d_m2,
             id_col="Animal_Name", species_color=MARM, animal_colors=ps.MARMOSET_COLORS),
        dict(key="mouse_9010_8020", species="Beron mouse", tick=f"90-10\n{ARROW} 80-20", delta_df=d_o1,
             id_col="Mouse", species_color=MOUSE, animal_colors=ps.BERON_MOUSE_COLORS),
        dict(key="mouse_8020_7030", species="Beron mouse", tick=f"80-20\n{ARROW} 70-30", delta_df=d_o2,
             id_col="Mouse", species_color=MOUSE, animal_colors=ps.BERON_MOUSE_COLORS),
    ]
    return arms


def build_s2_05(ra6: Path, out: Path, seed=42):
    arms = load_arms(ra6)
    rng = np.random.default_rng(seed)
    fig = plt.figure(figsize=(10.5, 6.0))
    ax = fig.add_axes([0.11, 0.26, 0.60, 0.63])
    stats = draw_delta_arms(ax, arms, "Exploitation", rng)
    ax.set_ylabel(f"{DELTA} Exploitation occupancy")
    ax.set_title("Exploitation falls at every uncertainty step", pad=14)
    ax.set_ylim(-0.17, 0.015)
    ax.set_yticks([-0.15, -0.10, -0.05, 0.0])
    animal_legends(fig, 0.745, 0.89)
    path = out / "S2_05_exploitation_delta_four_arms.svg"
    ps.save(fig, path)
    ps.assert_text_is_text(path)
    plt.close(fig)
    return path, {a["key"]: s for a, s in zip(arms, stats)}


def build_s2_05b(ra6: Path, out: Path, seed=42):
    arms = load_arms(ra6)
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 6.0), sharey=True)
    panels = [("Bias_Total", "Side bias (Left + Right)"), ("Directed Exploration", "Directed exploration")]
    stats = {}
    for ax, (col, title) in zip(axes, panels):
        stats[col] = {a["key"]: s for a, s in zip(arms, draw_delta_arms(ax, arms, col, rng))}
        ax.set_title(title, pad=14)
    axes[0].set_ylabel(f"{DELTA} occupancy (proportion of trials)")
    axes[0].set_ylim(-0.13, 0.175)
    handles = [Patch(facecolor=MARM, alpha=0.5, edgecolor=MARM, linewidth=2, label="Marmoset (n = 5)"),
               Patch(facecolor=MOUSE, alpha=0.5, edgecolor=MOUSE, linewidth=2, label="Beron mouse (n = 6)")]
    axes[1].legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.02, 0.0))
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.25, top=0.86, wspace=0.12)
    path = out / "S2_05b_bias_directed_delta_four_arms.svg"
    ps.save(fig, path)
    ps.assert_text_is_text(path)
    plt.close(fig)
    return path, stats


# ----------------------------------------------------------------------------
# S2_06 axis scatter
# ----------------------------------------------------------------------------
def build_s2_06(ra6: Path, out: Path):
    pts = pd.read_csv(ra6 / "mouse_vs_marmoset_axis_points.csv")
    L_MARM = "Marmoset"
    L_BER = f"Beron mouse (90-10{ARROW}80-20)"
    L_BER73 = f"Beron mouse (80-20{ARROW}70-30)"
    L_WCL = "WCL cohort"
    style = {
        L_MARM: dict(marker=ps.SPECIES_MARKERS["marmoset"], color=MARM, mfc=MARM, label="Marmoset (n = 5)"),
        L_BER: dict(marker=ps.SPECIES_MARKERS["mouse"], color=MOUSE, mfc=MOUSE,
                    label=f"Beron mouse (n = 6)\n90-10 {ARROW} 80-20"),
        L_BER73: dict(marker="^", color=MOUSE, mfc=MOUSE, label=f"Beron mouse\n80-20 {ARROW} 70-30"),
        L_WCL: dict(marker=ps.SPECIES_MARKERS["mouse"], color=MOUSE, mfc="white",
                    label=f"WCL mouse (n = 7)\n90-10 {ARROW} 80-20"),
    }
    fig = plt.figure(figsize=(10.5, 7.2))
    ax = fig.add_axes([0.11, 0.13, 0.55, 0.80])
    lo = min(pts["x"].min(), pts["y"].min()) - 0.02
    hi = max(pts["x"].max(), pts["y"].max()) + 0.02
    ax.plot([lo, hi], [lo, hi], "--", color=ps.GREY, linewidth=1.8, zorder=0)
    ax.axhline(0, color=ps.LIGHT_GREY, linewidth=1.2, zorder=0)
    ax.axvline(0, color=ps.LIGHT_GREY, linewidth=1.2, zorder=0)

    # 70-30 arrows: same mouse, 90-10->80-20 point -> 80-20->70-30 point (as in RA6 figure)
    g_from = pts[pts["label"] == L_BER].set_index("id")
    g_to = pts[pts["label"] == L_BER73].set_index("id")
    for ident in g_from.index.intersection(g_to.index):
        ax.annotate("", xy=(g_to.loc[ident, "x"], g_to.loc[ident, "y"]),
                    xytext=(g_from.loc[ident, "x"], g_from.loc[ident, "y"]),
                    arrowprops=dict(arrowstyle="-|>", color=MOUSE, alpha=0.4, linewidth=1.4,
                                    shrinkA=7, shrinkB=7, mutation_scale=18), zorder=1)

    # Error bars (bootstrap 95 % CI) drawn separately from the markers so the WCL cohort's CIs can be
    # lightened: that arm sits on top of the Beron squares and its bars otherwise swamp the cluster.
    for label in [L_MARM, L_BER, L_BER73, L_WCL]:
        g = pts[pts["label"] == label]
        st = style[label]
        is_wcl = label == L_WCL
        ax.errorbar(g["x"], g["y"], xerr=[g["xerr_lo"], g["xerr_hi"]], yerr=[g["yerr_lo"], g["yerr_hi"]],
                    fmt="none", ecolor=st["color"], capsize=2 if is_wcl else 3,
                    elinewidth=0.9 if is_wcl else 1.4, alpha=0.45 if is_wcl else 0.9, zorder=2)
        ax.plot(g["x"], g["y"], linestyle="none", marker=st["marker"], color=st["color"],
                markerfacecolor=st["mfc"], markeredgecolor=st["color"], markeredgewidth=2.0, markersize=12,
                alpha=0.9, zorder=3)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel(f"{DELTA} Side bias occupancy")
    ax.set_ylabel(f"{DELTA} Directed exploration occupancy")
    ax.set_title("Exploitation lost to exploration or to side bias?", pad=14)
    # quadrant labels: both sit just right of the x = 0 line, far from the unity diagonal
    ax.text(0.005, 0.148, "above unity:\nexploration gains", ha="left", va="center", fontsize=ps.FS_ANNOT,
            color=ps.DARK, style="italic")
    ax.text(0.01, -0.10, "below unity:\nside bias gains", ha="left", va="center", fontsize=ps.FS_ANNOT,
            color=ps.DARK, style="italic")
    handles = [Line2D([0], [0], linestyle="none", marker=style[k]["marker"], color=style[k]["color"],
                      markerfacecolor=style[k]["mfc"], markeredgecolor=style[k]["color"], markeredgewidth=2.0,
                      markersize=12, label=style[k]["label"]) for k in (L_MARM, L_BER, L_BER73, L_WCL)]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.04, 1.0), handletextpad=0.6, labelspacing=1.1)
    ps.despine(ax)
    path = out / "S2_06_bias_vs_exploration_axis.svg"
    ps.save(fig, path)
    ps.assert_text_is_text(path)
    plt.close(fig)
    summary = {}
    for label, g in pts.groupby("label"):
        summary[label] = dict(n=int(len(g)), mean_dbias=float(g["x"].mean()), mean_ddirected=float(g["y"].mean()),
                              n_above_unity=int((g["y"] > g["x"]).sum()))
    return path, summary


# ----------------------------------------------------------------------------
# S2_07 sticky Q-learning parameters
# ----------------------------------------------------------------------------
def _lines_by_condition(ax, df, id_col, cond_col, ycol, conds, color, marker, ls="-", dx=0.0):
    piv = df.pivot(index=id_col, columns=cond_col, values=ycol)
    xs = [COND_X[c] for c in conds]
    for ident, row in piv.iterrows():
        ax.plot([x + dx for x in xs], [row[c] for c in conds], ls, color=color, alpha=0.35, linewidth=1.6,
                marker=marker, markersize=6, zorder=2)
    means = [piv[c].mean() for c in conds]
    sems = [sem(piv[c].dropna()) for c in conds]
    ax.errorbar([x + dx for x in xs], means, yerr=sems, color=color, linewidth=3.2, marker=marker, markersize=12,
                capsize=6, capthick=2.2, elinewidth=2.2, linestyle=ls, zorder=4, markeredgecolor="white",
                markeredgewidth=1.2)
    return {c: dict(mean=float(m), sem=float(s), n=int(piv[c].notna().sum())) for c, m, s in zip(conds, means, sems)}


def build_s2_07(xsp: Path, ra6: Path, out: Path):
    mdir = xsp / "outputs" / "marmoset_thresholds"
    marm = pd.read_csv(mdir / "marmoset_sticky_model_params_by_animal_by_condition.csv")
    mouse = pd.read_csv(mdir / "sticky_model_params_by_mouse_by_condition.csv")
    dropped = sorted(set(marm["Animal_Name"]) - set(ps.MARMOSET_COHORT))
    marm = marm[marm["Animal_Name"].isin(ps.MARMOSET_COHORT)].copy()

    # cross-check against RA6's own 90-10/80-20 fits (same sessions, same code)
    ra6_m = pd.read_csv(ra6 / "rl_fits_marmoset_9010_8020.csv")
    ra6_o = pd.read_csv(ra6 / "rl_fits_mouse_9010_8020.csv")
    chk_m = marm.merge(ra6_m, left_on=["Animal_Name", "Condition"], right_on=["Animal_Name", "prob_Condition"],
                       suffixes=("", "_ra6"))
    chk_o = mouse.merge(ra6_o, on=["Mouse", "Condition"], suffixes=("", "_ra6"))
    max_dev = max(float((chk[p] - chk[f"{p}_ra6"]).abs().max()) for chk in (chk_m, chk_o)
                  for p in ("alpha", "beta", "kappa"))

    params = [("alpha", "α (learning rate)"), ("beta", "β (inverse temperature)"),
              ("kappa", "κ (choice stickiness)")]
    fig, axes = plt.subplots(1, 3, figsize=(11.7, 6.2))
    stats = {}
    for ax, (p, ylabel) in zip(axes, params):
        sm = _lines_by_condition(ax, marm, "Animal_Name", "Condition", p, ps.COND_ORDER_MARMOSET, MARM,
                                 ps.SPECIES_MARKERS["marmoset"], dx=-0.05)
        so = _lines_by_condition(ax, mouse, "Mouse", "Condition", p, ps.COND_ORDER_MOUSE, MOUSE,
                                 ps.SPECIES_MARKERS["mouse"], dx=0.05)
        stats[p] = dict(marmoset=sm, mouse=so)
        ax.set_ylabel(ylabel)
        ax.set_xticks(list(COND_X.values()))
        ax.set_xticklabels(list(COND_X.keys()))
        ax.set_xlim(-0.45, 3.45)
        ax.tick_params(axis="x", labelrotation=45)
        ps.despine(ax)
    axes[0].axhline(1.0, color=ps.GREY, linewidth=1.2, linestyle=":", zorder=1)
    axes[0].text(3.4, 1.0, "fit bound", ha="right", va="bottom", fontsize=ps.FS_ANNOT, color=ps.GREY)
    axes[0].set_ylim(0.35, 1.08)
    axes[1].set_ylim(0, 4.0)
    axes[2].set_ylim(0.5, 3.4)
    handles = [Line2D([0], [0], color=MARM, marker="o", markersize=12, linewidth=3, label="Marmoset (n = 5)"),
               Line2D([0], [0], color=MOUSE, marker="s", markersize=12, linewidth=3, label="Beron mouse (n = 6)")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.91), ncol=2, handlelength=2.4,
               columnspacing=2.5)
    fig.suptitle("Sticky Q-learning fits by reward probability", fontsize=ps.FS_TITLE, fontweight="bold", y=0.99)
    fig.supxlabel("Reward probability (high-low)", fontsize=ps.FS_LABEL, y=0.0)
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.25, top=0.79, wspace=0.42)
    path = out / "S2_07_sticky_q_params_by_condition.svg"
    ps.save(fig, path)
    ps.assert_text_is_text(path)
    plt.close(fig)
    at_bound = marm[(marm["alpha"] >= 0.9999 - 1e-9)][["Animal_Name", "Condition"]].values.tolist()
    return path, dict(stats=stats, marmosets_dropped=dropped, alpha_at_bound=at_bound,
                      max_abs_dev_vs_ra6_fits=max_dev)


# ----------------------------------------------------------------------------
# S2_08 performance
# ----------------------------------------------------------------------------
def build_s2_08(ra6: Path, xsp: Path, out: Path):
    pm = pd.read_csv(ra6 / "performance_marmoset.csv")
    po = pd.read_csv(ra6 / "performance_mouse.csv")
    pw = pd.read_csv(xsp / "matched_volatility_cohort1" / "performance_wcl.csv")
    pw = pw[pw["Condition"].isin(["90-10", "80-20"])].copy()  # 100-0 = shaping, mostly unstable (<5 sessions)

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.8), sharey=True)
    stats = {}
    for ax, (col, ylabel) in zip(axes, [("Accuracy", "P(chose high-prob side)"), ("Reward_Rate", "Reward rate")]):
        sm = _lines_by_condition(ax, pm, "Animal_Name", "prob_Condition", col, ps.COND_ORDER_MARMOSET, MARM,
                                 ps.SPECIES_MARKERS["marmoset"], dx=-0.05)
        so = _lines_by_condition(ax, po, "Mouse", "Condition", col, ps.COND_ORDER_MOUSE, MOUSE,
                                 ps.SPECIES_MARKERS["mouse"], dx=0.05)
        sw = _lines_by_condition(ax, pw, "Mouse", "Condition", col, ["90-10", "80-20"], MOUSE,
                                 ps.SPECIES_MARKERS["mouse"], ls="--", dx=0.05)
        stats[col] = dict(marmoset=sm, beron_mouse=so, wcl_mouse=sw)
        ax.set_ylabel(ylabel)
        ax.set_xticks(list(COND_X.values()))
        ax.set_xticklabels(list(COND_X.keys()))
        ax.set_xlim(-0.45, 3.45)
        ax.set_xlabel("Reward probability (high-low)")
        ps.despine(ax)
    axes[0].set_ylim(0.5, 0.92)
    axes[0].set_title("Accuracy", pad=12)
    axes[1].set_title("Reward rate", pad=12)
    axes[1].set_ylabel("")  # sharey: right panel has no tick labels; its title already names the measure

    # 90-10 -> 80-20 drop annotations (from the per-animal means just plotted)
    a = stats["Accuracy"]
    d_m = a["marmoset"]["80-20"]["mean"] - a["marmoset"]["90-10"]["mean"]
    d_o = a["beron_mouse"]["80-20"]["mean"] - a["beron_mouse"]["90-10"]["mean"]
    d_w = a["wcl_mouse"]["80-20"]["mean"] - a["wcl_mouse"]["90-10"]["mean"]
    axes[0].text(2.12, a["marmoset"]["80-20"]["mean"] - 0.005, f"{DELTA} {d_m:+.3f}", color=MARM,
                 fontsize=ps.FS_ANNOT, fontweight="bold", va="top", ha="left")
    axes[0].text(1.5, a["beron_mouse"]["90-10"]["mean"] + 0.03, f"{DELTA} {d_o:+.3f}", color=MOUSE,
                 fontsize=ps.FS_ANNOT, fontweight="bold", va="bottom", ha="center")

    handles = [Line2D([0], [0], color=MARM, marker="o", markersize=12, linewidth=3, label="Marmoset (n = 5)"),
               Line2D([0], [0], color=MOUSE, marker="s", markersize=12, linewidth=3, label="Beron mouse (n = 6)"),
               Line2D([0], [0], color=MOUSE, marker="s", markersize=12, linewidth=3, linestyle="--",
                      label="WCL mouse (n = 7)")]
    axes[0].legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.02, -0.02), handlelength=2.4)
    fig.subplots_adjust(left=0.09, right=0.99, bottom=0.17, top=0.9, wspace=0.12)
    path = out / "S2_08_performance_by_condition.svg"
    ps.save(fig, path)
    ps.assert_text_is_text(path)
    plt.close(fig)
    return path, dict(stats=stats, acc_drop_9010_8020=dict(marmoset=float(d_m), beron_mouse=float(d_o),
                                                             wcl_mouse=float(d_w)))


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ra6", type=Path, default=RA6_DEFAULT)
    ap.add_argument("--xsp", type=Path, default=XSP_DEFAULT)
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--only", nargs="*", default=None, help="subset of: 05 05b 06 07 08")
    args = ap.parse_args()
    ps.apply()
    args.out.mkdir(parents=True, exist_ok=True)
    want = set(args.only) if args.only else {"05", "05b", "06", "07", "08"}
    results = {}
    if "05" in want:
        results["S2_05"] = build_s2_05(args.ra6, args.out)
    if "05b" in want:
        results["S2_05b"] = build_s2_05b(args.ra6, args.out)
    if "06" in want:
        results["S2_06"] = build_s2_06(args.ra6, args.out)
    if "07" in want:
        results["S2_07"] = build_s2_07(args.xsp, args.ra6, args.out)
    if "08" in want:
        results["S2_08"] = build_s2_08(args.ra6, args.xsp, args.out)

    # cross-check printed numbers against RA6 manifest
    man = json.load(open(args.ra6 / "manifest.json"))
    exp = {
        "marmoset_1000_9010": man["marmoset_test_1000_to_9010"],
        "marmoset_9010_8020": man["marmoset_test_9010_to_8020"],
        "mouse_9010_8020": man["mouse_test_9010_to_8020"],
        "mouse_8020_7030": man["mouse_test_8020_to_7030"],
    }
    if "S2_05" in results:
        for k, s in results["S2_05"][1].items():
            e = [r for r in exp[k] if r["state"] == "Exploitation"][0]["mean_delta"]
            print(f"S2_05 {k:20s} mean={s['mean']:+.4f} sem={s['sem']:.4f} n={s['n']}  manifest={e:+.4f} "
                  f"{'OK' if abs(s['mean'] - e) < 1e-9 else 'MISMATCH'}")
    if "S2_05b" in results:
        for col, d in results["S2_05b"][1].items():
            for k, s in d.items():
                e = [r for r in exp[k] if r["state"] == col][0]["mean_delta"]
                print(f"S2_05b {col:20s} {k:20s} mean={s['mean']:+.4f} sem={s['sem']:.4f}  manifest={e:+.4f} "
                      f"{'OK' if abs(s['mean'] - e) < 1e-9 else 'MISMATCH'}")
    if "S2_06" in results:
        print("S2_06", json.dumps(results["S2_06"][1], indent=1))
    if "S2_07" in results:
        print("S2_07", json.dumps(results["S2_07"][1], indent=1))
    if "S2_08" in results:
        r = results["S2_08"][1]
        print("S2_08 acc drop", r["acc_drop_9010_8020"],
              "manifest marmoset", man["performance_test_marmoset_9010_8020"][0]["mean_delta"],
              "mouse", man["performance_test_mouse_9010_8020"][0]["mean_delta"])
        print("S2_08", json.dumps(r["stats"], indent=1))
    json.dump({k: v[1] for k, v in results.items()}, open(args.out.parent / "computed_numbers_comparison.json", "w"),
              indent=1, default=str)


if __name__ == "__main__":
    main()
