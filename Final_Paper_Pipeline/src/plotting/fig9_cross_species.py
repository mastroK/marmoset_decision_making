"""Plotting for Figure 9 (marmoset vs mouse, K-means states) and Supplementary
Figure 5 (src/behavior_metrics/fig9_cross_species.py).

Groups are drawn with a style dict passed in by the notebook:
    {group_key: {"label": str, "color": str, "marker": str, "linestyle": str}}
Marmoset per-animal dots are in each marmoset's own colour (config
plotting.animal_colors); mice have no animal colours, so each mouse group's dots
are in the group colour with the group's marker. Means are a short line +/- SEM
(style.mean_with_error) in the group colour. Every panel writes its Source Data
with `record`.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .style import clean_axes, mean_with_error, jitter, NULL_GREY
from ..io.source_data import record
from ..features.history_encoding import sort_animals

FS = 8
NULL_COLOR = NULL_GREY   # shared null / agent grey (style.NULL_GREY)
MARMOSET = "marmoset"


def _p_text(p, holm=False):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "n.d."
    tag = "p_Holm" if holm else "p"
    return f"{tag} = {p:.2g}" if p >= 0.001 else f"{tag} < 0.001"


def _stars(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "n.d."
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def _dot_colors(series, group, style, animal_colors):
    if group == MARMOSET:
        return [animal_colors.get(a, "#888888") for a in series.index]
    return [style[group]["color"]] * len(series)


def group_points(ax, x, series, group, style, animal_colors, rng, s=13, width=0.42, half=0.1):
    """Per-animal jittered dots + group mean +/- SEM at position x."""
    v = series.dropna().astype(float)
    if not len(v):
        return
    ax.scatter(x + jitter(rng, len(v), half), v.to_numpy(), s=s, c=_dot_colors(v, group, style, animal_colors),
               marker=style[group]["marker"], edgecolors="none", alpha=0.9, zorder=5)
    sem = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0
    mean_with_error(ax, [x], [v.mean()], [sem], colors=style[group]["color"], width=width, capsize=2, zorder=10)


def _bracket(ax, x1, x2, y, text, h):
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color="black", lw=0.5)
    ax.text((x1 + x2) / 2, y + h, text, ha="center", va="bottom", fontsize=FS - 2)


def _group_handles(groups, style, animals, animal_colors):
    h = [Line2D([0], [0], marker="o", ls="none", color=animal_colors.get(a, "#888888"), markersize=4,
                label=f"{a} (marmoset)") for a in animals]
    h += [Line2D([0], [0], marker=style[g]["marker"], ls="none", color=style[g]["color"], markersize=4,
                 label=style[g]["label"]) for g in groups if g != MARMOSET]
    return h


def group_legend(ax, groups, style, animals, animal_colors, loc="upper left", anchor=(1.02, 1.0)):
    """Marmoset animal colours (circles) followed by one entry per mouse group."""
    leg = ax.legend(handles=_group_handles(groups, style, animals, animal_colors), fontsize=FS - 2.5, frameon=False,
                    loc=loc, bbox_to_anchor=anchor, handletextpad=0.3, labelspacing=0.3)
    return leg


def group_legend_below(fig, groups, style, animals, animal_colors):
    """The same entries as `group_legend`, in one row centred under the whole figure.
    Call after `tight_layout` (the legend hangs below the figure's bottom edge and is
    kept by `savefig(..., bbox_extra_artists=(leg,))`). Used for the wide multi-panel
    figures, where a legend to the right pushed the SVG past the page width and was
    cut off in previews (Fig 9b, 9f, Supp Fig 5d; 2026-11-19)."""
    h = _group_handles(groups, style, animals, animal_colors)
    return fig.legend(handles=h, fontsize=FS - 2.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.0),
                      ncol=len(h), handletextpad=0.3, columnspacing=1.2)


def _rows(values_by_group, measure, style):
    rows = []
    for g, v in values_by_group.items():
        for a, val in v.items():
            rows.append({"measure": measure, "group": style[g]["label"], "Animal_Name": a, "value": val})
    return rows


def _grows(values_by_group, measure, style, tests, p_key):
    rows = []
    for g, v in values_by_group.items():
        v = v.dropna()
        t = tests.get(g, {}) if tests else {}
        rows.append({"measure": measure, "group": style[g]["label"], "n_animals": len(v), "mean": v.mean(),
                     "sem": v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan,
                     "welch_vs_marmoset_t": t.get("t"), "welch_df": t.get("df"), "welch_p": t.get("p"),
                     "welch_p_holm": t.get("p_holm"), "p_shown": t.get(p_key)})
    return rows


# ======================================================================= a
def plot_block_lengths(blocks_by_group, summaries, style, out_path, xmax=150, binw=2, schedules_text=None,
                       rule_text=None):
    """Cumulative distribution of trials per complete block at 80-20, one step line
    per group, median marked (dotted); x axis cut at `xmax` (the fraction of longer
    blocks is given in the label). The histogram (bin `binw`) is written to Source
    Data as well."""
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    edges = np.arange(0, max(xmax, 1) + binw, binw)
    rows, crows = [], []
    for g, lens in blocks_by_group.items():
        lens = np.sort(np.asarray(lens, float))
        over = float(np.mean(lens > xmax))
        sm = summaries[g]
        lab = (f"{style[g]['label']}: median {sm['median']:.0f} (IQR {sm['iqr'][0]:.0f}-{sm['iqr'][1]:.0f})"
               + (f"; {100 * over:.0f}% > {xmax}" if over > 0 else ""))
        xs = np.unique(lens)
        cdf = np.searchsorted(lens, xs, side="right") / len(lens)
        ax.step(np.r_[0, xs], np.r_[0, cdf], where="post", color=style[g]["color"], ls=style[g]["linestyle"], lw=1.1,
                label=lab)
        ax.axvline(sm["median"], color=style[g]["color"], ls=":", lw=0.7)
        for x_, c_ in zip(xs, cdf):
            crows.append({"group": style[g]["label"], "trials_per_block": x_, "cumulative_fraction_of_blocks": c_})
        h, _ = np.histogram(np.clip(lens, 0, edges[-1] - 1e-9), bins=edges)
        for lo, n in zip(edges[:-1], h):
            rows.append({"group": style[g]["label"], "bin_start_trials": lo, "bin_end_trials": lo + binw,
                         "n_blocks": int(n), "fraction_of_blocks": n / len(lens)})
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("trials per block (80/20, complete blocks)", fontsize=FS)
    ax.set_ylabel("cumulative fraction of blocks", fontsize=FS)
    ax.legend(fontsize=FS - 2.5, frameon=False, loc="lower right")
    if rule_text:
        ax.text(0.98, 0.62, rule_text, transform=ax.transAxes, ha="right", va="top", fontsize=FS - 2.5,
                color="black")
    if schedules_text:
        ax.text(0.98, 0.40, schedules_text, transform=ax.transAxes, ha="right", va="top", fontsize=FS - 2.5,
                color="#444444")
    clean_axes(ax)
    record(out_path, pd.DataFrame(crows), suffix="cumulative",
           note="One row per (group, block length): cumulative fraction of complete blocks (not a session's first or "
                "last block) at 80-20 (step lines)")
    record(out_path, pd.DataFrame(rows), suffix="histogram",
           note=f"One row per (group, {binw}-trial bin): number and fraction of complete blocks at 80-20; the last bin "
                f"pools blocks of >= {edges[-2]:.0f} trials")
    record(out_path, pd.DataFrame([{"group": style[g]["label"], **{k: v for k, v in summaries[g].items() if k != 'iqr'},
                                    "iqr_low": summaries[g]["iqr"][0], "iqr_high": summaries[g]["iqr"][1]}
                                   for g in blocks_by_group]), suffix="summary",
           note="One row per group: median (dotted line), IQR and other summaries of trials per complete block at 80-20")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


# ======================================================================= b
def plot_reversal_performance(aligned, perf_values, perf_tests, groups, style, config, out_path):
    """Left two axes: P(high-probability choice) and P(switch) around reversals
    (mean +/- SEM across animals). Right two axes: per-animal late-block accuracy
    and switch rate by group, Welch p vs marmosets."""
    ac = config["plotting"]["animal_colors"]
    rng = np.random.default_rng(config["random_seed"])
    fig, axes = plt.subplots(1, 4, figsize=(7.1, 2.3), width_ratios=[1.5, 1.5, 1, 1])
    rows = []
    for ax, (meas, ylab) in zip(axes[:2], (("High_Prob", "P(high-probability choice)"), ("PhysicalSwitch", "P(switch)"))):
        for g in groups:
            s = aligned[meas][g]
            ax.plot(s["position"], s["mean"], ls=style[g]["linestyle"], color=style[g]["color"], lw=1.1,
                    label=style[g]["label"])
            ax.fill_between(s["position"], s["mean"] - s["sem"], s["mean"] + s["sem"], color=style[g]["color"],
                            alpha=0.18, lw=0)
            rows += [{"measure": meas, "group": style[g]["label"], **r} for r in s.to_dict(orient="records")]
        ax.axvline(-0.5, color="black", lw=0.6, ls=":", alpha=0.6)
        ax.set_xlabel("trials from reversal", fontsize=FS)
        ax.set_ylabel(ylab, fontsize=FS)
        clean_axes(ax)
    axes[0].set_ylim(0, 1)
    axes[0].legend(fontsize=FS - 2.5, frameon=False, loc="lower right")
    prow, grow = [], []
    for ax, (meas, ylab) in zip(axes[2:], (("late_block_accuracy", "late-block P(high)\n(trials 10-19 after reversal)"),
                                           ("switch_rate", "P(switch), all trials"))):
        vals = {g: perf_values[g][meas] for g in groups}
        for i, g in enumerate(groups):
            group_points(ax, i, vals[g], g, style, ac, rng)
        _annotate_vs_ref(ax, vals, perf_tests[meas], groups, "p")
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([style[g]["label"] for g in groups], fontsize=FS - 2.5, rotation=30, ha="right")
        ax.set_xlim(-0.6, len(groups) - 0.4)
        ax.set_ylabel(ylab, fontsize=FS - 1)
        clean_axes(ax)
        prow += _rows(vals, meas, style)
        grow += _grows(vals, meas, style, perf_tests[meas], "p")
    legend_animals = sort_animals(list(perf_values[MARMOSET].index), config["plotting"]["animal_order"])
    record(out_path, pd.DataFrame(rows), suffix="reversal_aligned",
           note="Left: one row per (measure, group, trial position from reversal; 0 = first trial of the new block): "
                "mean across animals of each animal's mean, SEM, n animals. Pre-reversal positions come only from the "
                "block before, post-reversal positions only from the new block")
    record(out_path, pd.DataFrame(prow), suffix="animal_values",
           note="Right: one row per (measure, animal) (dots): late-block accuracy and overall switch rate at 80-20")
    record(out_path, pd.DataFrame(grow), suffix="group_means",
           note="Right: mean and SEM across animals per group; Welch t-test vs marmosets (t, Welch df, p)")
    plt.tight_layout()
    leg = group_legend_below(fig, groups, style, legend_animals, ac)
    plt.savefig(out_path, bbox_inches="tight", dpi=300, bbox_extra_artists=(leg,))
    plt.close(fig)


def _annotate_vs_ref(ax, vals, tests, groups, p_key, ref=MARMOSET):
    allv = np.concatenate([v.dropna().to_numpy(float) for v in vals.values()])
    top, span = np.nanmax(allv), max(np.nanmax(allv) - np.nanmin(allv), 1e-3)
    y = top + 0.06 * span
    for i, g in enumerate(groups):
        if g == ref or g not in tests:
            continue
        _bracket(ax, groups.index(ref), i, y, _p_text(tests[g].get(p_key), holm=p_key == "p_holm"), 0.03 * span)
        y += 0.27 * span   # clears the label of the bracket below (was 0.16 with one mouse group, 2026-11-19)


# ======================================================================= c, d, g (generic)
def plot_group_measures(values, tests, measures, groups, style, config, out_path, ylabels, titles=None,
                        p_key="p_holm", title_colors=None, logy=(), note="", hlines=None, figw_per=1.55):
    """One axis per measure; per-animal dots and mean +/- SEM per group; brackets
    with the Welch p (Holm-adjusted when p_key='p_holm') vs marmosets.
    values: {measure: {group: Series(animal -> value)}}; tests: {measure: {group: welch}}."""
    ac = config["plotting"]["animal_colors"]
    rng = np.random.default_rng(config["random_seed"])
    fig, axes = plt.subplots(1, len(measures), figsize=(figw_per * len(measures) + 0.9, 2.4))
    axes = np.atleast_1d(axes)
    rows, grows = [], []
    for j, (ax, m) in enumerate(zip(axes, measures)):
        for i, g in enumerate(groups):
            group_points(ax, i, values[m][g], g, style, ac, rng)
        if m in logy:
            ax.set_yscale("log")
        else:
            _annotate_vs_ref(ax, values[m], tests[m], groups, p_key)
        if m in logy:
            # brackets on a log axis: place in axes fraction
            yb = 1.0
            for i, g in enumerate(groups):
                if g == MARMOSET or g not in tests[m]:
                    continue
                ax.annotate(_p_text(tests[m][g].get(p_key), holm=p_key == "p_holm"), xy=((i) / 2, yb),
                            xycoords="axes fraction", ha="center", va="bottom", fontsize=FS - 2)
                yb += 0.08
        if hlines and m in hlines:
            ax.axhline(hlines[m], color="black", lw=0.5, ls=":")
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([style[g]["label"] for g in groups], fontsize=FS - 2.5, rotation=30, ha="right")
        ax.set_xlim(-0.6, len(groups) - 0.4)
        ax.set_ylabel(ylabels[j], fontsize=FS - 1)
        if titles:
            ax.set_title(titles[j], fontsize=FS - 1, color=(title_colors or {}).get(m, "black"), pad=14)
        clean_axes(ax)
        rows += _rows(values[m], m, style)
        grows += _grows(values[m], m, style, tests[m], p_key)
    leg = group_legend(axes[-1], groups, style, sort_animals(list(values[measures[0]][MARMOSET].index),
                                                              config["plotting"]["animal_order"]), ac)
    record(out_path, pd.DataFrame(rows), suffix="animal_values", note="One row per (measure, animal) (dots)" + note)
    record(out_path, pd.DataFrame(grows), suffix="group_means",
           note="One row per (measure, group): mean and SEM across animals; Welch t-test vs marmosets (t, Welch df, p, "
                "Holm-adjusted p across the measures that answer one question); p_shown is the value printed")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300, bbox_extra_artists=(leg,))
    plt.close(fig)


# ======================================================================= e
def plot_task_policy(decomp, real_values, mouse_groups, states, style, config, out_path, state_colors,
                     no_split_states=("Bias",)):
    """Rows: mouse groups. Columns: states. x = session structure (marmoset blocks,
    mouse blocks); one line per policy set (marmoset fitted models: black;
    mouse fitted models: group colour), each point the mean over animals of the
    animal's mean over simulations, +/- SEM, small dots = animals. Open diamonds:
    real occupancy of each group on its own task. The vertical gap between lines is
    the policy effect; the slope of a line is the session-structure effect (the
    other species' sessions: reversal timing and session length). States in
    `no_split_states` get no percentage split in the title, because their policy
    effect reverses between session structures (an interaction), so the additive
    split is not informative (Bias, 2026-11-04)."""
    ac = config["plotting"]["animal_colors"]
    rng = np.random.default_rng(config["random_seed"])
    fig, axes = plt.subplots(len(mouse_groups), len(states), figsize=(1.75 * len(states) + 1.6, 2.15 * len(mouse_groups)),
                             squeeze=False)
    rows, grows = [], []
    for r, mg in enumerate(mouse_groups):
        for c, s in enumerate(states):
            ax = axes[r, c]
            d = decomp[mg][s]
            cells = d["_cells_by_animal"]
            for pol, keys, off in ((MARMOSET, ("RR", "RO"), -0.07), (mg, ("OR", "OO"), 0.07)):
                means, sems = [], []
                for xi, k in enumerate(keys):
                    v = cells[k].dropna()
                    ax.scatter(np.full(len(v), xi + off) + jitter(rng, len(v), 0.03), v, s=6,
                               c=_dot_colors(v, pol, style, ac), marker=style[pol]["marker"], edgecolors="none",
                               alpha=0.6, zorder=4)
                    means.append(v.mean()); sems.append(v.std(ddof=1) / np.sqrt(len(v)))
                    task = MARMOSET if xi == 0 else mg
                    for a, val in v.items():
                        rows.append({"mouse_group": style[mg]["label"], "state": s, "policy_group": style[pol]["label"],
                                     "task_structure": style[task]["label"], "Animal_Name": a,
                                     "simulated_occupancy_mean_over_sims": val})
                    grows.append({"mouse_group": style[mg]["label"], "state": s, "policy_group": style[pol]["label"],
                                  "task_structure": style[task]["label"], "mean": means[-1], "sem": sems[-1],
                                  "n_animals": len(v)})
                ax.errorbar(np.array([0, 1]) + off, means, yerr=sems, color=style[pol]["color"], ls=style[pol]["linestyle"],
                            marker=style[pol]["marker"], ms=3.5, lw=1.0, capsize=2, zorder=8,
                            label=f"{style[pol]['label']} policies")
            for xi, g in ((0, MARMOSET), (1, mg)):
                rv = real_values[g][s].dropna()
                ax.scatter([xi + (0.22 if xi == 0 else -0.22)], [rv.mean()], marker="D", s=22, facecolors="none",
                           edgecolors=style[g]["color"], linewidths=1.0, zorder=9,
                           label="real (own task)" if xi == 0 else None)
                grows.append({"mouse_group": style[mg]["label"], "state": s, "policy_group": f"REAL {style[g]['label']}",
                              "task_structure": style[g]["label"], "mean": rv.mean(),
                              "sem": rv.std(ddof=1) / np.sqrt(len(rv)), "n_animals": len(rv)})
            fr = d["fraction_task"]
            split = ("\nstrategy x session interaction" if s in no_split_states else
                     (f"\nsessions {100 * fr:.0f}% | policy {100 * d['fraction_policy']:.0f}%" if fr is not None else ""))
            ax.set_title(f"{s}\ngap {d['simulated_gap_ref_minus_other']:+.3f} (sim) / {d['real_gap_ref_minus_other']:+.3f} (real)"
                         + split,
                         fontsize=FS - 2.5, color=state_colors.get(s, "black"))
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["marmoset\nsessions", f"{style[mg]['label']}\nsessions"], fontsize=FS - 2.5)
            ax.set_xlim(-0.4, 1.4)
            if c == 0:
                ax.set_ylabel("occupancy\n(fraction of trials)", fontsize=FS - 1)
            clean_axes(ax)
        axes[r, -1].legend(fontsize=FS - 2.5, frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    record(out_path, pd.DataFrame(rows), suffix="animal_values",
           note="One row per (mouse group row, state, policy group, session structure, animal): the animal's frozen "
                "agent (Fig9.json panel_e_task_vs_policy.agent; history agent since 2026-11-04) run on that structure, "
                "occupancy (post-reversal window excluded) averaged over simulations (small dots)")
    record(out_path, pd.DataFrame(grows), suffix="group_means",
           note="One row per cell: mean and SEM across animals of simulated occupancy (lines), and the real occupancy "
                "of each group on its own task (open diamonds; policy_group starts with REAL)")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


# ======================================================================= f
def _violin(ax, x, dist, width=0.3):
    dist = np.asarray(dist, float)
    dist = dist[~np.isnan(dist)]
    if len(dist) < 2:
        return
    vp = ax.violinplot([dist], positions=[x], widths=width, showextrema=False)
    for b in vp["bodies"]:
        b.set_facecolor(NULL_COLOR); b.set_edgecolor("none"); b.set_alpha(1.0)  # opaque: same grey as Fig 7 (was 0.55)
    lo, hi = np.percentile(dist, [2.5, 97.5])
    ax.plot([x, x], [lo, hi], color="#777777", lw=0.8, zorder=3)
    ax.scatter([x], [dist.mean()], marker="D", s=9, color="#777777", zorder=4)


def plot_predictability(entries, states, style, config, out_path, state_colors,
                        ylabel="Δ occupancy, more predictable\nminus less predictable"):
    """entries: list of dicts {label, group, change: {state: Series(animal -> real
    change)}, null: {state: compare_to_null entry}}. Per state: per-animal real
    change (dots, mean +/- SEM) beside the fixed-policy null (grey violin of the
    across-animal mean change over simulations)."""
    ac = config["plotting"]["animal_colors"]
    rng = np.random.default_rng(config["random_seed"])
    fig, axes = plt.subplots(1, len(states), figsize=(2.1 * len(states) + 0.5, 2.6), sharey=True)
    rows, grows, nrows = [], [], []
    for ax, s in zip(axes, states):
        for i, e in enumerate(entries):
            g = e["group"]
            v = e["change"][s].dropna()
            ax.scatter(i - 0.12 + jitter(rng, len(v), 0.06), v, s=10, c=_dot_colors(v, g, style, ac),
                       marker=style[g]["marker"], edgecolors="none", zorder=5)
            mean_with_error(ax, [i - 0.12], [v.mean()], [v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0],
                            colors=style[g]["color"], width=0.26, capsize=2)
            cmp_ = e["null"][s]
            _violin(ax, i + 0.2, cmp_["_null_group_distribution"])
            ax.annotate(_stars(cmp_["p_two_sided_group"]), (i + 0.04, 1.0), xycoords=("data", "axes fraction"),
                        ha="center", va="bottom", fontsize=FS - 2, annotation_clip=False)
            pt = e.get("paired", {}).get(s, {})
            grows.append({"state": s, "comparison": e["label"], "group": style[g]["label"], "n_animals": len(v),
                          "real_mean_change": cmp_["real_group_mean"], "real_sem": cmp_["real_group_sem"],
                          "paired_t": pt.get("t"), "paired_df": pt.get("df"), "paired_p": pt.get("p"),
                          "paired_p_holm": pt.get("p_holm"),
                          "null_mean_change": cmp_["null_group_mean"], "null_ci95_low": cmp_["null_group_ci95"][0],
                          "null_ci95_high": cmp_["null_group_ci95"][1], "p_two_sided_vs_null": cmp_["p_two_sided_group"],
                          "n_sims": cmp_["n_sims"]})
            for a, pa in cmp_["per_animal"].items():
                rows.append({"state": s, "comparison": e["label"], "group": style[g]["label"], "Animal_Name": a,
                             "real_change": pa["real"], "null_mean_change": pa["null_mean"],
                             "null_ci95_low": pa["null_ci95"][0], "null_ci95_high": pa["null_ci95"][1],
                             "p_two_sided_vs_own_null": pa["p_two_sided"]})
            for sim, val in enumerate(cmp_["_null_group_distribution"]):
                nrows.append({"state": s, "comparison": e["label"], "sim": sim, "null_mean_change_across_animals": val})
        ax.axhline(0, color="black", lw=0.5, ls=":")
        ax.set_xticks(range(len(entries)))
        ax.set_xticklabels([e["label"] for e in entries], fontsize=FS - 2.5, rotation=35, ha="right")
        ax.set_xlim(-0.5, len(entries) - 0.5)
        ax.set_title(s, fontsize=FS - 1, color=state_colors.get(s, "black"), pad=12)
        clean_axes(ax)
    axes[0].set_ylabel(ylabel, fontsize=FS - 1)
    marm = [e for e in entries if e["group"] == MARMOSET]
    animals = sort_animals(list(marm[0]["change"][states[0]].index), config["plotting"]["animal_order"]) if marm else []
    legend_groups = list(dict.fromkeys(e["group"] for e in entries))
    record(out_path, pd.DataFrame(rows), suffix="animal_values",
           note="One row per (state, comparison, animal) (dots): real change in occupancy (post-reversal window excluded) "
                "and the animal's own fixed-policy null (its fixed fitted model on its own sessions of both schedules)")
    record(out_path, pd.DataFrame(grows), suffix="group_summary",
           note="One row per (state, comparison): real mean change +/- SEM, paired t-test across animals (paired_p_holm: "
                "Holm across the schedule pairs of that species and state), fixed-policy null mean and 95% range, "
                "empirical two-sided p vs null (stars)")
    record(out_path, pd.DataFrame(nrows), suffix="null_distribution",
           note="One row per (state, comparison, simulation) (grey violins): across-animal mean change produced by "
                "each animal's fixed policy")
    plt.tight_layout()
    leg = group_legend_below(fig, legend_groups, style, animals, ac)
    plt.savefig(out_path, bbox_inches="tight", dpi=300, bbox_extra_artists=(leg,))
    plt.close(fig)


def _pred_bar(ax, x, mean, lo, hi, color):
    """Fixed-policy prediction at one schedule: NULL_GREY 95% range bar and an
    open marker (group colour) at the predicted mean."""
    ax.plot([x, x], [lo, hi], color=NULL_COLOR, lw=2.4, solid_capstyle="butt", zorder=2)
    ax.scatter([x], [mean], marker="D", s=9, facecolors="white", edgecolors=color, linewidths=0.7, zorder=3)


def plot_occupancy_by_predictability(wide, rm, order, states, groups, style, config, out_path, state_colors, cond_to_p,
                                     predictions=None, segments=None, segment_text=None, legend_groups=None):
    """One axis per state; common x axis of schedules from most to least predictable
    (high reward probability 1.0 -> 0.7). Per species: animal dots (marmosets in their
    own colours), mean +/- SEM joined across schedules; one-way RM ANOVA per species
    in the panel. wide: {group: {state: DataFrame animals x schedules}}; rm:
    {group: {state: fig8_kmeans.rm_stats}}.

    predictions (optional): {group: {state: {schedule: (mean, lo, hi)}}}, the fixed
    policy's prediction anchored at the schedule it was fitted on (observed group mean
    there + the fixed policy's mean change and 95% range), drawn just right of the
    real mean as a NULL_GREY bar with an open diamond.
    segments (optional): {group: [{"label", "schedules": [fitted, target], "wide":
    DataFrame animals x those two schedules, "pred": {state: (mean, lo, hi)}}]} for
    a group whose animals ran one switch each from a common fitted schedule (PT2026:
    80-20 baseline -> 90-10 or 70-30); each segment is drawn from its own baseline
    mean. segment_text: {group: {state: str}} for the axis title."""
    ac = config["plotting"]["animal_colors"]
    rng = np.random.default_rng(config["random_seed"])
    segments = segments or {}
    predictions = predictions or {}
    all_groups = list(groups) + [g for g in segments if g not in groups]
    legend_groups = legend_groups or all_groups
    allc = sorted({c for g in groups for c in order[g]} |
                  {c for g in segments for sg in segments[g] for c in sg["schedules"]}, key=lambda c: -cond_to_p[c])
    xpos = {c: i for i, c in enumerate(allc)}
    off = {g: (i - (len(legend_groups) - 1) / 2) * 0.25 for i, g in enumerate(legend_groups)}
    fig, axes = plt.subplots(1, len(states), figsize=(2.1 * len(states) + 0.5, 2.75))
    rows, grows, prows = [], [], []
    for ax, s in zip(axes, states):
        for g in groups:
            w = wide[g][s]
            st = rm[g][s]
            mx, mm, ms = [], [], []
            for c in order[g]:
                v = w[c].dropna()
                x = xpos[c] + off[g]
                ax.scatter(x + jitter(rng, len(v), 0.035), v, s=8, c=_dot_colors(v, g, style, ac), marker=style[g]["marker"],
                           edgecolors="none", alpha=0.85, zorder=5)
                mx.append(x); mm.append(v.mean()); ms.append(v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0)
                for a, val in v.items():
                    rows.append({"state": s, "group": style[g]["label"], "segment": "", "schedule": c,
                                 "p_high": cond_to_p[c], "Animal_Name": a, "occupancy": val})
                grows.append({"state": s, "group": style[g]["label"], "segment": "", "schedule": c, "p_high": cond_to_p[c],
                              "mean": mm[-1], "sem": ms[-1], "n_animals": len(v),
                              "rm_anova_F": st["rm_anova"]["F"], "rm_anova_df_num": st["rm_anova"]["df_num"],
                              "rm_anova_df_den": st["rm_anova"]["df_den"], "rm_anova_p": st["rm_anova"]["p"],
                              "rm_anova_p_gg": st["rm_anova"]["p_gg"]})
                pr = predictions.get(g, {}).get(s, {}).get(c)
                if pr is not None:
                    _pred_bar(ax, x + 0.1, *pr, style[g]["color"])
                    prows.append({"state": s, "group": style[g]["label"], "segment": "", "schedule": c,
                                  "fitted_schedule": order[g][0], "prediction_mean": pr[0], "prediction_ci95_low": pr[1],
                                  "prediction_ci95_high": pr[2]})
            ax.errorbar(mx, mm, yerr=ms, color=style[g]["color"], ls=style[g]["linestyle"], lw=1.0, capsize=2, zorder=8,
                        marker=None)
        for g, segs in segments.items():
            for sg in segs:
                w = sg["wide"][s] if isinstance(sg["wide"], dict) else sg["wide"]
                mx, mm, ms = [], [], []
                for c in sg["schedules"]:
                    v = w[c].dropna()
                    x = xpos[c] + off[g]
                    ax.scatter(x + jitter(rng, len(v), 0.035), v, s=7, c=_dot_colors(v, g, style, ac),
                               marker=style[g]["marker"], edgecolors="none", alpha=0.6, zorder=5)
                    mx.append(x); mm.append(v.mean()); ms.append(v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0)
                    for a, val in v.items():
                        rows.append({"state": s, "group": style[g]["label"], "segment": sg["label"], "schedule": c,
                                     "p_high": cond_to_p[c], "Animal_Name": a, "occupancy": val})
                    grows.append({"state": s, "group": style[g]["label"], "segment": sg["label"], "schedule": c,
                                  "p_high": cond_to_p[c], "mean": mm[-1], "sem": ms[-1], "n_animals": len(v)})
                ax.errorbar(mx, mm, yerr=ms, color=style[g]["color"], ls=style[g]["linestyle"], lw=1.0, capsize=2,
                            zorder=8, marker=None)
                pr = sg["pred"][s]
                tgt = sg["schedules"][-1]
                _pred_bar(ax, xpos[tgt] + off[g] + 0.1, *pr, style[g]["color"])
                prows.append({"state": s, "group": style[g]["label"], "segment": sg["label"], "schedule": tgt,
                              "fitted_schedule": sg["schedules"][0], "prediction_mean": pr[0], "prediction_ci95_low": pr[1],
                              "prediction_ci95_high": pr[2]})
        txt = [f"{style[g]['label']}: F({rm[g][s]['rm_anova']['df_num']},{rm[g][s]['rm_anova']['df_den']}) = "
               f"{rm[g][s]['rm_anova']['F']:.1f}, {_p_text(rm[g][s]['rm_anova']['p'])}" for g in groups]
        txt += [segment_text[g][s] for g in segments if segment_text and g in segment_text]
        ax.set_title(f"{s}\n" + "\n".join(txt), fontsize=FS - 2.5, color=state_colors.get(s, "black"))
        ax.set_xticks(range(len(allc)))
        ax.set_xticklabels([c.replace("-", "/") for c in allc], fontsize=FS - 1.5)
        ax.set_xlim(-0.5, len(allc) - 0.5)
        ax.set_xlabel("less predictable  →", fontsize=FS - 1)
        clean_axes(ax)
    axes[0].set_ylabel("fraction of trials", fontsize=FS)
    animals = sort_animals(list(wide[MARMOSET][states[0]].index), config["plotting"]["animal_order"]) \
        if MARMOSET in groups else []
    record(out_path, pd.DataFrame(rows), suffix="animal_values",
           note="One row per (state, species, segment, schedule, animal) (dots): occupancy (first 5 post-reversal trials "
                "excluded); Bias = Left + Right Bias. segment: PT2026 switch group (baseline 80-20 -> 90-10 or 70-30)")
    record(out_path, pd.DataFrame(grows), suffix="group_means",
           note="One row per (state, species, segment, schedule): mean and SEM across animals (lines), one-way RM ANOVA "
                "per species and state (F, df, p, Greenhouse-Geisser p; three-schedule groups only)")
    if prows:
        record(out_path, pd.DataFrame(prows), suffix="fixed_policy_prediction",
               note="One row per (state, species, segment, schedule): fixed-policy prediction = observed group mean at the "
                    "schedule the frozen policy was fitted on + the policy's simulated mean change (and 95% range) "
                    "(grey bars, open diamonds)")
    plt.tight_layout()
    leg = group_legend_below(fig, legend_groups, style, animals, ac)
    h = [Line2D([0], [0], color=NULL_COLOR, lw=2.4, label="fixed policy, 95% range"),
         Line2D([0], [0], marker="D", ls="none", markerfacecolor="white", markeredgecolor="#555555", markersize=3,
                label="fixed-policy prediction")]
    leg2 = fig.legend(handles=h, fontsize=FS - 2.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.06),
                      ncol=2, handletextpad=0.3, columnspacing=1.2) if (predictions or segments) else None
    plt.savefig(out_path, bbox_inches="tight", dpi=300, bbox_extra_artists=tuple(x for x in (leg, leg2) if x))
    plt.close(fig)


def plot_practice_control(practice, group, states, style, config, out_path, state_colors):
    """Practice control for a cohort that ran one schedule first and again last
    (fig9_cross_species.practice_from_repeated_schedule; Beron et al.: 90-10). One axis
    per state; x = the schedules in the order the animals ran them, with the repeated
    schedule's first and last runs at either end. Thin lines, individual animals; thick
    line, mean +/- SEM; bracket, last minus first run of the repeated schedule (paired
    t, Holm across the plotted states)."""
    occ = practice["occupancy_by_phase"]
    tests = practice["late_minus_early"]
    early = [ph for ph in occ if ph.endswith(" early")][0]
    late = [ph for ph in occ if ph.endswith(" late")][0]
    rep = early[: -len(" early")]
    seq = practice["schedule_sequence_by_animal"]
    first_seen = {}                      # each schedule's first session per animal (its first run only)
    for runs in seq.values():
        seen = set()
        for r in runs:
            if r["schedule"] != rep and r["schedule"] not in seen:
                seen.add(r["schedule"]); first_seen.setdefault(r["schedule"], []).append(r["first_session"])
    middle = sorted(first_seen, key=lambda c: np.median(first_seen[c]))
    order = [early] + middle + [late]
    labels = [f"{rep.replace('-', '/')}\nfirst run"] + [c.replace("-", "/") for c in middle] + \
             [f"{rep.replace('-', '/')}\nlast run"]
    st = style[group]
    animals = sorted(occ[early][states[0]])
    fig, axes = plt.subplots(1, len(states), figsize=(2.05 * len(states) + 0.3, 2.45))
    rows, grows = [], []
    for ax, s in zip(axes, states):
        vals = pd.DataFrame({ph: pd.Series(occ[ph][s]) for ph in order}).reindex(animals)
        for a, v in vals.iterrows():
            ax.plot(range(len(order)), v.to_numpy(), color=st["color"], lw=0.5, alpha=0.35, marker=st["marker"],
                    markersize=2.2, markeredgewidth=0, zorder=3)
            for ph, x in v.items():
                rows.append({"state": s, "Animal_Name": a, "phase": ph, "occupancy": x,
                             "n_sessions": practice["n_sessions_by_phase"][ph].get(a)})
        m, e = vals.mean(), vals.std(ddof=1) / np.sqrt(vals.notna().sum())
        ax.errorbar(range(len(order)), m.to_numpy(), yerr=e.to_numpy(), color=st["color"], lw=1.3, capsize=2,
                    ls=st["linestyle"], marker=st["marker"], markersize=3.5, zorder=6)
        for ph in order:
            grows.append({"state": s, "phase": ph, "mean": m[ph], "sem": e[ph], "n_animals": int(vals[ph].notna().sum())})
        t = tests[s]
        lo, hi = np.nanmin(vals.to_numpy()), np.nanmax(vals.to_numpy())
        h = 0.04 * (hi - lo if hi > lo else 1)
        _bracket(ax, 0, len(order) - 1, hi + h, f"last − first {t['mean_diff_b_minus_a']:+.3f}".replace("-", "−") + ", "
                                                   f"{_p_text(t.get('p_holm'), holm=True)}", h)
        ax.set_ylim(lo - 2 * h, hi + 5 * h)
        ax.set_title(s, fontsize=FS - 1, color=state_colors.get(s, "black"))
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(labels, fontsize=FS - 2.5)
        ax.set_xlim(-0.4, len(order) - 0.6)
        ax.tick_params(labelsize=FS - 1.5)
        clean_axes(ax)
    axes[0].set_ylabel("fraction of trials", fontsize=FS)
    axes[len(axes) // 2].set_xlabel("schedule, in the order the mice ran them", fontsize=FS - 1)
    record(out_path, pd.DataFrame(rows), suffix="animal_values",
           note=f"One row per (state, mouse, phase): occupancy (first 5 post-reversal trials excluded; Bias = Left + Right "
                f"Bias), {st['label']}; phases in session order, '{rep} early/late' = the first and last runs of "
                f"{rep} sessions (thin lines). {practice['assumption']}")
    trows = [{"state": s, **{k: v for k, v in tests[s].items()}} for s in states]
    record(out_path, pd.DataFrame(grows), suffix="group_means",
           note="One row per (state, phase): mean and SEM across mice (thick line)")
    record(out_path, pd.DataFrame(trows), suffix="last_minus_first",
           note=f"One row per state: paired t-test, last minus first run of {rep} (bracket); p_holm across the plotted "
                f"states")
    h_ = [Line2D([0], [0], color=st["color"], lw=0.5, alpha=0.5, marker=st["marker"], markersize=2.2,
                 markeredgewidth=0, label="individual mice"),
          Line2D([0], [0], color=st["color"], lw=1.3, ls=st["linestyle"], marker=st["marker"], markersize=3.5,
                 label=f"{st['label']}, mean ± SEM (n = {len(animals)})")]
    plt.tight_layout()
    leg = fig.legend(handles=h_, fontsize=FS - 2.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.0),
                     ncol=2, handletextpad=0.3, columnspacing=1.2)
    plt.savefig(out_path, bbox_inches="tight", dpi=300, bbox_extra_artists=(leg,))
    plt.close(fig)


# ======================================================================= Supp Fig 5
def plot_k_selection(sil, stab, datasets, ds_style, out_path):
    """Silhouette (left) and resampling stability (right, mean pairwise ARI and 95%
    range) by k, one line per data set."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.2, 2.3))
    rows = []
    for ds in datasets:
        ks = sorted(sil[ds])
        st = ds_style[ds]
        a1.plot(ks, [sil[ds][k] for k in ks], marker=st["marker"], color=st["color"], ls=st["linestyle"], ms=3.5,
                lw=1, label=st["label"])
        m = [stab[ds][k]["mean_ari"] for k in ks]
        lo = [stab[ds][k]["ci95_low"] for k in ks]
        hi = [stab[ds][k]["ci95_high"] for k in ks]
        a2.errorbar(ks, m, yerr=[np.subtract(m, lo), np.subtract(hi, m)], marker=st["marker"], color=st["color"],
                    ls=st["linestyle"], ms=3.5, lw=1, capsize=2, label=st["label"])
        for k in ks:
            rows.append({"data_set": st["label"], "k": k, "silhouette": sil[ds][k], "stability_mean_ari": stab[ds][k]["mean_ari"],
                         "stability_ci95_low": stab[ds][k]["ci95_low"], "stability_ci95_high": stab[ds][k]["ci95_high"]})
    for ax, yl in ((a1, "silhouette"), (a2, "stability (pairwise ARI)")):
        ax.set_xlabel("k (clusters)", fontsize=FS)
        ax.set_ylabel(yl, fontsize=FS)
        ax.axvline(3, color="black", lw=0.5, ls=":")
        clean_axes(ax)
    a1.legend(fontsize=FS - 2.5, frameon=False)
    record(out_path, pd.DataFrame(rows),
           note="One row per (data set, k): silhouette (K-means on that data set alone, standardised on it) and "
                "session-bootstrap stability (mean and 95% range of pairwise adjusted Rand index)")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_profiles_agreement(profiles, agreement, features, sources, src_style, mouse_sets, ds_label, out_path,
                            state_colors):
    """Top: per feature, the value of each state under each source (marmoset model
    centroids, mouse-fitted centroids, mouse trials labelled by the marmoset model).
    Bottom: contingency of marmoset-model vs mouse-model labels on mouse trials
    (row-normalised), with ARI and % same label."""
    states = ["Exploitation", "Exploration", "Bias"]
    nf = len(features)
    fig = plt.figure(figsize=(1.9 * max(nf, len(mouse_sets)) + 0.8, 4.6))
    gs = fig.add_gridspec(2, max(nf, len(mouse_sets)), height_ratios=[1, 1.05], hspace=0.6, wspace=0.55)
    rows = []
    for j, f in enumerate(features):
        ax = fig.add_subplot(gs[0, j])
        for si, src in enumerate(sources):
            st = src_style[src]
            y = [profiles[src].get(s, {}).get(f, np.nan) for s in states]
            ax.scatter(np.arange(3) + (si - (len(sources) - 1) / 2) * 0.13, y, marker=st["marker"],
                       facecolors=st.get("face", st["color"]), edgecolors=st["color"], s=16, lw=0.8,
                       label=st["label"], zorder=5)
            for s, yy in zip(states, y):
                rows.append({"feature": f, "state": s, "source": st["label"], "value": yy})
        ax.set_xticks(range(3))
        ax.set_xticklabels(states, fontsize=FS - 2.5, rotation=30, ha="right")
        for t, s in zip(ax.get_xticklabels(), states):
            t.set_color(state_colors.get(s, "black"))
        ax.set_title(f, fontsize=FS - 1.5)
        clean_axes(ax)
    fig.axes[nf - 1].legend(fontsize=FS - 3, frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    trows = []
    for j, ms in enumerate(mouse_sets):
        ax = fig.add_subplot(gs[1, j])
        ag = agreement[ms]
        tab = pd.DataFrame(ag["contingency_rows_marmoset_model_cols_mouse_model"]).T.loc[states, states].astype(float)
        frac = tab.div(tab.sum(axis=1), axis=0)
        ax.imshow(frac.to_numpy(), cmap="Greys", vmin=0, vmax=1)
        for r_ in range(3):
            for c_ in range(3):
                ax.text(c_, r_, f"{frac.iloc[r_, c_]:.2f}", ha="center", va="center", fontsize=FS - 2.5,
                        color="white" if frac.iloc[r_, c_] > 0.55 else "black")
                trows.append({"mouse_data_set": ds_label[ms], "marmoset_model_label": states[r_],
                              "mouse_model_label": states[c_], "n_trials": int(tab.iloc[r_, c_]),
                              "row_fraction": frac.iloc[r_, c_], "ari": ag["ari"], "pct_same_label": ag["pct_same_label"]})
        ax.set_xticks(range(3)); ax.set_yticks(range(3))
        ax.set_xticklabels(states, fontsize=FS - 3, rotation=30, ha="right")
        ax.set_yticklabels(states, fontsize=FS - 3)
        ax.set_xlabel("mouse-fitted model", fontsize=FS - 2)
        ax.set_ylabel("marmoset model", fontsize=FS - 2)
        ax.set_title(f"{ds_label[ms]}\nARI {ag['ari']:.2f}, same label {ag['pct_same_label']:.1f}%", fontsize=FS - 2)
    record(out_path, pd.DataFrame(rows), suffix="profiles",
           note="One row per (feature, state, source): marmoset-model centroid, mouse-fitted centroid (raw feature "
                "scale), or mean feature of mouse trials labelled by the marmoset model")
    record(out_path, pd.DataFrame(trows), suffix="agreement",
           note="One row per (mouse data set, marmoset-model label, mouse-model label): trials and row fraction; ARI "
                "and % same label over all labelled trials")
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_model_reproduction(real_sim, states, groups, style, config, out_path, state_colors, tests):
    """Real occupancy (x) vs each animal's own fitted model simulated on its own
    sessions (y, mean over simulations), one axis per state, identity line."""
    ac = config["plotting"]["animal_colors"]
    fig, axes = plt.subplots(1, len(states), figsize=(1.95 * len(states) + 1.4, 2.25))
    rows = []
    for ax, s in zip(axes, states):
        d = real_sim[real_sim["state"] == s]
        lo, hi = min(d["real"].min(), d["sim"].min()), max(d["real"].max(), d["sim"].max())
        pad = 0.05 * (hi - lo + 1e-3)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="black", lw=0.5, ls=":")
        for g in groups:
            dg = d[d["group"] == g].set_index("Animal_Name")
            ax.scatter(dg["real"], dg["sim"], s=14, marker=style[g]["marker"],
                       c=_dot_colors(dg["real"], g, style, ac), edgecolors="none", zorder=5)
        ax.set_xlabel("real occupancy", fontsize=FS - 1)
        txt = "\n".join(f"{style[g]['label']}: Δ {tests[s][g]['mean_diff_b_minus_a']:+.3f}, {_p_text(tests[s][g]['p'])}"
                        for g in groups if tests[s][g].get("p") is not None)
        ax.set_title(s, fontsize=FS - 1, color=state_colors.get(s, "black"))
        ax.text(0.02, 0.98, txt, transform=ax.transAxes, ha="left", va="top", fontsize=FS - 3.5)
        clean_axes(ax)
        rows += d.assign(group=d["group"].map(lambda g: style[g]["label"])).to_dict(orient="records")
    axes[0].set_ylabel("own model, simulated\n(mean of simulations)", fontsize=FS - 1)
    leg = group_legend(axes[-1], groups, style, sort_animals(
        list(real_sim.loc[real_sim["group"] == MARMOSET, "Animal_Name"].unique()), config["plotting"]["animal_order"]), ac)
    record(out_path, pd.DataFrame(rows),
           note="One row per (state, animal): real occupancy at 80-20 (post-reversal window excluded) and the mean over "
                "simulations of the animal's own fitted model on its own sessions, labelled with the same K-means model")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300, bbox_extra_artists=(leg,))
    plt.close(fig)


def plot_scheme_robustness(wide, rm, order, states, schemes, scheme_labels, groups, style, config, out_path,
                           state_colors, cond_to_p):
    """Rows = states, columns = labelling schemes. Each cell: both species on a common
    most-to-least-predictable schedule axis, animal dots (marmosets in their own
    colours), mean +/- SEM joined across schedules, one-way RM ANOVA per species in
    the title. wide: {scheme: {group: {state: DataFrame animals x schedules}}};
    rm: {scheme: {group: {state: fig8_kmeans.rm_stats}}}."""
    ac = config["plotting"]["animal_colors"]
    rng = np.random.default_rng(config["random_seed"])
    allc = sorted({c for g in groups for c in order[g]}, key=lambda c: -cond_to_p[c])
    xpos = {c: i for i, c in enumerate(allc)}
    off = {g: (i - (len(groups) - 1) / 2) * 0.2 for i, g in enumerate(groups)}
    fig, axes = plt.subplots(len(states), len(schemes), figsize=(2.1 * len(schemes) + 0.7, 2.15 * len(states)),
                             squeeze=False, sharey="row")
    rows, grows = [], []
    for i, s in enumerate(states):
        for j, sc in enumerate(schemes):
            ax = axes[i, j]
            for g in groups:
                w = wide[sc][g][s]
                st = rm[sc][g][s]
                mx, mm, ms = [], [], []
                for c in order[g]:
                    v = w[c].dropna()
                    x = xpos[c] + off[g]
                    ax.scatter(x + jitter(rng, len(v), 0.05), v, s=8, c=_dot_colors(v, g, style, ac),
                               marker=style[g]["marker"], edgecolors="none", alpha=0.85, zorder=5)
                    mx.append(x); mm.append(v.mean()); ms.append(v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0)
                    for a, val in v.items():
                        rows.append({"scheme": scheme_labels[sc], "state": s, "group": style[g]["label"], "schedule": c,
                                     "p_high": cond_to_p[c], "Animal_Name": a, "occupancy": val})
                    grows.append({"scheme": scheme_labels[sc], "state": s, "group": style[g]["label"], "schedule": c,
                                  "p_high": cond_to_p[c], "mean": mm[-1], "sem": ms[-1], "n_animals": len(v),
                                  "rm_anova_F": st["rm_anova"]["F"], "rm_anova_df_num": st["rm_anova"]["df_num"],
                                  "rm_anova_df_den": st["rm_anova"]["df_den"], "rm_anova_p": st["rm_anova"]["p"]})
                ax.errorbar(mx, mm, yerr=ms, color=style[g]["color"], ls=style[g]["linestyle"], lw=1.0, capsize=2,
                            zorder=8)
            txt = "\n".join(f"{style[g]['label']}: F({rm[sc][g][s]['rm_anova']['df_num']},"
                            f"{rm[sc][g][s]['rm_anova']['df_den']}) = {rm[sc][g][s]['rm_anova']['F']:.1f}, "
                            f"{_p_text(rm[sc][g][s]['rm_anova']['p'])}" for g in groups)
            head = f"{scheme_labels[sc]}\n" if i == 0 else ""
            ax.set_title(head + f"{s}\n" + txt, fontsize=FS - 2.5, color=state_colors.get(s, "black"))
            ax.set_xticks(range(len(allc)))
            ax.set_xticklabels([c.replace("-", "/") for c in allc], fontsize=FS - 2)
            ax.set_xlim(-0.5, len(allc) - 0.5)
            if i == len(states) - 1:
                ax.set_xlabel("less predictable  →", fontsize=FS - 1)
            if j == 0:
                ax.set_ylabel(f"{s}\nfraction of trials", fontsize=FS - 1)
            clean_axes(ax)
    animals = sort_animals(list(wide[schemes[0]][MARMOSET][states[0]].index), config["plotting"]["animal_order"])
    record(out_path, pd.DataFrame(rows), suffix="animal_values",
           note="One row per (labelling scheme, state, species, schedule, animal) (dots): occupancy, first 5 "
                "post-reversal trials excluded; Bias = Left + Right Bias")
    record(out_path, pd.DataFrame(grows), suffix="group_means",
           note="One row per (scheme, state, species, schedule): mean and SEM across animals (lines) and the one-way "
                "RM ANOVA of that species and state under that scheme")
    plt.tight_layout()
    leg = group_legend_below(fig, groups, style, animals, ac)
    plt.savefig(out_path, bbox_inches="tight", dpi=300, bbox_extra_artists=(leg,))
    plt.close(fig)


def plot_model_reproduction_agents(real_sim, agents, agent_labels, states, groups, style, config, out_path, state_colors,
                                   tests, summary):
    """Rows = agents (e.g. the choice-history agent and the sticky Q-learning model),
    columns = states. Each axis: real occupancy (x) vs the animal's own agent
    simulated on its own 80-20 sessions (y, mean over simulations), identity line;
    text gives the mean simulated-minus-real difference, the largest |difference| and the
    paired-t p per species. real_sim: long DataFrame with agent, group, Animal_Name,
    state, real, sim. tests/summary: {agent: {state: {group: ...}}}."""
    ac = config["plotting"]["animal_colors"]
    fig, axes = plt.subplots(len(agents), len(states), figsize=(2.0 * len(states) + 1.6, 2.15 * len(agents)),
                             squeeze=False)
    rows = []
    for j, s in enumerate(states):
        d_all = real_sim[real_sim["state"] == s]
        lo, hi = min(d_all["real"].min(), d_all["sim"].min()), max(d_all["real"].max(), d_all["sim"].max())
        pad = 0.05 * (hi - lo + 1e-3)
        for i, ag in enumerate(agents):
            ax = axes[i, j]
            d = d_all[d_all["agent"] == ag]
            ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="black", lw=0.5, ls=":")
            for g in groups:
                dg = d[d["group"] == g].set_index("Animal_Name")
                ax.scatter(dg["real"], dg["sim"], s=14, marker=style[g]["marker"],
                           c=_dot_colors(dg["real"], g, style, ac), edgecolors="none", zorder=5)
            ax.set_xlim(lo - pad, hi + pad); ax.set_ylim(lo - pad, hi + pad)
            txt = "\n".join(f"{style[g]['label']}: Δ {summary[ag][s][g]['mean_sim_minus_real']:+.3f} "
                            f"(max {summary[ag][s][g]['max_abs_sim_minus_real']:.3f}), {_p_text(tests[ag][s][g]['p'])}"
                            for g in groups)
            ax.text(0.02, 0.98, txt, transform=ax.transAxes, ha="left", va="top", fontsize=FS - 3.5)
            if i == 0:
                ax.set_title(s, fontsize=FS - 1, color=state_colors.get(s, "black"))
            if i == len(agents) - 1:
                ax.set_xlabel("real occupancy", fontsize=FS - 1)
            if j == 0:
                ax.set_ylabel(f"{agent_labels[ag]}\nsimulated occupancy", fontsize=FS - 1.5)
            clean_axes(ax)
            rows += d.assign(agent=agent_labels[ag], group=d["group"].map(lambda g: style[g]["label"])).to_dict(orient="records")
    leg = group_legend(axes[0, -1], groups, style, sort_animals(
        list(real_sim.loc[real_sim["group"] == MARMOSET, "Animal_Name"].unique()), config["plotting"]["animal_order"]), ac)
    record(out_path, pd.DataFrame(rows),
           note="One row per (agent, state, animal): real occupancy at 80-20 (first 5 post-reversal trials excluded) and "
                "the mean over simulations of the animal's own fitted agent on its own 80-20 sessions, labelled with the "
                "same K-means model")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300, bbox_extra_artists=(leg,))
    plt.close(fig)



# ======================================================================= mockup panels (new Figs 7 and 8)
# Added 2026-11-20 for the page mockups of the NEW Figure 7 (marmosets and mice at a matched
# 80/20 schedule: Fig 9 panels a, b, d, e) and NEW Figure 8 (reward predictability, marmosets vs
# Beron mice: Fig 9 panel f without PT2026, a new shared-step panel and the Beron practice
# control). Drawn in the submitted figures' house style (pages 06 and 08 of the v11 submission):
# Arial 8 pt tick and axis labels, 6 pt frameless legends, lower-case labels, state-coloured
# bold titles, bars with individual dots (mean +/- SEM, capsize 3), stars over a plain bracket,
# the frozen strategy as a grey 95% range with a grey open diamond. Each panel fills a block of
# config fig9.mockup_blocks_in (inches, whole panel without its letter), with axes placed in
# inches and saved with bbox_inches="tight". Only the drawing is new: every plotted value comes
# from the notebook's existing dataframes and tests, and the Source Data tables of the panels
# drawn in place keep their file names and columns.
from matplotlib.colors import to_rgba
from .style import abbrev

LEG = 6          # legend font size
TFS = 8          # tick / axis label size


def _mk(config, key):
    W, H = config["fig9"]["mockup_blocks_in"][key]
    return plt.figure(figsize=(W, H))


def _ax(fig, l, b, w, h):
    W, H = fig.get_size_inches()
    ax = fig.add_axes([l / W, b / H, w / W, h / H])
    return ax


def _finish(ax, config):
    p = config["plotting"]
    clean_axes(ax)
    for s in ("left", "bottom"):
        ax.spines[s].set_linewidth(p["line_width"])
    ax.tick_params(axis="both", labelsize=TFS, length=p["tick_length"], width=p["line_width"])


def _disp(g, config):
    return config["fig9"]["group_display"].get(g, g)


def _title(ax, s, state_colors, pad=3, sub=None):
    ax.set_title(s, fontsize=TFS, fontweight="bold", color=state_colors.get(s, "black"), pad=pad + (8 if sub else 0))
    if sub:
        ax.text(0.5, 1.0, sub, transform=ax.transAxes, ha="center", va="bottom", fontsize=LEG,
                color=state_colors.get(s, "black"))


def _star_line(ax, x1, x2, y, p, dy):
    """Significance as on submitted page 08: a plain horizontal line, stars (or ns) above."""
    ax.plot([x1, x2], [y, y], color="black", lw=0.6, solid_capstyle="butt", clip_on=False)
    st = _stars(p)
    ax.text((x1 + x2) / 2, y + (0.1 if st != "ns" else 0.35) * dy, st, ha="center", va="bottom",
            fontsize=TFS if st not in ("ns", "n.d.") else LEG, clip_on=False)


def _bar_dots(ax, x, series, g, style, ac, rng, face, width=0.7, s=11, half=0.17):
    """Bar = mean, black SEM error bar (capsize 3), per-animal dots (marmosets in their own
    colours, white edge as submitted 6c; mice in the group colour and marker)."""
    v = series.dropna().astype(float)
    m = v.mean()
    e = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0
    ax.bar([x], [m], width, color=face, edgecolor="black", linewidth=0.5, zorder=1)
    ax.errorbar([x], [m], yerr=[e], fmt="none", ecolor="black", elinewidth=0.75, capsize=3, capthick=0.75, zorder=3)
    ax.scatter(x + jitter(rng, len(v), half), v.to_numpy(), s=s, c=_dot_colors(v, g, style, ac),
               marker=style[g]["marker"], edgecolors="white", linewidths=0.3, zorder=4)
    return float(max(v.max(), m + e))


def _group_ticks(ax, groups, config, rot=40):
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([_disp(g, config) for g in groups], fontsize=TFS, rotation=rot, ha="right",
                       rotation_mode="anchor")
    ax.set_xlim(-0.6, len(groups) - 0.4)


def _animal_handles(animals, config, s=3.6):
    ac = config["plotting"]["animal_colors"]
    return [Line2D([0], [0], marker="o", ls="none", markerfacecolor=ac.get(a, "#888888"), markeredgecolor="white",
                   markeredgewidth=0.3, markersize=s, label=lab) for a, lab in zip(animals, abbrev(animals, config))]


def _mouse_handles(groups, style, config, s=3.6, lines=True):
    """One entry per group: marker (dots) and line style (group means); the marmoset entry is the
    group mean line only (its dots are the animal entries)."""
    h = []
    for g in groups:
        if g == MARMOSET and not lines:
            continue
        h.append(Line2D([0], [0], marker=None if g == MARMOSET else style[g]["marker"],
                        ls=style[g]["linestyle"] if lines else "none", color=style[g]["color"], lw=1.0,
                        markerfacecolor=style[g]["color"], markeredgecolor="white", markeredgewidth=0.3,
                        markersize=s, label=(f"{_disp(g, config)}, mean" if g == MARMOSET else _disp(g, config))))
    return h


def _strategy_handle():
    return (Line2D([0], [0], color=NULL_COLOR, lw=2.0, solid_capstyle="butt"),
            Line2D([0], [0], marker="D", ls="none", markerfacecolor="white", markeredgecolor=NULL_COLOR,
                   markeredgewidth=0.8, markersize=3.5))


def _shared_legend(fig, x, y_top, animals, groups, style, config, extra=()):
    """Marmoset animals (two-letter names) under a 'marmoset' heading, then one entry per mouse
    group, then any extra (handle, label) pairs; placed with its top-left corner at (x, y_top)
    inches."""
    from matplotlib.legend_handler import HandlerTuple
    W, H = fig.get_size_inches()
    h1 = _animal_handles(animals, config)
    l1 = fig.legend(handles=h1, loc="upper left", bbox_to_anchor=(x / W, y_top / H), frameon=False, fontsize=LEG,
                    title="marmoset", title_fontsize=LEG, alignment="left", handletextpad=0.2, labelspacing=0.25,
                    borderaxespad=0, borderpad=0, ncol=1)
    hs = _mouse_handles(groups, style, config)
    labs = [h.get_label() for h in hs]
    for h, lab in extra:
        hs.append(h); labs.append(lab)
    n1 = len(h1) + 1
    y2 = y_top - (n1 * 0.105 + 0.06)
    l2 = fig.legend(handles=hs, labels=labs, loc="upper left", bbox_to_anchor=(x / W, y2 / H), frameon=False,
                    fontsize=LEG, handletextpad=0.3, labelspacing=0.3, borderaxespad=0, borderpad=0,
                    handler_map={tuple: HandlerTuple(ndivide=1, pad=0)}, handlelength=1.9)
    return (l1, l2)


def _save(fig, out_path, extra=()):
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.01, dpi=300, bbox_extra_artists=tuple(extra) or None)
    plt.close(fig)


# ----------------------------------------------------------------------- Fig 7a
def plot_block_lengths_mock(blocks_by_group, summaries, style, config, out_path, xmax=150, binw=2):
    """Cumulative distribution of trials per complete block at 80/20, one line per group, median
    dotted; legend gives each group's median (the reversal rules and schedules go in the legend
    text). Same Source Data tables as plot_block_lengths."""
    fig = _mk(config, "fig7_a")
    ax = _ax(fig, 0.42, 0.33, 1.83, 1.5)
    edges = np.arange(0, max(xmax, 1) + binw, binw)
    rows, crows, over_rows = [], [], {}
    for g, lens in blocks_by_group.items():
        lens = np.sort(np.asarray(lens, float))
        sm = summaries[g]
        over_rows[g] = float(np.mean(lens > xmax))
        xs = np.unique(lens)
        cdf = np.searchsorted(lens, xs, side="right") / len(lens)
        ax.step(np.r_[0, xs], np.r_[0, cdf], where="post", color=style[g]["color"], ls=style[g]["linestyle"], lw=1.2,
                label=f"{_disp(g, config)}, median {sm['median']:.0f}")
        ax.axvline(sm["median"], color=style[g]["color"], ls=":", lw=0.7)
        for x_, c_ in zip(xs, cdf):
            crows.append({"group": style[g]["label"], "trials_per_block": x_, "cumulative_fraction_of_blocks": c_})
        h, _ = np.histogram(np.clip(lens, 0, edges[-1] - 1e-9), bins=edges)
        for lo, n in zip(edges[:-1], h):
            rows.append({"group": style[g]["label"], "bin_start_trials": lo, "bin_end_trials": lo + binw,
                         "n_blocks": int(n), "fraction_of_blocks": n / len(lens)})
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, 1.02)
    ax.set_xticks([0, 50, 100, 150])
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_xlabel("trials per block", fontsize=TFS, labelpad=2)
    ax.set_ylabel("cumulative fraction of blocks", fontsize=TFS, labelpad=2)
    ax.legend(fontsize=LEG, frameon=False, loc="lower right", handlelength=2.2, borderaxespad=0.1, labelspacing=0.3)
    _finish(ax, config)
    record(out_path, pd.DataFrame(crows), suffix="cumulative",
           note="One row per (group, block length): cumulative fraction of complete blocks (not a session's first or "
                "last block) at 80-20 (step lines)")
    record(out_path, pd.DataFrame(rows), suffix="histogram",
           note=f"One row per (group, {binw}-trial bin): number and fraction of complete blocks at 80-20; the last bin "
                f"pools blocks of >= {edges[-2]:.0f} trials")
    record(out_path, pd.DataFrame([{"group": style[g]["label"], **{k: v for k, v in summaries[g].items() if k != 'iqr'},
                                    "iqr_low": summaries[g]["iqr"][0], "iqr_high": summaries[g]["iqr"][1],
                                    f"fraction_of_blocks_longer_than_{xmax}_not_drawn": over_rows[g]}
                                   for g in blocks_by_group]), suffix="summary",
           note=f"One row per group: median (dotted line; in the legend), IQR and other summaries of trials per complete "
                f"block at 80-20; the x axis stops at {xmax} trials (fraction of longer blocks in the last column)")
    _save(fig, out_path)


# ----------------------------------------------------------------------- Fig 7b
def plot_reversal_performance_mock(aligned, perf_values, perf_tests, groups, style, config, out_path):
    """p(high prob choice) and p(switch) around reversals (mean +/- SEM across animals), then
    late-block accuracy and switch rate as bars (mean +/- SEM) with per-animal dots; stars from
    the Welch p vs marmosets (manifest panel_b ... welch_vs_marmoset). Same Source Data tables
    as plot_reversal_performance."""
    ac = config["plotting"]["animal_colors"]
    rng = np.random.default_rng(config["random_seed"])
    fig = _mk(config, "fig7_b")
    b, h = 0.62, 1.03
    axes = [_ax(fig, 0.37, b, 1.0, h), _ax(fig, 1.78, b, 1.0, h), _ax(fig, 3.2, b, 0.58, h), _ax(fig, 4.27, b, 0.58, h)]
    rows = []
    for ax, (meas, ylab, ylim, yt) in zip(axes[:2], (("High_Prob", "p(high prob choice)", (0, 1), [0, 0.5, 1]),
                                                      ("PhysicalSwitch", "p(switch)", (0, 0.3), [0, 0.1, 0.2, 0.3]))):
        for g in groups:
            s = aligned[meas][g]
            ax.fill_between(s["position"], s["mean"] - s["sem"], s["mean"] + s["sem"], color=style[g]["color"],
                            alpha=0.18, lw=0)
            ax.plot(s["position"], s["mean"], ls=style[g]["linestyle"], color=style[g]["color"], lw=1.1,
                    label=_disp(g, config))
            rows += [{"measure": meas, "group": style[g]["label"], **r} for r in s.to_dict(orient="records")]
        ax.axvline(-0.5, color="black", lw=0.5, ls=":", alpha=0.6)
        ax.set_xlabel("trials from reversal", fontsize=TFS, labelpad=2)
        ax.set_ylabel(ylab, fontsize=TFS, labelpad=2)
        ax.set_ylim(*ylim); ax.set_yticks(yt)
        ax.set_xticks([-10, 0, 10, 20])
        _finish(ax, config)
    axes[0].legend(fontsize=LEG, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3,
                   handlelength=2.0, handletextpad=0.4, columnspacing=0.9, borderaxespad=0.1)
    prow, grow = [], []
    for ax, (meas, ylab, ylim, yt) in zip(axes[2:], (("late_block_accuracy", "late-block accuracy", (0, 1.0), [0, 0.5, 1]),
                                                      ("switch_rate", "switch rate", (0, 0.3), [0, 0.1, 0.2, 0.3]))):
        vals = {g: perf_values[g][meas] for g in groups}
        tops = [_bar_dots(ax, i, vals[g], g, style, ac, rng, to_rgba(style[g]["color"], 0.28), width=0.72, s=8)
                for i, g in enumerate(groups)]
        span = ylim[1] - ylim[0]
        y = max(tops) + 0.06 * span
        for i, g in enumerate(groups):
            if g == MARMOSET or g not in perf_tests[meas]:
                continue
            _star_line(ax, 0, i, y, perf_tests[meas][g]["p"], 0.05 * span)
            y += 0.14 * span
        ax.set_ylim(*ylim); ax.set_yticks(yt)
        _group_ticks(ax, groups, config)
        ax.set_ylabel(ylab, fontsize=TFS, labelpad=2)
        _finish(ax, config)
        prow += _rows(vals, meas, style)
        grow += _grows(vals, meas, style, perf_tests[meas], "p")
    record(out_path, pd.DataFrame(rows), suffix="reversal_aligned",
           note="Left: one row per (measure, group, trial position from reversal; 0 = first trial of the new block): "
                "mean across animals of each animal's mean, SEM, n animals. Pre-reversal positions come only from the "
                "block before, post-reversal positions only from the new block")
    record(out_path, pd.DataFrame(prow), suffix="animal_values",
           note="Right: one row per (measure, animal) (dots): late-block accuracy (p(high prob choice) on trials 10-19 "
                "after a reversal) and overall switch rate at 80-20")
    record(out_path, pd.DataFrame(grow), suffix="group_means",
           note="Right: mean and SEM across animals per group (bars); Welch t-test vs marmosets (t, Welch df, p; stars)")
    _save(fig, out_path)


# ----------------------------------------------------------------------- Fig 7c
def plot_state_occupancy_mock(values, tests, states, groups, style, config, out_path, state_colors, p_key="p_holm",
                              note=""):
    """One axis per state: bars (state colour, mean +/- SEM) per group with per-animal dots;
    stars from the Holm-adjusted Welch p vs marmosets. The figure's shared animal / group legend
    sits at the right. Same Source Data tables as plot_group_measures."""
    ac = config["plotting"]["animal_colors"]
    rng = np.random.default_rng(config["random_seed"])
    fig = _mk(config, "fig7_c")
    b, h, w = 0.6, 1.05, 1.12
    lefts = [0.42 + i * 1.54 for i in range(len(states))]
    rows, grows = [], []
    for j, (l, s) in enumerate(zip(lefts, states)):
        ax = _ax(fig, l, b, w, h)
        tops = [_bar_dots(ax, i, values[s][g], g, style, ac, rng, state_colors.get(s, "#cccccc"), width=0.72, s=8)
                for i, g in enumerate(groups)]
        top = max(tops)
        ymax = 1.0 if top > 0.5 else (0.6 if top > 0.3 else 0.4)
        span = ymax
        y = top + 0.07 * span
        for i, g in enumerate(groups):
            if g == MARMOSET or g not in tests[s]:
                continue
            _star_line(ax, 0, i, y, tests[s][g].get(p_key), 0.05 * span)
            y += 0.15 * span
        ax.set_ylim(0, max(ymax, y))
        ax.set_yticks(np.round(np.linspace(0, ymax, 3), 2))
        _group_ticks(ax, groups, config)
        if j == 0:
            ax.set_ylabel("fraction of trials", fontsize=TFS, labelpad=2)
        _title(ax, s, state_colors, pad=2)
        _finish(ax, config)
        rows += _rows(values[s], s, style)
        grows += _grows(values[s], s, style, tests[s], p_key)
    animals = sort_animals(list(values[states[0]][MARMOSET].index), config["plotting"]["animal_order"])
    legs = _shared_legend(fig, lefts[-1] + w + 0.3, b + h + 0.2, animals, groups, style, config)
    record(out_path, pd.DataFrame(rows), suffix="animal_values", note="One row per (measure, animal) (dots)" + note)
    record(out_path, pd.DataFrame(grows), suffix="group_means",
           note="One row per (measure, group): mean and SEM across animals (bars); Welch t-test vs marmosets (t, Welch "
                "df, p, Holm-adjusted p across the four states); p_shown is the value behind the stars")
    _save(fig, out_path, legs)


# ----------------------------------------------------------------------- Fig 7d
def _signed(x, nd=3):
    """+0.012 / −0.012 (true minus sign) for the Figure 7d subtitles."""
    return f"{x:+.{nd}f}".replace("-", "\u2212")


def plot_task_strategy_mock(decomp, real_values, mouse_groups, states, style, config, out_path, state_colors,
                            no_split_states=None):
    """Rows: marmoset vs one mouse group. Columns: states. x = session structure; one line per
    set of frozen strategies (each animal's frozen choice-history strategy, mean over
    simulations, mean +/- SEM across animals; small dots = animals); open markers = observed
    occupancy of each group on its own sessions. Title: state; under it the split of the
    simulated gap into task (sessions) and strategy parts. Same Source Data as plot_task_policy.
    A panel is marked "task × strategy interaction" instead of split when the two lines cross
    (fig9_cross_species.strategy_effect_reverses), per mouse group and state (26 Nov 2026; Bias had
    been marked in both groups). Pass no_split_states to force the old per-state labels."""
    from ..behavior_metrics.fig9_cross_species import strategy_effect_reverses
    ac = config["plotting"]["animal_colors"]
    rng = np.random.default_rng(config["random_seed"])
    fig = _mk(config, "fig7_d")
    w, h = 1.38, 1.22
    lefts = [0.45 + i * 1.8 for i in range(len(states))]
    bottoms = [2.27, 0.4][:len(mouse_groups)]
    rows, grows, legs = [], [], []
    for r, mg in enumerate(mouse_groups):
        for c, s in enumerate(states):
            ax = _ax(fig, lefts[c], bottoms[r], w, h)
            d = decomp[mg][s]
            cells = d["_cells_by_animal"]
            for pol, keys, off in ((MARMOSET, ("RR", "RO"), -0.08), (mg, ("OR", "OO"), 0.08)):
                means, sems = [], []
                for xi, k in enumerate(keys):
                    v = cells[k].dropna()
                    ax.scatter(np.full(len(v), xi + off) + jitter(rng, len(v), 0.035), v, s=5,
                               c=_dot_colors(v, pol, style, ac), marker=style[pol]["marker"], edgecolors="none",
                               alpha=0.6, zorder=4)
                    means.append(v.mean()); sems.append(v.std(ddof=1) / np.sqrt(len(v)))
                    task = MARMOSET if xi == 0 else mg
                    for a, val in v.items():
                        rows.append({"mouse_group": style[mg]["label"], "state": s, "policy_group": style[pol]["label"],
                                     "task_structure": style[task]["label"], "Animal_Name": a,
                                     "simulated_occupancy_mean_over_sims": val})
                    grows.append({"mouse_group": style[mg]["label"], "state": s, "policy_group": style[pol]["label"],
                                  "task_structure": style[task]["label"], "mean": means[-1], "sem": sems[-1],
                                  "n_animals": len(v)})
                ax.errorbar(np.array([0, 1]) + off, means, yerr=sems, color=style[pol]["color"], ls=style[pol]["linestyle"],
                            marker=style[pol]["marker"], ms=3.2, lw=1.0, elinewidth=0.75, capsize=3, capthick=0.75,
                            zorder=8)
            for xi, g in ((0, MARMOSET), (1, mg)):
                rv = real_values[g][s].dropna()
                ax.scatter([xi + (0.27 if xi == 0 else -0.27)], [rv.mean()], marker=style[g]["marker"], s=26,
                           facecolors="white", edgecolors=style[g]["color"], linewidths=1.0, zorder=9)
                grows.append({"mouse_group": style[mg]["label"], "state": s, "policy_group": f"REAL {style[g]['label']}",
                              "task_structure": style[g]["label"], "mean": rv.mean(),
                              "sem": rv.std(ddof=1) / np.sqrt(len(rv)), "n_animals": len(rv)})
            interaction = (s in no_split_states) if no_split_states is not None else strategy_effect_reverses(d)
            # 26 Nov 2026: the split is given in occupancy units (marmoset minus mouse; task + strategy = the
            # simulated species difference), not as percentages, which exceed 100% when the effects differ in sign.
            sub = ("task × strategy interaction" if interaction else
                   f"task {_signed(d['task_effect'])} | strategy {_signed(d['policy_effect'])}")
            _title(ax, s, state_colors, pad=2, sub=sub)
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["marmoset\nsessions", f"{_disp(mg, config)}\nsessions"], fontsize=TFS - 1)
            ax.set_xlim(-0.45, 1.45)
            ax.yaxis.set_major_locator(plt.MaxNLocator(3))
            if c == 0:
                ax.set_ylabel("fraction of trials", fontsize=TFS, labelpad=2)
            _finish(ax, config)
            ax.tick_params(axis="x", labelsize=TFS - 1)
        hs = [Line2D([0], [0], color=style[g]["color"], ls=style[g]["linestyle"], marker=style[g]["marker"], ms=3.2,
                     lw=1.0, label=f"{_disp(g, config)}\nfrozen strategies") for g in (MARMOSET, mg)]
        hs += [Line2D([0], [0], marker=style[g]["marker"], ls="none", markerfacecolor="white",
                      markeredgecolor=style[g]["color"], markeredgewidth=1.0, markersize=4.5,
                      label=f"{_disp(g, config)},\nobserved") for g in (MARMOSET, mg)]
        W, H = fig.get_size_inches()
        legs.append(fig.legend(handles=hs, loc="upper left", bbox_to_anchor=((lefts[-1] + w + 0.12) / W,
                                                                             (bottoms[r] + h) / H),
                               frameon=False, fontsize=LEG, handlelength=2.0, labelspacing=0.6, borderaxespad=0,
                               borderpad=0))
    record(out_path, pd.DataFrame(rows), suffix="animal_values",
           note="One row per (mouse group row, state, strategy group, session structure, animal): the animal's frozen "
                "strategy (Fig9.json panel_e_task_vs_policy.agent: choice-history agent) run on that structure, "
                "occupancy (post-reversal window excluded) averaged over simulations (small dots)")
    record(out_path, pd.DataFrame(grows), suffix="group_means",
           note="One row per cell: mean and SEM across animals of simulated occupancy (lines), and the observed occupancy "
                "of each group on its own sessions (open markers; policy_group starts with REAL)")
    _save(fig, out_path, legs)


# ----------------------------------------------------------------------- Fig 8a
IDEAL_COLOR = "#555555"   # ideal Bayesian observer markers (RA14), darker than the frozen-strategy grey


def _strategy_bar(ax, x, mean, lo, hi):
    ax.plot([x, x], [lo, hi], color=NULL_COLOR, lw=2.0, solid_capstyle="butt", zorder=2)
    ax.scatter([x], [mean], marker="D", s=11, facecolors="white", edgecolors=NULL_COLOR, linewidths=0.8, zorder=3)


def plot_occupancy_by_schedule_mock(wide, order, states, groups, style, config, out_path, state_colors, cond_to_p,
                                    predictions):
    """Occupancy per schedule (100/0 -> 70/30), marmosets and Beron mice only: per-animal dots,
    mean +/- SEM joined across the schedules each species ran, and the frozen strategy's
    prediction (grey open diamond, grey 95% range) at each schedule after the one it was fitted
    on. No statistics in the titles (they are in the manifest and the Source Data)."""
    ac = config["plotting"]["animal_colors"]
    rng = np.random.default_rng(config["random_seed"])
    fig = _mk(config, "fig8_a")
    allc = sorted({c for g in groups for c in order[g]}, key=lambda c: -cond_to_p[c])
    xpos = {c: i for i, c in enumerate(allc)}
    off = {g: (-0.11 if i == 0 else 0.11) for i, g in enumerate(groups)}
    poff = {g: (-0.27 if i == 0 else 0.27) for i, g in enumerate(groups)}
    b, h, w = 0.48, 1.72, 1.63
    lefts = [0.42 + i * 2.0 for i in range(len(states))]
    rows, grows, prows = [], [], []
    for j, (l, s) in enumerate(zip(lefts, states)):
        ax = _ax(fig, l, b, w, h)
        for g in groups:
            ww = wide[g][s]
            mx, mm, ms = [], [], []
            for c in order[g]:
                v = ww[c].dropna()
                x = xpos[c] + off[g]
                ax.scatter(x + jitter(rng, len(v), 0.04), v, s=9, c=_dot_colors(v, g, style, ac), marker=style[g]["marker"],
                           edgecolors="white", linewidths=0.25, alpha=0.95, zorder=5)
                mx.append(x); mm.append(v.mean()); ms.append(v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0)
                for a, val in v.items():
                    rows.append({"state": s, "group": style[g]["label"], "schedule": c, "p_high": cond_to_p[c],
                                 "Animal_Name": a, "occupancy": val})
                grows.append({"state": s, "group": style[g]["label"], "schedule": c, "p_high": cond_to_p[c],
                              "mean": mm[-1], "sem": ms[-1], "n_animals": len(v)})
                pr = predictions.get(g, {}).get(s, {}).get(c)
                if pr is not None:
                    _strategy_bar(ax, xpos[c] + poff[g], *pr)
                    prows.append({"state": s, "group": style[g]["label"], "schedule": c, "fitted_schedule": order[g][0],
                                  "prediction_mean": pr[0], "prediction_ci95_low": pr[1], "prediction_ci95_high": pr[2]})
            ax.errorbar(mx, mm, yerr=ms, color=style[g]["color"], ls=style[g]["linestyle"], lw=1.0, elinewidth=0.75,
                        capsize=3, capthick=0.75, zorder=8)
        ax.set_xticks(range(len(allc)))
        ax.set_xticklabels([c.replace("-", "/") for c in allc], fontsize=TFS)
        ax.set_xlim(-0.5, len(allc) - 0.5)
        ax.set_xlabel("less predictable  →", fontsize=TFS, labelpad=2)
        ax.yaxis.set_major_locator(plt.MaxNLocator(4))
        if j == 0:
            ax.set_ylabel("fraction of trials", fontsize=TFS, labelpad=2)
        _title(ax, s, state_colors, pad=3)
        _finish(ax, config)
    animals = sort_animals(list(wide[MARMOSET][states[0]].index), config["plotting"]["animal_order"])
    legs = _shared_legend(fig, lefts[-1] + w + 0.3, b + h + 0.15, animals, groups, style, config,
                          extra=[(_strategy_handle(), "frozen strategy\n(mean, 95% range)")])
    record(out_path, pd.DataFrame(rows), suffix="animal_values",
           note="One row per (state, species, schedule, animal) (dots): occupancy (first 5 post-reversal trials "
                "excluded); Bias = Left + Right Bias. Marmosets (Figure 8 data set) and Beron et al. mice only")
    record(out_path, pd.DataFrame(grows), suffix="group_means",
           note="One row per (state, species, schedule): mean and SEM across animals (lines)")
    record(out_path, pd.DataFrame(prows), suffix="frozen_strategy_prediction",
           note="One row per (state, species, schedule): frozen-strategy prediction = observed group mean at the schedule "
                "the strategy was fitted on + the strategy's simulated mean change (and 95% range) (grey bars, open "
                "diamonds)")
    _save(fig, out_path, legs)


# ----------------------------------------------------------------------- Fig 8b
def plot_change_vs_strategy_mock(columns, between, states, style, config, out_path, state_colors, between_key,
                                 between_cols=(0, 1), ideal=None):
    """Change in occupancy against the frozen strategy, one axis per state. columns: list of
    dicts {"group", "step" (tick text), "cmp": {state: compare_to_null entry}}. Per column: each
    animal's observed change (dots), mean +/- SEM (group colour), the frozen strategy's
    across-animal mean change (grey open diamond) and 95% range (grey bar); stars = two-sided
    empirical p vs the strategy (p_two_sided_group). Bracket: species difference between the two
    shared-step columns, Welch p from `between[state][between_key]`.
    ideal (optional, added 2026-11-25): one entry per column, {state: {"thompson": mean, "greedy": mean}} from
    RA14.json ideal_occupancy, drawn as an open circle (choice in proportion to belief) and an open square (greedy)
    to the right of the frozen-strategy diamond: the ideal Bayesian observer's change on the same sessions."""
    ac = config["plotting"]["animal_colors"]
    rng = np.random.default_rng(config["random_seed"])
    fig = _mk(config, "fig8_b")
    b, h, w = 0.62, 1.55, 1.6
    lefts = [0.47 + i * 1.98 for i in range(len(states))]
    rows, grows, extra = [], [], []
    for j, (l, s) in enumerate(zip(lefts, states)):
        ax = _ax(fig, l, b, w, h)
        ax.axhline(0, color="black", lw=0.5, ls=":", zorder=0)
        tops, bots = [], []
        for i, col in enumerate(columns):
            g = col["group"]
            cmp_ = col["cmp"][s]
            v = pd.Series({a: pa["real"] for a, pa in cmp_["per_animal"].items()}).dropna()
            ax.scatter(i - 0.1 + jitter(rng, len(v), 0.05), v.to_numpy(), s=9, c=_dot_colors(v, g, style, ac),
                       marker=style[g]["marker"], edgecolors="white", linewidths=0.25, zorder=5)
            sem = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0
            mean_with_error(ax, [i - 0.1], [v.mean()], [sem], colors=style[g]["color"], width=0.26, lw=0.75, capsize=3)
            lo, hi = cmp_["null_group_ci95"]
            _strategy_bar(ax, i + 0.2, cmp_["null_group_mean"], lo, hi)
            tops.append(max(v.max(), v.mean() + sem, hi)); bots.append(min(v.min(), v.mean() - sem, lo))
            if ideal is not None and ideal[i] is not None:
                idl = ideal[i][s]
                ax.scatter([i + 0.37], [idl["thompson"]], marker="o", s=12, facecolors="white", edgecolors=IDEAL_COLOR,
                           linewidths=0.8, zorder=3)
                ax.scatter([i + 0.49], [idl["greedy"]], marker="s", s=10, facecolors="white", edgecolors=IDEAL_COLOR,
                           linewidths=0.8, zorder=3)
                tops.append(max(idl["thompson"], idl["greedy"])); bots.append(min(idl["thompson"], idl["greedy"]))
            grows.append({"state": s, "column": col["label"], "group": style[g]["label"], "n_animals": len(v),
                          "observed_mean_change": cmp_["real_group_mean"], "observed_sem": cmp_["real_group_sem"],
                          "frozen_strategy_mean_change": cmp_["null_group_mean"], "frozen_strategy_ci95_low": lo,
                          "frozen_strategy_ci95_high": hi, "p_two_sided_vs_frozen_strategy": cmp_["p_two_sided_group"],
                          "n_sims": cmp_["n_sims"],
                          "ideal_observer_belief_proportional_mean_change":
                              ideal[i][s]["thompson"] if ideal is not None and ideal[i] is not None else None,
                          "ideal_observer_greedy_mean_change":
                              ideal[i][s]["greedy"] if ideal is not None and ideal[i] is not None else None})
            for a, pa in cmp_["per_animal"].items():
                rows.append({"state": s, "column": col["label"], "group": style[g]["label"], "Animal_Name": a,
                             "observed_change": pa["real"], "frozen_strategy_mean_change": pa["null_mean"],
                             "frozen_strategy_ci95_low": pa["null_ci95"][0], "frozen_strategy_ci95_high": pa["null_ci95"][1],
                             "p_two_sided_vs_own_frozen_strategy": pa["p_two_sided"]})
        ytop, ybot = max(max(tops), 0.0), min(min(bots), 0.0)
        span = ytop - ybot
        for i, col in enumerate(columns):
            st = _stars(col["cmp"][s]["p_two_sided_group"])
            ax.text(i + 0.05, ytop + 0.05 * span, st, ha="center", va="bottom",
                    fontsize=TFS if st != "ns" else LEG)
        bt = between[s][between_key]
        yb = ytop + 0.24 * span
        _star_line(ax, between_cols[0] - 0.1, between_cols[1] - 0.1, yb, bt["p"], 0.05 * span)
        grows.append({"state": s, "column": "species difference (bracket)", "group": "marmoset vs mouse (Beron)",
                      "welch_t": bt["t"], "welch_df": bt["df"], "welch_p": bt["p"], "welch_test": between_key,
                      "real_change_welch_p": between[s]["real_change_welch_marmoset_vs_mouse"]["p"],
                      "change_beyond_own_strategy_welch_p":
                          between[s]["change_beyond_own_null_welch_marmoset_vs_mouse"]["p"]})
        ax.set_ylim(ybot - 0.05 * span, yb + 0.2 * span)
        ax.set_xticks(range(len(columns)))
        ax.set_xticklabels([col["step"] for col in columns], fontsize=TFS - 1)
        ax.set_xlim(-0.5, len(columns) - 0.5 + (0.12 if ideal is not None else 0.0))
        ax.yaxis.set_major_locator(plt.MaxNLocator(4))
        # group names under the step labels
        names = {}
        for i, col in enumerate(columns):
            names.setdefault(col["group"], []).append(i)
        for g, xs in names.items():
            extra.append(ax.annotate(_disp(g, config), xy=(np.mean(xs), 0), xycoords=("data", "axes fraction"),
                                     xytext=(0, -24), textcoords="offset points", ha="center", va="top",
                                     fontsize=TFS - 1, annotation_clip=False))
        if j == 0:
            ax.set_ylabel("Δ fraction of trials", fontsize=TFS, labelpad=2)
        _title(ax, s, state_colors, pad=2)
        _finish(ax, config)
        ax.tick_params(axis="x", labelsize=TFS - 1)
    W, H = fig.get_size_inches()
    hs = [Line2D([0], [0], color="black", lw=1.35, marker="o", ms=3, ls="-", label="observed, mean ± SEM"),
          _strategy_handle()]
    labs = ["observed change\n(mean ± SEM)", "frozen strategy\n(mean, 95% range)"]
    if ideal is not None:
        hs += [Line2D([0], [0], marker="o", ls="none", markerfacecolor="white", markeredgecolor=IDEAL_COLOR,
                      markeredgewidth=0.8, markersize=3.6),
               Line2D([0], [0], marker="s", ls="none", markerfacecolor="white", markeredgecolor=IDEAL_COLOR,
                      markeredgewidth=0.8, markersize=3.2)]
        labs += ["ideal observer,\nbelief-proportional", "ideal observer,\ngreedy"]
    from matplotlib.legend_handler import HandlerTuple
    leg = fig.legend(handles=hs, labels=labs,
                     loc="upper left", bbox_to_anchor=((lefts[-1] + w + 0.3) / W, (b + h) / H), frameon=False,
                     fontsize=LEG, labelspacing=0.8, borderaxespad=0, borderpad=0, handlelength=1.4,
                     handler_map={tuple: HandlerTuple(ndivide=1, pad=0)})
    record(out_path, pd.DataFrame(rows), suffix="animal_values",
           note="One row per (state, column, animal) (dots): observed change in occupancy (post-reversal window excluded; "
                "Bias = Left + Right) and the animal's own frozen strategy (choice-history agent fitted at its most "
                "predictable schedule) run on its own sessions of both schedules")
    record(out_path, pd.DataFrame(grows), suffix="group_summary",
           note="One row per (state, column): observed mean change +/- SEM, frozen strategy's across-animal mean change and "
                "95% range over simulations, two-sided empirical p vs the strategy (stars); last row per state: species "
                "difference of the shared step (bracket), Welch t (welch_test names the manifest key used; both "
                "Welch p values are given)")
    _save(fig, out_path, (leg, *extra))


# ----------------------------------------------------------------------- Fig 8c
def plot_practice_control_mock(practice, group, states, style, config, out_path, state_colors):
    """Beron practice control in the house style: x = the schedules in the order the mice ran
    them (repeated schedule's first and last runs at either end); thin lines = mice, thick line =
    mean +/- SEM; dashed bracket with legs to the first and last runs = last minus first run, labelled
    explicitly, stars from the Holm-adjusted paired p.
    Same Source Data tables as plot_practice_control."""
    occ = practice["occupancy_by_phase"]
    tests = practice["late_minus_early"]
    early = [ph for ph in occ if ph.endswith(" early")][0]
    late = [ph for ph in occ if ph.endswith(" late")][0]
    rep = early[: -len(" early")]
    seq = practice["schedule_sequence_by_animal"]
    first_seen = {}
    for runs in seq.values():
        seen = set()
        for r in runs:
            if r["schedule"] != rep and r["schedule"] not in seen:
                seen.add(r["schedule"]); first_seen.setdefault(r["schedule"], []).append(r["first_session"])
    middle = sorted(first_seen, key=lambda c: np.median(first_seen[c]))
    order = [early] + middle + [late]
    labels = [f"{rep.replace('-', '/')}\nfirst run"] + [c.replace("-", "/") for c in middle] + \
             [f"{rep.replace('-', '/')}\nlast run"]
    st = style[group]
    animals = sorted(occ[early][states[0]])
    fig = _mk(config, "fig8_c")
    b, h, w = 0.55, 1.5, 1.58
    lefts = [0.42 + i * 1.98 for i in range(len(states))]
    rows, grows = [], []
    for j, (l, s) in enumerate(zip(lefts, states)):
        ax = _ax(fig, l, b, w, h)
        vals = pd.DataFrame({ph: pd.Series(occ[ph][s]) for ph in order}).reindex(animals)
        for a, v in vals.iterrows():
            ax.plot(range(len(order)), v.to_numpy(), color=st["color"], lw=0.5, alpha=0.4, marker=st["marker"],
                    markersize=2.2, markeredgewidth=0, zorder=3)
            for ph, x in v.items():
                rows.append({"state": s, "Animal_Name": a, "phase": ph, "occupancy": x,
                             "n_sessions": practice["n_sessions_by_phase"][ph].get(a)})
        m, e = vals.mean(), vals.std(ddof=1) / np.sqrt(vals.notna().sum())
        ax.errorbar(range(len(order)), m.to_numpy(), yerr=e.to_numpy(), color=st["color"], lw=1.3, elinewidth=0.75,
                    capsize=3, capthick=0.75, ls=st["linestyle"], marker=st["marker"], markersize=3.5, zorder=6)
        for ph in order:
            grows.append({"state": s, "phase": ph, "mean": m[ph], "sem": e[ph], "n_animals": int(vals[ph].notna().sum())})
        t = tests[s]
        lo, hi = np.nanmin(vals.to_numpy()), np.nanmax(vals.to_numpy())
        span = hi - lo if hi > lo else 1
        # Bracket with legs down to the two runs it compares (first and last run of the repeated schedule), and an
        # explicit label, so it cannot be read as a test of the schedule changes in between (changed 2026-11-25).
        yb, dy = hi + 0.10 * span, 0.06 * span
        x_last = len(order) - 1
        ax.plot([0, 0, x_last, x_last], [vals[early].mean() + 0.04 * span, yb, yb, vals[late].mean() + 0.04 * span],
                color="black", lw=0.6, ls=(0, (2, 1.5)), solid_capstyle="butt", clip_on=False, zorder=7)
        st_ = _stars(t.get("p_holm"))
        ax.text(x_last / 2, yb + 0.3 * dy, f"{rep.replace('-', '/')} last vs first: {st_}", ha="center", va="bottom",
                fontsize=LEG, clip_on=False)
        ax.set_ylim(lo - 0.08 * span, hi + 0.32 * span)
        ax.yaxis.set_major_locator(plt.MaxNLocator(4))
        _title(ax, s, state_colors, pad=2)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(labels, fontsize=TFS - 1)
        ax.set_xlim(-0.4, len(order) - 0.6)
        if j == 0:
            ax.set_ylabel("fraction of trials", fontsize=TFS, labelpad=2)
        _finish(ax, config)
        ax.tick_params(axis="x", labelsize=TFS - 1)
    W, H = fig.get_size_inches()
    h_ = [Line2D([0], [0], color=st["color"], lw=0.5, alpha=0.5, marker=st["marker"], markersize=2.2,
                 markeredgewidth=0, label="individual mice"),
          Line2D([0], [0], color=st["color"], lw=1.3, ls=st["linestyle"], marker=st["marker"], markersize=3.5,
                 label=f"{_disp(group, config)},\nmean ± SEM (n = {len(animals)})")]
    leg = fig.legend(handles=h_, loc="upper left", bbox_to_anchor=((lefts[-1] + w + 0.3) / W, (b + h) / H),
                     frameon=False, fontsize=LEG, labelspacing=0.8, borderaxespad=0, borderpad=0, handlelength=2.0)
    record(out_path, pd.DataFrame(rows), suffix="animal_values",
           note=f"One row per (state, mouse, phase): occupancy (first 5 post-reversal trials excluded; Bias = Left + Right "
                f"Bias), {st['label']}; phases in session order, '{rep} early/late' = the first and last runs of "
                f"{rep} sessions (thin lines). {practice['assumption']}")
    record(out_path, pd.DataFrame(grows), suffix="group_means",
           note="One row per (state, phase): mean and SEM across mice (thick line)")
    record(out_path, pd.DataFrame([{"state": s, **{k: v for k, v in tests[s].items()}} for s in states]),
           suffix="last_minus_first",
           note=f"One row per state: paired t-test, last minus first run of {rep} (bracket; stars from p_holm, Holm across "
                f"the plotted states)")
    _save(fig, out_path, (leg,))
