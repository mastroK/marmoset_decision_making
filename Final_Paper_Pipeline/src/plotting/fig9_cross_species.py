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

from .style import clean_axes, mean_with_error, jitter
from ..io.source_data import record
from ..features.history_encoding import sort_animals

FS = 8
NULL_COLOR = "#B0B0B0"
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


def group_legend(ax, groups, style, animals, animal_colors, loc="upper left", anchor=(1.02, 1.0)):
    """Marmoset animal colours (circles) followed by one entry per mouse group."""
    h = [Line2D([0], [0], marker="o", ls="none", color=animal_colors.get(a, "#888888"), markersize=4,
                label=f"{a} (marmoset)") for a in animals]
    h += [Line2D([0], [0], marker=style[g]["marker"], ls="none", color=style[g]["color"], markersize=4,
                 label=style[g]["label"]) for g in groups if g != MARMOSET]
    leg = ax.legend(handles=h, fontsize=FS - 2.5, frameon=False, loc=loc, bbox_to_anchor=anchor,
                    handletextpad=0.3, labelspacing=0.3)
    return leg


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
    fig, axes = plt.subplots(1, 4, figsize=(8.6, 2.3), width_ratios=[1.5, 1.5, 1, 1])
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
    leg = group_legend(axes[-1], groups, style, sort_animals(list(perf_values[MARMOSET].index),
                                                              config["plotting"]["animal_order"]), ac)
    record(out_path, pd.DataFrame(rows), suffix="reversal_aligned",
           note="Left: one row per (measure, group, trial position from reversal; 0 = first trial of the new block): "
                "mean across animals of each animal's mean, SEM, n animals. Pre-reversal positions come only from the "
                "block before, post-reversal positions only from the new block")
    record(out_path, pd.DataFrame(prow), suffix="animal_values",
           note="Right: one row per (measure, animal) (dots): late-block accuracy and overall switch rate at 80-20")
    record(out_path, pd.DataFrame(grow), suffix="group_means",
           note="Right: mean and SEM across animals per group; Welch t-test vs marmosets (t, Welch df, p)")
    plt.tight_layout()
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
        y += 0.16 * span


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
        b.set_facecolor(NULL_COLOR); b.set_edgecolor("none"); b.set_alpha(0.55)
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
    fig, axes = plt.subplots(1, len(states), figsize=(2.3 * len(states) + 1.4, 2.6), sharey=True)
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
    leg = group_legend(axes[-1], list(dict.fromkeys(e["group"] for e in entries)), style, animals, ac)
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
    plt.savefig(out_path, bbox_inches="tight", dpi=300, bbox_extra_artists=(leg,))
    plt.close(fig)


def plot_occupancy_by_predictability(wide, rm, order, states, groups, style, config, out_path, state_colors, cond_to_p):
    """One axis per state; common x axis of schedules from most to least predictable
    (high reward probability 1.0 -> 0.7). Per species: animal dots (marmosets in their
    own colours), mean +/- SEM joined across schedules; one-way RM ANOVA per species
    in the panel. wide: {group: {state: DataFrame animals x schedules}}; rm:
    {group: {state: fig8_kmeans.rm_stats}}."""
    ac = config["plotting"]["animal_colors"]
    rng = np.random.default_rng(config["random_seed"])
    allc = sorted({c for g in groups for c in order[g]}, key=lambda c: -cond_to_p[c])
    xpos = {c: i for i, c in enumerate(allc)}
    off = {g: (i - (len(groups) - 1) / 2) * 0.2 for i, g in enumerate(groups)}
    fig, axes = plt.subplots(1, len(states), figsize=(2.15 * len(states) + 1.5, 2.6))
    rows, grows = [], []
    for ax, s in zip(axes, states):
        for g in groups:
            w = wide[g][s]
            st = rm[g][s]
            mx, mm, ms = [], [], []
            for c in order[g]:
                v = w[c].dropna()
                x = xpos[c] + off[g]
                ax.scatter(x + jitter(rng, len(v), 0.05), v, s=9, c=_dot_colors(v, g, style, ac), marker=style[g]["marker"],
                           edgecolors="none", alpha=0.85, zorder=5)
                mx.append(x); mm.append(v.mean()); ms.append(v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0)
                for a, val in v.items():
                    rows.append({"state": s, "group": style[g]["label"], "schedule": c, "p_high": cond_to_p[c],
                                 "Animal_Name": a, "occupancy": val})
                grows.append({"state": s, "group": style[g]["label"], "schedule": c, "p_high": cond_to_p[c],
                              "mean": mm[-1], "sem": ms[-1], "n_animals": len(v),
                              "rm_anova_F": st["rm_anova"]["F"], "rm_anova_df_num": st["rm_anova"]["df_num"],
                              "rm_anova_df_den": st["rm_anova"]["df_den"], "rm_anova_p": st["rm_anova"]["p"],
                              "rm_anova_p_gg": st["rm_anova"]["p_gg"]})
            ax.errorbar(mx, mm, yerr=ms, color=style[g]["color"], ls=style[g]["linestyle"], lw=1.0, capsize=2, zorder=8,
                        marker=None)
        txt = "\n".join(f"{style[g]['label']}: F({rm[g][s]['rm_anova']['df_num']},{rm[g][s]['rm_anova']['df_den']}) = "
                        f"{rm[g][s]['rm_anova']['F']:.1f}, {_p_text(rm[g][s]['rm_anova']['p'])}" for g in groups)
        ax.set_title(f"{s}\n" + txt, fontsize=FS - 2.5, color=state_colors.get(s, "black"))
        ax.set_xticks(range(len(allc)))
        ax.set_xticklabels([c.replace("-", "/") for c in allc], fontsize=FS - 1.5)
        ax.set_xlim(-0.5, len(allc) - 0.5)
        ax.set_xlabel("less predictable  →", fontsize=FS - 1)
        clean_axes(ax)
    axes[0].set_ylabel("fraction of trials", fontsize=FS)
    marm = [g for g in groups if g == MARMOSET]
    animals = sort_animals(list(wide[MARMOSET][states[0]].index), config["plotting"]["animal_order"]) if marm else []
    leg = group_legend(axes[-1], groups, style, animals, ac)
    record(out_path, pd.DataFrame(rows), suffix="animal_values",
           note="One row per (state, species, schedule, animal) (dots): occupancy (first 5 post-reversal trials excluded); "
                "Bias = Left + Right Bias")
    record(out_path, pd.DataFrame(grows), suffix="group_means",
           note="One row per (state, species, schedule): mean and SEM across animals (lines), one-way RM ANOVA per species "
                "and state (F, df, p, Greenhouse-Geisser p)")
    plt.tight_layout()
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
    fig, axes = plt.subplots(len(states), len(schemes), figsize=(2.3 * len(schemes) + 1.6, 2.15 * len(states)),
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
    leg = group_legend(axes[0, -1], groups, style, animals, ac)
    record(out_path, pd.DataFrame(rows), suffix="animal_values",
           note="One row per (labelling scheme, state, species, schedule, animal) (dots): occupancy, first 5 "
                "post-reversal trials excluded; Bias = Left + Right Bias")
    record(out_path, pd.DataFrame(grows), suffix="group_means",
           note="One row per (scheme, state, species, schedule): mean and SEM across animals (lines) and the one-way "
                "RM ANOVA of that species and state under that scheme")
    plt.tight_layout()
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

