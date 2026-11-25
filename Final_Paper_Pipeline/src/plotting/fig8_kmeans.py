"""Plotting for Figure 8 (80-20 / 90-10 / 100-0) with the K-means states
(src/behavior_metrics/fig8_kmeans.py). Every point plot shows one dot per animal in
that animal's own colour (config plotting.animal_colors), jittered, with the mean
across animals +/- SEM (style.mean_with_error); every panel writes its Source Data
with `record`.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .style import clean_axes, mean_with_error, jitter, add_animal_legend, NULL_GREY
from .fig8_3cond import COND_STYLE
from ..io.source_data import record
from ..features.history_encoding import sort_animals

FS = 8
NULL_COLOR = NULL_GREY   # shared null / agent grey (style.NULL_GREY)
# Means are drawn in black / grey so they never share a colour with an animal's dots
# (several state and schedule colours coincide with animal colours).
COND_GREYS = ["#A0A0A0", "#606060", "#000000"]


def _p_text(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "n.d."
    return f"p = {p:.2g}" if p >= 0.001 else "p < 0.001"


def _stars(p):
    if p is None or np.isnan(p):
        return None
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else None


def _rm_title(st):
    if not st or not st.get("rm_anova"):
        return "n.d."
    a = st["rm_anova"]
    return f"F({a['df_num']},{a['df_den']}) = {a['F']:.1f}, {_p_text(a['p'])}"


def _legend_outside(ax, animals, animal_colors, y=1.0):
    add_animal_legend(ax, animals, animal_colors, fontsize=5.5, loc="upper left")
    leg = ax.get_legend()
    leg.set_bbox_to_anchor((1.02, y))
    return leg


def _brackets(ax, st, conditions, xpos, y0, step):
    """Holm-significant post-hoc pairs as brackets with stars."""
    if not st or not st.get("posthoc"):
        return
    y = y0
    for pr in st["posthoc"]:
        s = _stars(pr["p_holm"])
        if not s:
            continue
        b, a = pr["pair"].split(" vs ")
        x1, x2 = xpos[conditions.index(a)], xpos[conditions.index(b)]
        ax.plot([x1, x1, x2, x2], [y, y + step * 0.3, y + step * 0.3, y], color="black", lw=0.6)
        ax.text((x1 + x2) / 2, y + step * 0.3, s, ha="center", va="bottom", fontsize=FS - 1)
        y += step


def _points(ax, wide, conditions, xpos, animal_colors, rng, mean_color="black", s=12, width=0.45):
    """Per-animal jittered dots + mean +/- SEM at each x."""
    animals = list(wide.index)
    for c, x in zip(conditions, xpos):
        v = wide[c].astype(float)
        ok = v.notna()
        xs = x + jitter(rng, ok.sum(), 0.1)
        ax.scatter(xs, v[ok], s=s, c=[animal_colors.get(a, "#888888") for a in v.index[ok]],
                   edgecolors="none", alpha=0.9, zorder=5)
        vv = v[ok].to_numpy()
        if len(vv):
            sem = vv.std(ddof=1) / np.sqrt(len(vv)) if len(vv) > 1 else 0.0
            mean_with_error(ax, [x], [vv.mean()], [sem], colors=mean_color, width=width, capsize=2, zorder=10)
    return animals


def _wide_rows(wide, conditions, value_name, **extra):
    return [{**extra, "Animal_Name": a, **{f"{value_name}_{c}": wide.loc[a, c] for c in conditions}}
            for a in wide.index]


def _group_rows(wide, conditions, st, **extra):
    rows = []
    for c in conditions:
        v = wide[c].dropna()
        rows.append({**extra, "condition": c, "mean": v.mean(),
                     "sem": v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan, "n_animals": len(v),
                     "rm_anova_F": st["rm_anova"]["F"] if st and st.get("rm_anova") else np.nan,
                     "rm_anova_p": st["rm_anova"]["p"] if st and st.get("rm_anova") else np.nan,
                     "friedman_p": st["friedman"]["p"] if st and st.get("friedman") else np.nan})
    return rows


# ----------------------------------------------------------------------- a, b
def plot_panel_a(pos_summaries, acc_wide, acc_stats, conditions, config, out_path):
    """Left: P(high-probability choice) aligned to reversals (mean +/- SEM across
    animals, one line per schedule). Right: per-animal P(high-probability choice)
    per schedule."""
    ac = config["plotting"]["animal_colors"]
    rng = np.random.default_rng(config["random_seed"])
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(5.6, 2.3), width_ratios=[1.6, 1])
    for c in conditions:
        s = pos_summaries[c]
        st = COND_STYLE[c]
        ax_l.plot(s["position"], s["mean"], st["linestyle"], color=st["color"], label=c, lw=1.2)
        ax_l.fill_between(s["position"], s["mean"] - s["sem"], s["mean"] + s["sem"], color=st["color"], alpha=0.2, lw=0)
    ax_l.axvline(-0.5, color="black", lw=0.6, ls=":", alpha=0.6)
    ax_l.set_xlabel("trial relative to reversal", fontsize=FS)
    ax_l.set_ylabel("P(high-probability choice)", fontsize=FS)
    ax_l.set_ylim(0, 1)
    ax_l.legend(fontsize=FS - 1, frameon=False, loc="lower right")
    clean_axes(ax_l)

    x = np.arange(len(conditions))
    wide = acc_wide.loc[sort_animals(list(acc_wide.index), config["plotting"]["animal_order"])]
    _points(ax_r, wide, conditions, x, ac, rng)
    top = np.nanmax(wide.to_numpy())
    _brackets(ax_r, acc_stats, conditions, list(x), top + 0.02, 0.05)
    ax_r.set_xticks(x)
    ax_r.set_xticklabels(conditions, fontsize=FS - 1)
    ax_r.set_xlim(-0.5, len(conditions) - 0.5)
    ax_r.set_ylabel("P(high-probability choice)", fontsize=FS)
    ax_r.set_title(_rm_title(acc_stats), fontsize=FS - 1.5)
    clean_axes(ax_r)
    leg = _legend_outside(ax_r, list(wide.index), ac)

    long = pd.concat([pos_summaries[c][["position", "mean", "sem", "n"]].assign(condition=c) for c in conditions])
    record(out_path, long[["condition", "position", "mean", "sem", "n"]], suffix="reversal_aligned",
           note="Left: one row per (schedule, trial position relative to reversal; 0 = first trial of the new block): "
                "mean across animals of each animal's P(high-probability choice), SEM, n animals")
    record(out_path, pd.DataFrame(_wide_rows(wide, conditions, "p_high")), suffix="animal_values",
           note="Right: one row per animal (dots): P(high-probability choice) over all trials, per schedule")
    record(out_path, pd.DataFrame(_group_rows(wide, conditions, acc_stats)), suffix="group_means",
           note="Right: mean and SEM across animals (black line and bar); one-way RM ANOVA and Friedman p")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300, bbox_extra_artists=(leg,))
    plt.close(fig)


def plot_panel_b(pos_summaries, conditions, out_path):
    fig, ax = plt.subplots(figsize=(3.0, 2.3))
    for c in conditions:
        s = pos_summaries[c]
        st = COND_STYLE[c]
        ax.plot(s["position"], s["mean"], st["linestyle"], color=st["color"], label=c, lw=1.2)
        ax.fill_between(s["position"], s["mean"] - s["sem"], s["mean"] + s["sem"], color=st["color"], alpha=0.2, lw=0)
    ax.axvline(-0.5, color="black", lw=0.6, ls=":", alpha=0.6)
    ax.set_xlabel("trial relative to reversal", fontsize=FS)
    ax.set_ylabel("P(switch)", fontsize=FS)
    ax.legend(fontsize=FS - 1, frameon=False)
    clean_axes(ax)
    long = pd.concat([pos_summaries[c][["position", "mean", "sem", "n"]].assign(condition=c) for c in conditions])
    record(out_path, long[["condition", "position", "mean", "sem", "n"]],
           note="One row per (schedule, trial position relative to reversal): mean across animals of each animal's "
                "P(switch), SEM, n animals")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


# ----------------------------------------------------------------------- c
def plot_panel_c(occ_wide_by_state, stats_by_state, states, conditions, config, out_path, note_extra=""):
    ac = config["plotting"]["animal_colors"]
    sc = config["plotting"]["state_colors_kmeans"]
    rng = np.random.default_rng(config["random_seed"])
    fig, axes = plt.subplots(1, len(states), figsize=(1.75 * len(states) + 0.6, 2.3))
    x = np.arange(len(conditions))
    rows, grows = [], []
    for ax, s in zip(axes, states):
        wide = occ_wide_by_state[s]
        wide = wide.loc[sort_animals(list(wide.index), config["plotting"]["animal_order"])]
        _points(ax, wide, conditions, x, ac, rng)
        top = np.nanmax(wide.to_numpy())
        _brackets(ax, stats_by_state[s], conditions, list(x), top + 0.02, 0.06)
        ax.set_xticks(x)
        ax.set_xticklabels(conditions, fontsize=FS - 1.5, rotation=30, ha="right")
        ax.set_xlim(-0.5, len(conditions) - 0.5)
        ax.set_ylim(0, None)
        ax.set_title(f"{s}\n{_rm_title(stats_by_state[s])}", fontsize=FS - 1.5, color=sc.get(s, "black"))
        clean_axes(ax)
        rows += _wide_rows(wide, conditions, "occupancy", state=s)
        grows += _group_rows(wide, conditions, stats_by_state[s], state=s)
    axes[0].set_ylabel("fraction of trials", fontsize=FS)
    leg = _legend_outside(axes[-1], sort_animals(list(occ_wide_by_state[states[0]].index),
                                                 config["plotting"]["animal_order"]), ac)
    record(out_path, pd.DataFrame(rows), suffix="animal_values",
           note="One row per (state, animal) (dots): fraction of the animal's labelled trials in the state, per "
                "schedule, post-reversal window excluded" + note_extra)
    record(out_path, pd.DataFrame(grows), suffix="group_means",
           note="One row per (state, schedule): mean and SEM across animals (line and bar), one-way RM ANOVA and "
                "Friedman p per state")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300, bbox_extra_artists=(leg,))
    plt.close(fig)


# ----------------------------------------------------------------------- d
def plot_panel_d(wide_by, stats_by, states, conditions, config, out_path):
    """Rows: win-stay, lose-switch; columns: states. `wide_by[(metric, state)]`."""
    ac = config["plotting"]["animal_colors"]
    sc = config["plotting"]["state_colors_kmeans"]
    rng = np.random.default_rng(config["random_seed"])
    metrics = [("win_stay", "win-stay"), ("lose_switch", "lose-switch")]
    fig, axes = plt.subplots(2, len(states), figsize=(1.9 * len(states) + 0.6, 4.2), sharey="row")
    x = np.arange(len(conditions))
    rows, grows = [], []
    for i, (m, mlab) in enumerate(metrics):
        for j, s in enumerate(states):
            ax = axes[i, j]
            wide = wide_by[(m, s)]
            wide = wide.loc[sort_animals(list(wide.index), config["plotting"]["animal_order"])]
            _points(ax, wide, conditions, x, ac, rng)
            top = np.nanmax(wide.to_numpy())
            _brackets(ax, stats_by[(m, s)], conditions, list(x), min(top + 0.03, 1.0), 0.07)
            ax.set_xticks(x)
            ax.set_xticklabels(conditions, fontsize=FS - 1.5, rotation=30, ha="right")
            ax.set_xlim(-0.5, len(conditions) - 0.5)
            ax.set_ylim(0, 1.15)
            ax.set_title(f"{s}: {mlab}\n{_rm_title(stats_by[(m, s)])}", fontsize=FS - 1.5)
            clean_axes(ax)
            rows += _wide_rows(wide, conditions, "value", metric=m, state=s)
            grows += _group_rows(wide, conditions, stats_by[(m, s)], metric=m, state=s)
        axes[i, 0].set_ylabel(mlab, fontsize=FS)
    leg = _legend_outside(axes[0, -1], sort_animals(list(wide_by[(metrics[0][0], states[0])].index),
                                                    config["plotting"]["animal_order"]), ac)
    record(out_path, pd.DataFrame(rows), suffix="animal_values",
           note="One row per (metric, state, animal) (dots): win-stay = P(stay | previous trial rewarded and labelled "
                "the state); lose-switch = P(switch | previous trial unrewarded and labelled the state); per schedule")
    record(out_path, pd.DataFrame(grows), suffix="group_means",
           note="One row per (metric, state, schedule): mean and SEM across animals, one-way RM ANOVA and Friedman p")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300, bbox_extra_artists=(leg,))
    plt.close(fig)


# ----------------------------------------------------------------------- e
def plot_panel_e(wide_by_k, stats_by_k, k_labels, conditions, config, out_path):
    """x: number of consecutive losses (begun in Exploitation); one offset per
    schedule; per-animal dots in animal colours, schedule mean +/- SEM in grey
    (80-20 light, 90-10 mid, 100-0 black), schedule means joined across k."""
    ac = config["plotting"]["animal_colors"]
    rng = np.random.default_rng(config["random_seed"])
    fig, ax = plt.subplots(figsize=(3.6, 2.5))
    offs = (np.arange(len(conditions)) - (len(conditions) - 1) / 2) * 0.24
    rows, grows = [], []
    animals_all = set()
    for ci, c in enumerate(conditions):
        means = []
        for ki, kl in enumerate(k_labels):
            wide = wide_by_k[kl]
            v = wide[c].astype(float)
            ok = v.notna()
            animals_all |= set(v.index[ok])
            ax.scatter(ki + offs[ci] + jitter(rng, ok.sum(), 0.05), v[ok], s=7,
                       c=[ac.get(a, "#888888") for a in v.index[ok]], edgecolors="none", alpha=0.85, zorder=5)
            vv = v[ok].to_numpy()
            m = vv.mean() if len(vv) else np.nan
            sem = vv.std(ddof=1) / np.sqrt(len(vv)) if len(vv) > 1 else 0.0
            means.append(m)
            mean_with_error(ax, [ki + offs[ci]], [m], [sem], colors=COND_GREYS[ci], width=0.18, capsize=1.5,
                            zorder=10)
        ax.plot(np.arange(len(k_labels)) + offs[ci], means, color=COND_GREYS[ci], lw=0.9,
                ls=COND_STYLE[c]["linestyle"], zorder=8, label=c)
    for ki, kl in enumerate(k_labels):
        st = stats_by_k[kl]
        if st and st.get("rm_anova"):
            s = _stars(st["rm_anova"]["p"])
            ax.text(ki, 1.0, s or "ns", ha="center", va="bottom", fontsize=FS - 1.5)
        wide = wide_by_k[kl]
        rows += _wide_rows(wide, conditions, "p_switch", k=kl)
        grows += _group_rows(wide, conditions, st, k=kl)
    ax.set_xticks(range(len(k_labels)))
    ax.set_xticklabels(k_labels, fontsize=FS - 1)
    ax.set_xlabel("consecutive losses (run begun in Exploitation)", fontsize=FS - 0.5)
    ax.set_ylabel("P(switch)", fontsize=FS)
    ax.set_ylim(0, 1.08)
    clean_axes(ax)
    leg1 = ax.legend(fontsize=FS - 2, frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0),
                     title="schedule", title_fontsize=FS - 2)
    ax.add_artist(leg1)
    from matplotlib.lines import Line2D
    animals = sort_animals(list(animals_all), config["plotting"]["animal_order"])
    handles = [Line2D([0], [0], color=ac.get(a, "#888888"), lw=1.6, label=a) for a in animals]
    leg2 = ax.legend(handles=handles, fontsize=5.5, frameon=False, loc="upper left", bbox_to_anchor=(1.02, 0.55),
                     handlelength=1.2, labelspacing=0.3)
    record(out_path, pd.DataFrame(rows), suffix="animal_values",
           note="One row per (k, animal) (dots): P(switch) after k consecutive unrewarded trials on the same option "
                "(last bin k >= 4), the run having begun from a trial labelled Exploitation; per schedule")
    record(out_path, pd.DataFrame(grows), suffix="group_means",
           note="One row per (k, schedule): mean and SEM across animals; one-way RM ANOVA across schedules at each k")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300, bbox_extra_artists=(leg1, leg2))
    plt.close(fig)


# ----------------------------------------------------------------------- f
def plot_panel_f(wide_by_param, stats_by_param, conditions, config, out_path, bounds=None):
    """Per-animal sticky Q-learning parameters per schedule. With `bounds`, a dotted
    line marks a parameter's optimiser bound when any fit sits on it."""
    ac = config["plotting"]["animal_colors"]
    rng = np.random.default_rng(config["random_seed"])
    params = [("alpha", "learning rate (α)"), ("beta", "inverse temperature (β)"),
              ("kappa", "choice kernel (κ)")]
    fig, axes = plt.subplots(1, 3, figsize=(6.4, 2.3))
    x = np.arange(len(conditions))
    rows, grows = [], []
    for ax, (p, lab) in zip(axes, params):
        wide = wide_by_param[p]
        wide = wide.loc[sort_animals(list(wide.index), config["plotting"]["animal_order"])]
        _points(ax, wide, conditions, x, ac, rng)
        top = np.nanmax(wide.to_numpy())
        rngy = np.nanmax(wide.to_numpy()) - np.nanmin(wide.to_numpy())
        _brackets(ax, stats_by_param[p], conditions, list(x), top + 0.05 * rngy, 0.12 * rngy)
        ax.set_xticks(x)
        ax.set_xticklabels(conditions, fontsize=FS - 1)
        ax.set_xlim(-0.5, len(conditions) - 0.5)
        if bounds is not None:
            for bnd in bounds[p]:
                if np.any(np.abs(wide.to_numpy(float) - bnd) < 1e-3):
                    ax.axhline(bnd, color="#777777", lw=0.5, ls=":", zorder=1)
                    ax.annotate("bound", (len(conditions) - 0.5, bnd), ha="right", va="bottom", fontsize=FS - 2.5,
                                color="#777777")
        ax.set_ylabel(lab, fontsize=FS)
        ax.set_title(_rm_title(stats_by_param[p]), fontsize=FS - 1.5, pad=8)
        clean_axes(ax)
        rows += _wide_rows(wide, conditions, "value", parameter=p)
        grows += _group_rows(wide, conditions, stats_by_param[p], parameter=p)
    leg = _legend_outside(axes[-1], sort_animals(list(wide_by_param["alpha"].index),
                                                 config["plotting"]["animal_order"]), ac)
    record(out_path, pd.DataFrame(rows), suffix="animal_fits",
           note="One row per (parameter, animal) (dots): sticky Q-learning parameter fitted separately to the "
                "animal's trials of each schedule (50 starts, values reset each session)")
    record(out_path, pd.DataFrame(grows), suffix="group_means",
           note="One row per (parameter, schedule): mean and SEM across animals, one-way RM ANOVA and Friedman p")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300, bbox_extra_artists=(leg,))
    plt.close(fig)


# ----------------------------------------------------------------------- g, h (null)
def _violin(ax, x, dist, width=0.5):
    dist = np.asarray(dist, float)
    dist = dist[~np.isnan(dist)]
    if len(dist) < 2:
        return
    vp = ax.violinplot([dist], positions=[x], widths=width, showextrema=False)
    for b in vp["bodies"]:
        b.set_facecolor(NULL_COLOR)
        b.set_edgecolor("none")
        b.set_alpha(1.0)   # opaque, so the null grey renders as in Fig 7 (was alpha 0.55)
    lo, hi = np.percentile(dist, [2.5, 97.5])
    ax.plot([x, x], [lo, hi], color="#777777", lw=0.8, zorder=3)
    ax.scatter([x], [dist.mean()], marker="D", s=10, color="#777777", zorder=4)


def plot_panel_g(real_change_by_state, null_cmp_by_state, states, targets, base, config, out_path,
                 null_desc="each animal's fixed 80-20 sticky Q-learning policy"):
    """Per state: real change in occupancy from `base` (per-animal dots, mean +/- SEM)
    next to the distribution, over simulations, of the across-animal mean change
    produced by each animal's fixed 80-20 policy (grey violin, 95% range, mean)."""
    ac = config["plotting"]["animal_colors"]
    sc = config["plotting"]["state_colors_kmeans"]
    rng = np.random.default_rng(config["random_seed"])
    fig, axes = plt.subplots(1, len(states), figsize=(1.8 * len(states) + 0.6, 2.5), sharey=True)
    rows, grows, nrows = [], [], []
    for ax, s in zip(axes, states):
        wide = real_change_by_state[s]
        wide = wide.loc[sort_animals(list(wide.index), config["plotting"]["animal_order"])]
        for i, t in enumerate(targets):
            key = f"{t} minus {base}"
            cmp_ = null_cmp_by_state[s][key]
            _violin(ax, i + 0.22, cmp_["_null_group_distribution"], width=0.35)
            v = wide[t].dropna()
            ax.scatter(i - 0.12 + jitter(rng, len(v), 0.07), v, s=10, c=[ac.get(a, "#888") for a in v.index],
                       edgecolors="none", zorder=5)
            mean_with_error(ax, [i - 0.12], [v.mean()], [v.std(ddof=1) / np.sqrt(len(v))],
                            colors="black", width=0.3, capsize=2)
            star = _stars(cmp_["p_two_sided_group"])
            ax.annotate(star or "ns", (i + 0.05, 1.0), xycoords=("data", "axes fraction"), ha="center", va="bottom",
                        fontsize=FS - 1.5, annotation_clip=False)
            grows.append({"state": s, "change": key, "real_mean": cmp_["real_group_mean"],
                          "real_sem": cmp_["real_group_sem"], "null_mean": cmp_["null_group_mean"],
                          "null_ci95_low": cmp_["null_group_ci95"][0], "null_ci95_high": cmp_["null_group_ci95"][1],
                          "p_two_sided_vs_null": cmp_["p_two_sided_group"], "n_animals": cmp_["n_animals"],
                          "n_sims": cmp_["n_sims"]})
            for a, pa in cmp_["per_animal"].items():
                rows.append({"state": s, "change": key, "Animal_Name": a, "real_change": pa["real"],
                             "null_mean_change": pa["null_mean"], "null_ci95_low": pa["null_ci95"][0],
                             "null_ci95_high": pa["null_ci95"][1], "p_two_sided_vs_own_null": pa["p_two_sided"]})
            for sim, val in enumerate(cmp_["_null_group_distribution"]):
                nrows.append({"state": s, "change": key, "sim": sim, "null_mean_change_across_animals": val})
        ax.axhline(0, color="black", lw=0.5, ls=":")
        ax.set_xticks(range(len(targets)))
        ax.set_xticklabels([f"{t}\n− {base}" for t in targets], fontsize=FS - 2)
        ax.set_xlim(-0.5, len(targets) - 0.5)
        ax.set_title(s, fontsize=FS - 1, color=sc.get(s, "black"), pad=12)
        clean_axes(ax)
    axes[0].set_ylabel("Δ occupancy (fraction of trials)", fontsize=FS)
    leg = _legend_outside(axes[-1], sort_animals(list(real_change_by_state[states[0]].index),
                                                 config["plotting"]["animal_order"]), ac)
    record(out_path, pd.DataFrame(rows), suffix="animal_values",
           note="One row per (state, change, animal) (dots): real change in occupancy (post-reversal window excluded) "
                "from 80-20, with the animal's own fixed-policy null mean and 95% range and empirical p")
    record(out_path, pd.DataFrame(grows), suffix="group_summary",
           note="One row per (state, change): real mean +/- SEM across animals and the fixed-policy null (mean and "
                "95% range over simulations of the across-animal mean change), empirical two-sided p")
    record(out_path, pd.DataFrame(nrows), suffix="null_distribution",
           note="One row per (state, change, simulation) (grey violins): across-animal mean change in occupancy "
                f"produced by {null_desc} on the real schedules")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300, bbox_extra_artists=(leg,))
    plt.close(fig)


def plot_panel_h(real_wide, null_cmp, conditions, config, out_path, ylabel, null_desc="the fixed-policy agents"):
    """Per schedule: real per-animal P(switch) after a single loss begun in
    Exploitation (dots, mean +/- SEM) beside the fixed-policy null (grey violin of the
    across-animal mean over simulations)."""
    ac = config["plotting"]["animal_colors"]
    rng = np.random.default_rng(config["random_seed"])
    fig, ax = plt.subplots(figsize=(2.6, 2.4))
    wide = real_wide.loc[sort_animals(list(real_wide.index), config["plotting"]["animal_order"])]
    rows, grows, nrows = [], [], []
    for i, c in enumerate(conditions):
        cmp_ = null_cmp[c]
        _violin(ax, i + 0.22, cmp_["_null_group_distribution"], width=0.35)
        v = wide[c].dropna()
        ax.scatter(i - 0.12 + jitter(rng, len(v), 0.07), v, s=10, c=[ac.get(a, "#888") for a in v.index],
                   edgecolors="none", zorder=5)
        mean_with_error(ax, [i - 0.12], [v.mean()], [v.std(ddof=1) / np.sqrt(len(v))],
                        colors="black", width=0.3, capsize=2)
        star = _stars(cmp_["p_two_sided_group"])
        ax.annotate(star or "ns", (i + 0.05, 1.0), xycoords=("data", "axes fraction"), ha="center", va="bottom",
                    fontsize=FS - 1.5, annotation_clip=False)
        grows.append({"condition": c, "real_mean": cmp_["real_group_mean"], "real_sem": cmp_["real_group_sem"],
                      "null_mean": cmp_["null_group_mean"], "null_ci95_low": cmp_["null_group_ci95"][0],
                      "null_ci95_high": cmp_["null_group_ci95"][1], "p_two_sided_vs_null": cmp_["p_two_sided_group"],
                      "n_animals": cmp_["n_animals"], "n_sims": cmp_["n_sims"]})
        for a, pa in cmp_["per_animal"].items():
            rows.append({"condition": c, "Animal_Name": a, "real": pa["real"], "null_mean": pa["null_mean"],
                         "null_ci95_low": pa["null_ci95"][0], "null_ci95_high": pa["null_ci95"][1],
                         "p_two_sided_vs_own_null": pa["p_two_sided"]})
        for sim, val in enumerate(cmp_["_null_group_distribution"]):
            nrows.append({"condition": c, "sim": sim, "null_mean_across_animals": val})
    ax.set_xticks(range(len(conditions)))
    ax.set_xticklabels(conditions, fontsize=FS - 1)
    ax.set_xlim(-0.5, len(conditions) - 0.5)
    ax.set_ylim(0, None)
    ax.set_ylabel(ylabel, fontsize=FS)
    clean_axes(ax)
    leg = _legend_outside(ax, list(wide.index), ac)
    record(out_path, pd.DataFrame(rows), suffix="animal_values",
           note="One row per (schedule, animal) (dots): P(switch) after exactly one unrewarded trial that followed a "
                "trial labelled Exploitation, with the animal's own fixed-policy null mean, 95% range and empirical p")
    record(out_path, pd.DataFrame(grows), suffix="group_summary",
           note="One row per schedule: real mean +/- SEM across animals and fixed-policy null (mean, 95% range over "
                "simulations of the across-animal mean), empirical two-sided p")
    record(out_path, pd.DataFrame(nrows), suffix="null_distribution",
           note=f"One row per (schedule, simulation) (grey violins): across-animal mean of {null_desc}")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300, bbox_extra_artists=(leg,))
    plt.close(fig)
