"""Panel rendering for Figure 7 (rebuilt 2026-11-04 on K-means states).

Every function draws one panel, writes its Source Data with
`source_data.record`, and saves an SVG. Point plots follow the pipeline
convention: per-animal dots in each animal's colour (plotting.animal_colors),
mean +/- SEM across animals (style.mean_with_error), style.add_animal_legend.
The mode-free agent is always drawn in grey.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

from .style import clean_axes, mean_with_error, jitter, add_animal_legend, abbrev, NULL_GREY
from .fig6_kmeans import (block_figure, save_block, strategy_band, strategy_handle, stars, LEGEND_FS,
                          SMALL_FS)
from ..io.source_data import record
from ..features.history_encoding import sort_animals

AGENT_COLOR = NULL_GREY   # shared null / agent grey (style.NULL_GREY); was #9a9a9a


def _p_text(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def _stat_text(s):
    return f"t({s['df']}) = {s['t']:.2f}, {_p_text(s['p'])}"


def _finish(fig, out_path):
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- a
def plot_panel_a(animal_pos, summary, frac_fast_cmp, config, out_path, adaptation_window, post_start, block=(3.4, 1.9)):
    """New Fig 6f (was Fig 7a), drawn to a fixed block in the submitted figures' style.
    Left: reversal-aligned P(high-probability choice), fast vs slow reversals: mean +/- SEM across animals
    (line and shading, adaptation colours) over each animal's trace (thin, animal colour; solid = fast,
    dashed = slow); grey = the 5-trial classification window, dotted line = start of the post-window.
    Right: fraction of reversals classified fast per animal (dot, animal colour) against the animal's own
    frozen strategy (grey 95% band, open diamond = mean over simulated data sets)."""
    p = config["plotting"]; fs = p["fontsize"]; lw = p["line_width"]
    ac = p["adaptation_colors"]; colors = p["animal_colors"]
    animals = sort_animals(list(animal_pos["Animal_Name"].unique()), p["animal_order"])
    fig, (ax, ax2) = block_figure(block, [(0.42, 0.34, 1.58, 1.46), (2.46, 0.34, 0.88, 1.46)])
    ax.axvspan(-0.5, adaptation_window - 0.5, color="#eeeeee", zorder=0, lw=0)
    ax.axvline(post_start - 0.5, color="black", ls=":", lw=lw)
    for speed in ["fast", "slow"]:
        for a in animals:
            g = animal_pos[(animal_pos["Animal_Name"] == a) & (animal_pos["speed"] == speed)]
            ax.plot(g["position"], g["accuracy"], color=colors[a], lw=0.35, alpha=0.5, zorder=2,
                    ls="-" if speed == "fast" else "--")
        s = summary[summary["speed"] == speed]
        ax.fill_between(s["position"], s["mean"] - s["sem"], s["mean"] + s["sem"], color=ac[speed], alpha=0.3, lw=0, zorder=3)
        ax.plot(s["position"], s["mean"], color=ac[speed], lw=1.3, zorder=4, label=speed)
    ax.axhline(0.5, color="gray", ls="--", lw=lw)
    ax.set_xlabel("trials from reversal", fontsize=fs, labelpad=1)
    ax.set_ylabel("P(high-prob. choice)", fontsize=fs, labelpad=2)
    ax.set_ylim(0, 1); ax.set_yticks([0, 0.5, 1.0]); ax.set_xticks([-10, 0, 10, 20]); ax.set_xlim(-10.5, 19.5)
    ax.legend(frameon=False, fontsize=LEGEND_FS, loc="lower right", handlelength=1.4, borderaxespad=0.1,
              labelspacing=0.3)
    clean_axes(ax); ax.tick_params(labelsize=fs)
    for i, a in enumerate(animals):
        r = frac_fast_cmp[frac_fast_cmp["Animal_Name"] == a].iloc[0]
        strategy_band(ax2, i, r["agent_lo95"], r["agent_hi95"], r["agent_mean"], width=0.55, ms=12)
        ax2.scatter([i], [r["real"]], color=colors[a], s=16, zorder=6, edgecolors="white", linewidths=0.4)
    ax2.set_xticks(range(len(animals))); ax2.set_xticklabels(abbrev(animals, config), fontsize=fs)
    ax2.set_xlim(-0.6, len(animals) - 0.4)
    ax2.set_ylabel("fraction fast reversals", fontsize=fs, labelpad=2)
    ax2.set_ylim(0.3, 0.7); ax2.set_yticks([0.3, 0.5, 0.7])
    hp, hd, lab = strategy_handle()
    ax2.legend(handles=[(hp, hd)], labels=[lab], frameon=False, fontsize=SMALL_FS, loc="upper left",
               bbox_to_anchor=(-0.05, 1.04), handletextpad=0.4, borderaxespad=0, handlelength=1.0)
    clean_axes(ax2); ax2.tick_params(labelsize=fs)
    record(out_path, animal_pos, suffix="animal_by_position",
           note="thin lines (animal colour; solid fast, dashed slow): one row per animal x speed x position; accuracy = P(high-probability choice) "
                "averaged over that animal's fast or slow reversals; n_blocks = reversals contributing")
    record(out_path, summary, suffix="mean_by_position",
           note="thick lines/shading: mean and SEM across animals (n = 5) per speed x position")
    record(out_path, frac_fast_cmp, suffix="fraction_fast",
           note="right: per animal fraction of reversals classified fast (real, dot) and the animal's frozen strategy "
                "(5-lag history model replayed on its own sessions): mean (open diamond) and 2.5-97.5 percentiles (grey band) "
                "over simulated data sets; p_empirical two-sided")
    save_block(fig, out_path)


# ---------------------------------------------------------------- b
def plot_panel_b(comp, stats_by_state, config, out_path, states):
    """Post-window state composition, fast vs slow, per animal (paired lines)."""
    p = config["plotting"]; fs = p["fontsize"]; colors = p["animal_colors"]
    sc = p["state_colors_kmeans"]; ac = p["adaptation_colors"]
    animals = sort_animals(list(comp["Animal_Name"].unique()), p["animal_order"])
    fig, ax = plt.subplots(figsize=(4.2, 2.5))
    rng = np.random.default_rng(config["random_seed"])
    rows = []
    for i, s in enumerate(states):
        xs = {"fast": 3 * i, "slow": 3 * i + 1}
        w = comp.pivot(index="Animal_Name", columns="Adaptation_Speed", values=s).reindex(animals)
        j = jitter(rng, len(animals), 0.08)
        for k, a in enumerate(animals):
            ax.plot([xs["fast"] + j[k], xs["slow"] + j[k]], [w.loc[a, "fast"], w.loc[a, "slow"]], color=colors[a], lw=0.5, alpha=0.7, zorder=2)
            for sp in ["fast", "slow"]:
                ax.scatter([xs[sp] + j[k]], [w.loc[a, sp]], color=colors[a], s=10, zorder=3)
                rows.append({"state": s, "Adaptation_Speed": sp, "Animal_Name": a, "fraction": w.loc[a, sp]})
        for sp in ["fast", "slow"]:
            mean_with_error(ax, [xs[sp]], [w[sp].mean()], [w[sp].sem()], colors=ac[sp], width=0.6)
        if s in stats_by_state:
            st = stats_by_state[s]
            top = np.nanmax(w.values) + 0.04
            ax.plot([xs["fast"], xs["slow"]], [top, top], color="black", lw=0.5)
            ax.text(np.mean(list(xs.values())), top + 0.01, _p_text(st["p"]), ha="center", va="bottom", fontsize=fs - 2)
    ax.set_xticks([3 * i + 0.5 for i in range(len(states))])
    ax.set_xticklabels(states, fontsize=fs)
    for i in range(len(states)):
        ax.text(3 * i, -0.06, "F", ha="center", fontsize=fs - 2, transform=ax.get_xaxis_transform())
        ax.text(3 * i + 1, -0.06, "S", ha="center", fontsize=fs - 2, transform=ax.get_xaxis_transform())
    ax.tick_params(axis="x", pad=9)
    ax.set_ylabel("fraction of post-window trials", fontsize=fs); ax.set_ylim(0, 1)
    add_animal_legend(ax, animals, colors, fontsize=fs - 2.5, loc="upper right")
    clean_axes(ax)
    record(out_path, pd.DataFrame(rows), suffix="animals",
           note="one row per state x speed x animal: fraction of that animal's post-window trials (canonical K-means label) "
                "after fast (F) or slow (S) reversals")
    record(out_path, comp, suffix="composition_wide", note="same data, wide, with n_trials per animal x speed")
    _finish(fig, out_path)


# ---------------------------------------------------------------- c
def plot_panel_c(wq, stats_c, config, out_path):
    p = config["plotting"]; fs = p["fontsize"]; colors = p["animal_colors"]; ac = p["adaptation_colors"]
    animals = sort_animals(list(wq["Animal_Name"].unique()), p["animal_order"])
    metrics = [("win_stay", "win-stay"), ("lose_switch", "lose-switch"), ("q_adherence", "Q-value adherence")]
    fig, axes = plt.subplots(1, 3, figsize=(4.6, 2.2), gridspec_kw={"wspace": 0.7})
    rng = np.random.default_rng(config["random_seed"])
    for ax, (m, lab) in zip(axes, metrics):
        w = wq.pivot(index="Animal_Name", columns="Adaptation_Speed", values=m).reindex(animals)
        j = jitter(rng, len(animals), 0.06)
        for k, a in enumerate(animals):
            ax.plot([0 + j[k], 1 + j[k]], [w.loc[a, "fast"], w.loc[a, "slow"]], color=colors[a], lw=0.5, alpha=0.7)
            ax.scatter([0 + j[k], 1 + j[k]], [w.loc[a, "fast"], w.loc[a, "slow"]], color=colors[a], s=10, zorder=3)
        mean_with_error(ax, [0, 1], [w["fast"].mean(), w["slow"].mean()], [w["fast"].sem(), w["slow"].sem()],
                        colors=[ac["fast"], ac["slow"]], width=0.5)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["fast", "slow"], fontsize=fs); ax.set_xlim(-0.6, 1.6)
        ax.set_title(f"{lab}\n{_stat_text(stats_c[m])}", fontsize=fs - 1)
        ax.set_ylim(0, 1); clean_axes(ax)
    axes[0].set_ylabel("probability", fontsize=fs)
    add_animal_legend(axes[0], animals, colors, fontsize=fs - 2.5, loc="lower left")
    record(out_path, wq, note="one row per animal x speed, pooled over that animal's post-window trials: win_stay, lose_switch, "
                              "q_adherence (choice of the option with the higher Q from the animal's own fitted model; ties excluded)")
    _finish(fig, out_path)


# ---------------------------------------------------------------- d
def plot_panel_d(real_slopes, agent_bin_summary, grad_cmp, inter_cmp, labels, gradient_bins, min_trials, config, out_path):
    """Left: choice-on-dQ slope within previous-window Exploration by
    previous-window reward-rate bin (animals vs agent). Middle: gradient
    (slope high bin - slope low bin) per animal vs the agent. Right:
    Q_diff x reward-rate interaction per animal vs the agent."""
    p = config["plotting"]; fs = p["fontsize"]; colors = p["animal_colors"]; lw = p["line_width"]
    animals = sort_animals(list(real_slopes["Animal_Name"].unique()), p["animal_order"])
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), gridspec_kw={"width_ratios": [2.2, 1.3, 1.3], "wspace": 0.5})
    ax = axes[0]
    bins = sorted(real_slopes["bin"].unique())          # bins drawn (ids into `labels`)
    xpos = {b: i for i, b in enumerate(bins)}
    nb = len(bins)
    a = agent_bin_summary[agent_bin_summary["bin"].isin(bins)].copy()
    a["x"] = a["bin"].map(xpos)
    ax.fill_between(a["x"], a["agent_lo95"], a["agent_hi95"], color=AGENT_COLOR, alpha=0.3, lw=0, label="agent 95%")
    ax.plot(a["x"], a["agent_mean"], color=AGENT_COLOR, lw=1.2, label="agent mean")
    rng = np.random.default_rng(config["random_seed"])
    w = real_slopes.pivot(index="Animal_Name", columns="bin", values="slope").reindex(animals)[bins]
    for k, an in enumerate(animals):
        j = jitter(rng, 1, 0.1)[0]
        ax.plot(np.arange(nb) + j, w.loc[an].values, color=colors[an], lw=0.5, alpha=0.6)
        ax.scatter(np.arange(nb) + j, w.loc[an].values, color=colors[an], s=9, zorder=3)
    mean_with_error(ax, np.arange(nb), w.mean().values, w.sem().values, colors="black", width=0.4)
    ax.axhline(0, color="gray", ls="--", lw=lw)
    for g in gradient_bins:  # the two bins compared in the middle panel
        ax.axvspan(xpos[g] - 0.45, xpos[g] + 0.45, color="#f3f3f3", lw=0, zorder=0)
    ax.set_xticks(range(nb)); ax.set_xticklabels([labels[b] for b in bins], rotation=30, ha="right", fontsize=fs - 1)
    ax.set_xlabel("reward rate, previous 5 trials", fontsize=fs)
    ax.set_ylabel("choice slope on Q_right - Q_left", fontsize=fs)
    ax.set_ylim(min(-1.0, np.nanmin(w.values) - 0.3, a["agent_lo95"].min() - 0.3),
                max(3.0, np.nanmax(w.values) + 0.3, a["agent_hi95"].max() + 0.3))
    ax.add_artist(ax.legend(frameon=False, fontsize=fs - 2, loc="upper left"))
    clean_axes(ax)
    ax_left = ax
    for ax, cmp_df, ylab in [(axes[1], grad_cmp, f"slope {labels[gradient_bins[1]]}\n- slope {labels[gradient_bins[0]]}"),
                             (axes[2], inter_cmp, "Q_diff x reward-rate\ninteraction")]:
        names = animals + ["mean_across_animals"]
        per = cmp_df.set_index("Animal_Name").reindex(names)
        for i, an in enumerate(names):
            r = per.loc[an]
            x = i + (0.5 if an == "mean_across_animals" else 0)
            ax.plot([x, x], [r["agent_lo95"], r["agent_hi95"]], color=AGENT_COLOR, lw=3, solid_capstyle="butt")
            ax.scatter([x], [r["agent_mean"]], marker="_", color="black", s=30, zorder=2)
            ax.scatter([x], [r["real"]], color=colors.get(an, "black"), s=16 if an in colors else 22, zorder=3,
                       edgecolor="black", linewidth=0.3)
        ax.axhline(0, color="gray", ls="--", lw=lw)
        ax.set_xticks(list(range(len(animals))) + [len(animals) + 0.5])
        ax.set_xticklabels(animals + ["mean"], rotation=60, ha="right", fontsize=fs - 1)
        ax.set_ylabel(ylab, fontsize=fs - 1); clean_axes(ax)
    ax_left.legend(handles=[Line2D([0], [0], color=colors.get(an, "#888888"), linewidth=1.6, label=an) for an in animals],
                   fontsize=fs - 2.5, frameon=False, loc="lower right", ncol=2, handlelength=1.2, labelspacing=0.3,
                   columnspacing=0.8)   # two columns: one column reached the dashed zero line
    record(out_path, real_slopes, suffix="animals_by_bin",
           note=f"coloured dots: per animal x reward-rate bin logistic slope of choosing right on Q_right-Q_left within "
                f"previous-window K-means Exploration trials (Q ties excluded); slope NaN if n_trials < {min_trials}")
    record(out_path, agent_bin_summary, suffix="agent_by_bin",
           note="grey: mode-free agent, across-animal mean slope per bin; mean and 2.5-97.5 percentiles over simulated data sets")
    record(out_path, grad_cmp, suffix="gradient", note="middle: per animal gradient (slope high bin - slope low bin), real vs "
           "agent mean and 2.5-97.5 percentiles; p_empirical one-sided (agent >= real); last row = mean across animals")
    record(out_path, inter_cmp, suffix="interaction", note="right: per animal Q_diff x reward-rate interaction coefficient "
           "(logistic regression within Exploration), real vs agent; p_empirical one-sided; last row = mean across animals")
    _finish(fig, out_path)


def plot_panel_d_left(real_slopes, agent_bin_summary, labels, bin_p, config, out_path, block=(1.9, 1.9),
                      state_color="#f39c12"):
    """New Fig 6g = the LEFT sub-panel of Fig 7d only (Fig7d_exploration_value_dependence_vs_agent.svg is kept):
    choice-on-dQ slope within previous-window Exploration by previous-window reward-rate bin. Animals: thin
    lines + dots (animal colour), mean +/- SEM (black); frozen strategy: grey 95% band, open diamonds = mean.
    Stars: across-animal mean vs the strategy's distribution of across-animal means per bin
    (`bin_p[bin]`, empirical two-sided p from the notebook; not recomputed)."""
    p = config["plotting"]; fs = p["fontsize"]; colors = p["animal_colors"]
    animals = sort_animals(list(real_slopes["Animal_Name"].unique()), p["animal_order"])
    fig, (ax,) = block_figure(block, [(0.42, 0.62, 1.58, 1.16)])
    bins = sorted(real_slopes["bin"].unique()); nb = len(bins); x = np.arange(nb)
    a = agent_bin_summary.set_index("bin").reindex(bins)
    ax.fill_between(x, a["agent_lo95"], a["agent_hi95"], color=AGENT_COLOR, alpha=0.6, lw=0, zorder=1)
    ax.scatter(x, a["agent_mean"], marker="D", s=12, facecolor="white", edgecolor=AGENT_COLOR, linewidths=0.9, zorder=2)
    rng = np.random.default_rng(config["random_seed"])
    w = real_slopes.pivot(index="Animal_Name", columns="bin", values="slope").reindex(animals)[bins]
    for an in animals:
        j = jitter(rng, 1, 0.08)[0]
        ax.plot(x + j, w.loc[an].values, color=colors[an], lw=0.5, alpha=0.6, zorder=3)
        ax.scatter(x + j, w.loc[an].values, color=colors[an], s=9, zorder=4, edgecolors="white", linewidths=0.3)
    ax.errorbar(x, w.mean().values, yerr=w.sem().values, fmt="o-", color="black", ms=3, lw=0.9, capsize=3,
                capthick=0.8, elinewidth=0.8, zorder=6)
    ax.set_ylim(0, 3.2); ax.set_yticks([0, 1, 2, 3])
    for xi, b in enumerate(bins):
        if b in bin_p:
            top = max(np.nanmax(w[b].values), a.loc[b, "agent_hi95"])
            ax.text(xi, top + 0.08, stars(bin_p[b]), ha="center", va="bottom", fontsize=fs if bin_p[b] < 0.05 else SMALL_FS)
    ax.set_xticks(x); ax.set_xticklabels([labels[b] for b in bins], rotation=40, ha="right", rotation_mode="anchor",
                                         fontsize=fs - 1)
    ax.set_xlim(-0.4, nb - 0.6)
    ax.set_xlabel("reward rate, last 5 trials", fontsize=fs, labelpad=1)
    ax.set_ylabel("slope on Q difference", fontsize=fs, labelpad=2)
    ax.set_title("Exploration", fontsize=fs, color=state_color, pad=3)
    hp, hd, lab = strategy_handle()
    ax.legend(handles=[(hp, hd)], labels=[lab], frameon=False, fontsize=SMALL_FS, loc="lower right",
              handletextpad=0.4, borderaxespad=0.1, handlelength=1.0)
    clean_axes(ax); ax.tick_params(labelsize=fs)
    record(out_path, real_slopes, suffix="animals_by_bin",
           note="coloured lines/dots: per animal x reward-rate bin logistic slope of choosing right on Q_right-Q_left "
                "within previous-window K-means Exploration trials (Q ties excluded); black = mean +/- SEM across animals")
    record(out_path, agent_bin_summary[agent_bin_summary["bin"].isin(bins)].assign(
               p_empirical_mean_vs_strategy=[bin_p.get(b, np.nan) for b in agent_bin_summary["bin"] if b in bins]),
           suffix="strategy_by_bin",
           note="grey: frozen strategy (each animal's 5-lag history model replayed on its own sessions), across-animal "
                "mean slope per bin: mean (open diamond) and 2.5-97.5 percentiles (band) over simulated data sets; "
                "p_empirical = animals' mean vs that distribution, two-sided (stars)")
    save_block(fig, out_path)


# ---------------------------------------------------------------- e
def plot_panel_e(occ_real, occ_agent_summary, labels, config, out_path):
    """Exploration occupancy (previous-window label), total and by
    previous-window reward-rate bin: animals vs agent."""
    p = config["plotting"]; fs = p["fontsize"]; colors = p["animal_colors"]
    animals = sort_animals(list(occ_real["Animal_Name"].unique()), p["animal_order"])
    cols = ["occupancy"] + [f"occ_bin{j}" for j in range(len(labels))]
    xt = ["all"] + labels
    fig, ax = plt.subplots(figsize=(3.6, 2.3))
    a = occ_agent_summary.set_index("measure").reindex(cols)
    x = np.arange(len(cols))
    for i in x:
        ax.plot([i + 0.22, i + 0.22], [a["agent_lo95"].iloc[i], a["agent_hi95"].iloc[i]], color=AGENT_COLOR, lw=3, solid_capstyle="butt")
        ax.scatter([i + 0.22], [a["agent_mean"].iloc[i]], marker="_", color="black", s=30, zorder=2)
    rng = np.random.default_rng(config["random_seed"])
    w = occ_real.set_index("Animal_Name").reindex(animals)[cols]
    for an in animals:
        ax.scatter(x - 0.12 + jitter(rng, len(x), 0.06), w.loc[an].values, color=colors[an], s=9, zorder=3)
    mean_with_error(ax, x - 0.12, w.mean().values, w.sem().values, colors="black", width=0.3)
    ax.set_xticks(x); ax.set_xticklabels(xt, rotation=30, ha="right", fontsize=fs - 1)
    ax.set_ylabel("fraction of all trials\n(Exploration, previous-window label)", fontsize=fs - 1)
    ax.set_xlabel("reward rate, previous 5 trials", fontsize=fs)
    ax.legend(handles=[Line2D([0], [0], color=AGENT_COLOR, lw=3, label="agent 95%")], frameon=False, fontsize=fs - 2, loc="upper right")
    add_animal_legend(ax, animals, colors, fontsize=fs - 2.5, loc="center right")
    clean_axes(ax)
    record(out_path, occ_real, note="coloured dots: per animal fraction of all labelled trials in previous-window Exploration "
                                    "(occupancy) and in Exploration within each reward-rate bin (occ_bin0..)")
    record(out_path, occ_agent_summary, suffix="agent", note="grey: agent across-animal mean per measure, mean and "
                                                             "2.5-97.5 percentiles over simulated data sets")
    _finish(fig, out_path)


# ---------------------------------------------------------------- f
def plot_panel_f(fs_real, fs_cmp, metrics, config, out_path):
    """Fast - slow differences in the post-window trials, per animal, against
    the mode-free agent (does the agent produce the same fast/slow split?)."""
    p = config["plotting"]; fs = p["fontsize"]; colors = p["animal_colors"]; lw = p["line_width"]
    animals = sort_animals(list(fs_real["Animal_Name"].unique()), p["animal_order"])
    fig, ax = plt.subplots(figsize=(4.6, 2.3))
    rng = np.random.default_rng(config["random_seed"])
    for i, (m, lab) in enumerate(metrics):
        c = fs_cmp[m]
        grp = c[c["Animal_Name"] == "mean_across_animals"].iloc[0]
        ax.plot([i + 0.22, i + 0.22], [grp["agent_lo95"], grp["agent_hi95"]], color=AGENT_COLOR, lw=3, solid_capstyle="butt")
        ax.scatter([i + 0.22], [grp["agent_mean"]], marker="_", color="black", s=30, zorder=2)
        v = fs_real.set_index("Animal_Name").reindex(animals)[m]
        j = jitter(rng, len(animals), 0.06)
        for k, an in enumerate(animals):
            ax.scatter([i - 0.12 + j[k]], [v.loc[an]], color=colors[an], s=9, zorder=3)
        mean_with_error(ax, [i - 0.12], [v.mean()], [v.sem()], colors="black", width=0.3)
    ax.axhline(0, color="gray", ls="--", lw=lw)
    ax.set_xticks(range(len(metrics))); ax.set_xticklabels([l for _, l in metrics], rotation=30, ha="right", fontsize=fs - 1)
    ax.set_ylabel("fast - slow", fontsize=fs)
    ax.add_artist(ax.legend(handles=[Line2D([0], [0], color=AGENT_COLOR, lw=3, label="agent mean across animals, 95%")],
                            frameon=False, fontsize=fs - 2, loc="upper right"))
    add_animal_legend(ax, animals, colors, fontsize=fs - 2.5, loc="lower left")
    ax.get_legend().set_bbox_to_anchor((1.0, 0.0))   # outside the axes, right
    clean_axes(ax)
    rows = [dict(r, metric=m) for m, _ in metrics for r in fs_cmp[m].to_dict("records")]
    record(out_path, fs_real, suffix="animals", note="coloured dots: per animal fast - slow difference in each post-window measure")
    record(out_path, pd.DataFrame(rows), suffix="agent_comparison",
           note="per animal and mean_across_animals: real value, agent mean, 2.5-97.5 percentiles, two-sided empirical p")
    _finish(fig, out_path)
