"""Supplementary Figure S5 e-f (controls), drawn from RA12 (directed vs random exploration) and RA11
(GLM-HMM held-out model comparison) in the house style of the restyled Figures 6-8 (added 2026-11-25).

Each panel fills a block of width x height inches (whole panel incl. axis labels and legend, excluding the
panel letter; config suppfig5_ra11_12.blocks_in), axes placed in inches, saved with bbox_inches="tight".
Only the drawing is new: every plotted value is the notebook's own (the RA12 / RA11 manifest entries), and
the stars use p values the manifests already hold. The earlier panels (RA12a_exploration_type_by_state.svg,
RA11a_heldout_gain_vs_K.svg) are still drawn by the notebooks, unchanged.

Groups: marmosets (dots / thin lines in each animal's colour, two-letter names; group mean in black) and the
mice of Beron et al. (group colour #8C564B, squares), the mouse data set both notebooks load
(species_data.SPECIES = marmoset, mouse_beron). The control is each animal's frozen strategy (its fitted
choice-history policy, simulated on its own sessions), always in grey.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple

from .style import jitter, mean_with_error, abbrev, NULL_GREY
from .fig9_cross_species import _finish, _stars, _strategy_bar, _strategy_handle, _animal_handles, _disp, LEG, TFS
from ..io.source_data import record

SPECIES = ["marmoset", "mouse_beron"]
# group style as Figure 9 / Figure 8 (Fig9.ipynb group_style): marmoset black circles, Beron mice brown squares
GROUP = {"marmoset": {"color": "#000000", "marker": "o", "linestyle": "-"},
         "mouse_beron": {"color": "#8C564B", "marker": "s", "linestyle": "--"}}


def _block(config, key):
    W, H = config["suppfig5_ra11_12"]["blocks_in"][key]
    return plt.figure(figsize=(W, H))


def _ax(fig, l, b, w, h):
    W, H = fig.get_size_inches()
    return fig.add_axes([l / W, b / H, w / W, h / H])


def _colors(animals, sp, config):
    ac = config["plotting"]["animal_colors"]
    return [ac.get(a, "#888888") for a in animals] if sp == "marmoset" else [GROUP[sp]["color"]] * len(animals)


def _legend(fig, x, y_top, animals, config, group_handles, notes=()):
    """Marmoset animals (two-letter names, two columns) under a 'marmoset' heading, then the other entries;
    top-left corner at (x, y_top) inches. notes: plain text lines under the legend."""
    W, H = fig.get_size_inches()
    h1 = _animal_handles(animals, config)
    l1 = fig.legend(handles=h1, loc="upper left", bbox_to_anchor=(x / W, y_top / H), frameon=False, fontsize=LEG,
                    title="marmoset", title_fontsize=LEG, alignment="left", handletextpad=0.1, labelspacing=0.25,
                    columnspacing=0.6, borderaxespad=0, borderpad=0, ncol=2)
    rows = int(np.ceil(len(h1) / 2)) + 1
    y2 = y_top - (rows * 0.09 + 0.09)
    hs, labs = zip(*group_handles)
    l2 = fig.legend(handles=list(hs), labels=list(labs), loc="upper left", bbox_to_anchor=(x / W, y2 / H),
                    frameon=False, fontsize=LEG, handletextpad=0.4, labelspacing=0.45, borderaxespad=0, borderpad=0,
                    handler_map={tuple: HandlerTuple(ndivide=1, pad=0)}, handlelength=1.8)
    extra = [l1, l2]
    if notes:
        nl = sum(lab.count("\n") + 1 for lab in labs)
        y3 = y2 - (nl * 0.098 + (len(labs) - 1) * 0.045 + 0.08)
        extra.append(fig.text(x / W, y3 / H, "\n".join(notes), ha="left", va="top", fontsize=LEG, color="#333333"))
    return extra


def _save(fig, out_path, extra):
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.02, bbox_extra_artists=tuple(extra))
    plt.close(fig)


# ----------------------------------------------------------------------- S5e (RA12)
def plot_directed_vs_random_s5(by_species, config, out_path, states=("Exploitation", "Exploration")):
    """Per-animal regression weights (Gershman 2018 design, standardised regressors) in Exploitation and
    Exploration, one axes per weight: value; uncertainty bonus (> 0 = directed exploration); value x total
    uncertainty (< 0 = uncertainty-scaled random exploration). Per state: marmosets (animal colours) then
    Beron mice (brown squares), each with the group mean +/- SEM and, to its right, the frozen strategy's
    across-animal mean (grey open diamond) and 95% range over its 50 simulated data sets (grey bar).
    Stars: two-sided empirical p of the animals' mean vs the frozen strategy's distribution
    (by_species[sp]["vs_frozen_agent"][state][coef]["mean_across_animals"]["p_empirical"]; with 50
    simulations the smallest possible p is 2/51 = 0.039).
    by_species: RA12 manifest "by_species" (the notebook's `out`)."""
    sc = config["plotting"]["state_colors_kmeans"]
    rng = np.random.default_rng(config["random_seed"])
    coefs = [("w_V", "value", "> 0: choice follows value"),
             ("w_RU", "uncertainty bonus (directed)", "> 0: directed exploration"),
             ("w_V_x_TU", "value × total uncertainty (random)", "< 0: random exploration")]
    fig = _block(config, "e")
    b, h, w = 0.29, 1.56, 1.62
    lefts = [0.42 + i * 2.08 for i in range(len(coefs))]
    # x layout: state at 0 / 1; marmosets left of it, mice right; each group's frozen-strategy bar beside it
    xoff = {"marmoset": -0.27, "mouse_beron": 0.13}
    bar_dx = 0.15
    rows, grows = [], []
    for j, ((c, title, sub), l) in enumerate(zip(coefs, lefts)):
        ax = _ax(fig, l, b, w, h)
        ax.axhline(0, color="black", lw=0.5, ls=":", zorder=0)
        tops, bots, starpos = [], [], []
        for k, st in enumerate(states):
            for sp in SPECIES:
                cmp_ = by_species[sp]["vs_frozen_agent"][st][c]
                v = pd.Series({r["Animal_Name"]: r["real"] for r in cmp_["per_animal"]}).dropna()
                x = k + xoff[sp]
                ax.scatter(x + jitter(rng, len(v), 0.035), v.to_numpy(), s=10, c=_colors(v.index, sp, config),
                           marker=GROUP[sp]["marker"], edgecolors="white", linewidths=0.3, zorder=5)
                sem = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0
                mean_with_error(ax, [x], [v.mean()], [sem], colors=GROUP[sp]["color"], width=0.16, lw=0.75,
                                capsize=3, zorder=10)
                g = cmp_["mean_across_animals"]
                _strategy_bar(ax, x + bar_dx, g["agent_mean"], g["agent_lo95"], g["agent_hi95"])
                tops.append(max(v.max(), v.mean() + sem, g["agent_hi95"]))
                bots.append(min(v.min(), v.mean() - sem, g["agent_lo95"]))
                starpos.append((x + bar_dx / 2, g["p_empirical"]))
                grows.append({"weight": c, "state": st, "group": _disp(sp, config), "n_animals": len(v),
                              "animals_mean": v.mean(), "animals_sem": sem,
                              "frozen_strategy_mean": g["agent_mean"], "frozen_strategy_ci95_low": g["agent_lo95"],
                              "frozen_strategy_ci95_high": g["agent_hi95"], "n_sims": g["n_sims_valid"],
                              "p_empirical_two_sided_vs_frozen_strategy": g["p_empirical"]})
                for r in cmp_["per_animal"]:
                    rows.append({"weight": c, "state": st, "group": _disp(sp, config), "Animal_Name": r["Animal_Name"],
                                 "weight_value": r["real"], "own_frozen_strategy_mean": r["agent_mean"],
                                 "own_frozen_strategy_ci95_low": r["agent_lo95"],
                                 "own_frozen_strategy_ci95_high": r["agent_hi95"]})
        ytop, ybot = max(max(tops), 0.0), min(min(bots), 0.0)
        span = ytop - ybot
        for x, p in starpos:
            s_ = _stars(p)
            ax.text(x, ytop + 0.04 * span, s_, ha="center", va="bottom", fontsize=TFS if s_ != "ns" else LEG)
        ax.set_ylim(ybot - 0.05 * span, ytop + 0.17 * span)
        ax.set_xlim(-0.5, 1.5)
        ax.set_xticks(range(len(states)))
        ax.set_xticklabels(states)
        for tl, st in zip(ax.get_xticklabels(), states):
            tl.set_color(sc[st]); tl.set_fontweight("bold")
        ax.yaxis.set_major_locator(plt.MaxNLocator(4))
        ax.set_title(title, fontsize=TFS, pad=9)
        ax.text(0.5, 1.0, sub, transform=ax.transAxes, ha="center", va="bottom", fontsize=LEG, color="#333333")
        if j == 0:
            ax.set_ylabel("standardised weight", fontsize=TFS, labelpad=2)
        _finish(ax, config)
    marm = sorted({r["Animal_Name"] for r in by_species["marmoset"]["real_per_animal"]})
    n_mice = len({r["Animal_Name"] for r in by_species["mouse_beron"]["real_per_animal"]})
    gh = [(Line2D([0], [0], marker="s", ls="none", markerfacecolor=GROUP["mouse_beron"]["color"],
                  markeredgecolor="white", markeredgewidth=0.3, markersize=3.6), f"{_disp('mouse_beron', config)}\n(n = {n_mice})"),
          (Line2D([0], [0], color="black", lw=1.35), "group mean ± SEM"),
          (_strategy_handle(), "frozen strategy\n(mean, 95% range)")]
    extra = _legend(fig, lefts[-1] + w + 0.28, b + h + 0.12, marm, config, gh,
                    notes=("stars: animals' mean vs", "frozen strategy"))
    record(out_path, pd.DataFrame(rows), suffix="animal_values",
           note="One row per (weight, state, group, animal) (dots): standardised regression weight of choice on value (w_V), "
                "relative uncertainty (w_RU, uncertainty bonus) and value x total uncertainty (w_V_x_TU), fitted within "
                "the K-means state (window ending on t-1); the animal's own frozen strategy, same fit on 50 simulated data "
                "sets (mean and 95% range)")
    record(out_path, pd.DataFrame(grows), suffix="group_summary",
           note="One row per (weight, state, group): animals' mean +/- SEM (black / brown mark), frozen strategy's "
                "across-animal mean (grey open diamond) and 95% range over simulations (grey bar), two-sided empirical p "
                "of the animals' mean vs that distribution (stars)")
    _save(fig, out_path, extra)


# ----------------------------------------------------------------------- S5f (RA11)
def plot_latent_state_gain_s5(per_fit, by_species_design, config, out_path, k_list=(1, 2, 3, 4),
                              designs=("value", "history")):
    """Held-out log-likelihood gain over K = 1 (bits per trial) against the number of latent states K, one axes
    per (design, species): thin lines = animals (marmosets in their colours, Beron mice brown), thick line =
    group mean +/- SEM; grey open diamonds, dashed = the frozen strategy's simulated data run through the same
    cross-validation (per animal the mean over its data sets; mean +/- SEM across animals). Stars at each K > 1:
    animals vs frozen strategy, paired across animals (by_species_design[f"{sp}|{design}"][f"K{K}"]["p"],
    one-sample t of animal minus strategy). Shared y axis.
    per_fit: rows with species, design, source ("real" / "agent"), Animal_Name, gain_K*; RA11 notebook `res`."""
    gcols = [f"gain_K{K}" for K in k_list]
    ac = config["plotting"]["animal_colors"]
    panels = [(sp, d) for d in designs for sp in SPECIES]
    fig = _block(config, "f")
    b, h, w, gap = 0.41, 1.53, 1.25, 0.17
    lefts = [0.52 + i * (w + gap) for i in range(len(panels))]
    ks = np.asarray(k_list, dtype=float)
    rows, grows = [], []
    axes = []
    for j, ((sp, d), l) in enumerate(zip(panels, lefts)):
        ax = _ax(fig, l, b, w, h)
        axes.append(ax)
        r = per_fit[(per_fit["species"] == sp) & (per_fit["design"] == d)]
        real = r[r["source"] == "real"].groupby("Animal_Name")[gcols].mean()
        ag = r[r["source"] == "agent"].groupby("Animal_Name")[gcols].mean()
        ax.axhline(0, color="black", lw=0.5, ls=":", zorder=0)
        for a, v in real.iterrows():
            col = ac.get(a, "#888888") if sp == "marmoset" else GROUP[sp]["color"]
            ax.plot(ks, v.to_numpy(), color=col, lw=0.6, alpha=0.6, marker=GROUP[sp]["marker"], markersize=2.2,
                    markeredgewidth=0, zorder=3)
            for K, c in zip(k_list, gcols):
                rows.append({"species": _disp(sp, config), "design": d, "Animal_Name": a, "K": K,
                             "gain_bits_per_trial": v[c], "frozen_strategy_gain_bits_per_trial": ag.loc[a, c]})
        n = len(real)
        am, ae = real.mean(), real.sem()
        gm, ge = ag.mean(), ag.sem()
        ax.errorbar(ks + 0.08, gm.to_numpy(), yerr=ge.to_numpy(), color=NULL_GREY, lw=1.1, ls=(0, (3, 1.5)),
                    elinewidth=0.75, capsize=3, capthick=0.75, marker="D", markersize=3.3, markerfacecolor="white",
                    markeredgecolor=NULL_GREY, markeredgewidth=0.8, zorder=4)
        ax.errorbar(ks, am.to_numpy(), yerr=ae.to_numpy(), color=GROUP[sp]["color"], lw=1.3, elinewidth=0.75,
                    capsize=3, capthick=0.75, marker=GROUP[sp]["marker"], markersize=3.3, zorder=6)
        blk = by_species_design[f"{sp}|{d}"]
        for K, c in zip(k_list, gcols):
            p = blk[f"K{K}"]["p"] if K > 1 else None
            grows.append({"species": _disp(sp, config), "design": d, "K": K, "n_animals": n,
                          "animals_mean": am[c], "animals_sem": ae[c], "frozen_strategy_mean": gm[c],
                          "frozen_strategy_sem": ge[c], "p_paired_t_animals_vs_frozen_strategy": p})
        ax.set_title(f"{'marmoset' if sp == 'marmoset' else 'mouse'}, {d} inputs", fontsize=TFS, pad=3)
        ax.set_xticks(k_list)
        ax.set_xlim(k_list[0] - 0.35, k_list[-1] + 0.35)
        ax.set_xlabel("number of states (K)", fontsize=TFS, labelpad=2)
        if j == 0:
            ax.set_ylabel("held-out gain over K = 1\n(bits per trial)", fontsize=TFS, labelpad=2)
        _finish(ax, config)
    # shared y; stars just under the top
    lo = min(a_.get_ylim()[0] for a_ in axes); hi = max(a_.get_ylim()[1] for a_ in axes)
    span = hi - lo
    for j, ((sp, d), ax) in enumerate(zip(panels, axes)):
        ax.set_ylim(lo, hi + 0.12 * span)
        ax.yaxis.set_major_locator(plt.MaxNLocator(4))
        if j:
            ax.tick_params(labelleft=False)
        blk = by_species_design[f"{sp}|{d}"]
        for K in k_list[1:]:
            s_ = _stars(blk[f"K{K}"]["p"])
            ax.text(K + 0.04, hi + 0.02 * span, s_, ha="center", va="bottom", fontsize=TFS if s_ != "ns" else LEG)
    marm = sorted(per_fit.loc[per_fit["species"] == "marmoset", "Animal_Name"].unique())
    n_mice = per_fit.loc[per_fit["species"] == "mouse_beron", "Animal_Name"].nunique()
    gh = [(Line2D([0], [0], color=GROUP["mouse_beron"]["color"], lw=0.6, alpha=0.6, marker="s", markersize=2.2,
                  markeredgewidth=0), f"{_disp('mouse_beron', config)}\n(n = {n_mice})"),
          (Line2D([0], [0], color="black", lw=1.3, marker="o", markersize=3.3), "group mean ± SEM"),
          (Line2D([0], [0], color=NULL_GREY, lw=1.1, ls=(0, (3, 1.5)), marker="D", markersize=3.3,
                  markerfacecolor="white", markeredgecolor=NULL_GREY, markeredgewidth=0.8),
           "frozen strategy,\nsimulated (mean ± SEM)")]
    extra = _legend(fig, lefts[-1] + w + 0.2, b + h + 0.12, marm, config, gh,
                    notes=("stars: animals vs frozen", "strategy, paired t"))
    record(out_path, pd.DataFrame(rows), suffix="animal_values",
           note="One row per (species, inputs, animal, K) (thin lines): GLM-HMM held-out log-likelihood gain over K = 1, "
                "bits per trial (5 session folds), and the same for the animal's frozen strategy (mean over its 5 "
                "simulated data sets)")
    record(out_path, pd.DataFrame(grows), suffix="group_summary",
           note="One row per (species, inputs, K): animals' mean +/- SEM (thick line), frozen strategy mean +/- SEM "
                "across animals (grey dashed, open diamonds), paired t p of animal minus strategy (stars, K > 1)")
    _save(fig, out_path, extra)
