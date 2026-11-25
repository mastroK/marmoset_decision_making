"""RA14 panels (added 2026-11-24): frozen strategy vs the ideal Bayesian observer.

a: excess stickiness at 80/20 per group (animal minus ideal observer on the same sessions);
b: excess stickiness across schedules within animal;
c: summed loss weight at 80/20, animals (bars with dots) vs the ideal observer (grey band, open diamond).
House style of the restyled paper figures: 8 pt Arial, bars with individual dots, frozen-strategy /
null grey, group markers as Fig 9 (marmoset circles in each animal's colour, PT2026 triangles, Beron squares).
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .style import clean_axes, jitter, NULL_GREY
from ..io.source_data import record

GROUPS = ["marmoset", "mouse_pt2026", "mouse_beron"]
GROUP_LABEL = {"marmoset": "marmoset", "mouse_pt2026": "mouse (this study)", "mouse_beron": "mouse (Beron et al.)"}   # as config fig9.group_display
GROUP_COLOR = {"marmoset": "#000000", "mouse_pt2026": "#332288", "mouse_beron": "#8C564B"}
GROUP_MARKER = {"marmoset": "o", "mouse_pt2026": "^", "mouse_beron": "s"}


def _dot_colors(g, animals, config):
    if g == "marmoset":
        ac = config["plotting"]["animal_colors"]
        return [ac.get(a, "#888888") for a in animals]
    return [GROUP_COLOR[g]] * len(animals)


def _stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def _bracket(ax, x0, x1, y, text, fs):
    ax.plot([x0, x0, x1, x1], [y - 0.02, y, y, y - 0.02], color="black", lw=0.6, transform=ax.get_xaxis_transform())
    ax.text((x0 + x1) / 2, y + 0.005, text, ha="center", va="bottom", fontsize=fs - 1, transform=ax.get_xaxis_transform())


def plot_ra14(per_animal, tests, config, out_path):
    """per_animal: DataFrame with group, set, animal, excess_stickiness, loss_sum, ideal_loss_mean,
    ideal_loss_lo95, ideal_loss_hi95. tests: the manifest's 'tests' dict."""
    p = config["plotting"]; fs = p["fontsize"]; lw = p["line_width"]
    rng = np.random.default_rng(config["random_seed"])
    W, H = 7.0, 2.1
    fig = plt.figure(figsize=(W, H))
    axa = fig.add_axes([0.55 / W, 0.62 / H, 1.35 / W, 1.25 / H])
    axb = fig.add_axes([2.55 / W, 0.62 / H, 2.3 / W, 1.25 / H])
    axc = fig.add_axes([5.45 / W, 0.62 / H, 1.35 / W, 1.25 / H])
    m80 = {"marmoset": "80-20 main", "mouse_pt2026": "80-20", "mouse_beron": "80-20"}

    # a: excess stickiness at 80/20
    rows = []
    for i, g in enumerate(GROUPS):
        d = per_animal[(per_animal.group == g) & (per_animal.set == m80[g])]
        v = d["excess_stickiness"].to_numpy()
        axa.bar(i, v.mean(), 0.6, color=GROUP_COLOR[g], alpha=0.25, edgecolor="black", linewidth=lw, zorder=2)
        axa.errorbar(i, v.mean(), yerr=v.std(ddof=1) / np.sqrt(len(v)), fmt="none", color="black", lw=lw, capsize=3, zorder=4)
        axa.scatter(i + jitter(rng, len(v), 0.12), v, s=9, marker=GROUP_MARKER[g], color=_dot_colors(g, d["animal"], config),
                    edgecolor="white" if g == "marmoset" else "none", linewidth=0.3, zorder=3)
        rows.append(d.assign(panel="a"))
    for j, g in enumerate(["mouse_pt2026", "mouse_beron"], start=1):
        t = tests["species_80_20"][f"marmoset_vs_{g}"]["excess_stickiness"]
        _bracket(axa, 0, j, 0.88 + 0.1 * (j - 1), _stars(t["p"]), fs)
    axa.axhline(0, color="black", lw=lw)
    axa.set_xticks(range(3)); axa.set_xticklabels([GROUP_LABEL[g] for g in GROUPS], rotation=35, ha="right", fontsize=fs - 1)
    axa.set_ylabel("excess stickiness\n(animal − ideal, log-odds)", fontsize=fs)
    axa.set_title("80/20", fontsize=fs)

    # b: excess stickiness across schedules, within animal
    steps = [("marmoset", ["90-10", "80-20"]), ("mouse_beron", ["90-10", "80-20", "70-30"]),
             ("mouse_pt2026", ["90-10", "80-20"]), ("mouse_pt2026", ["80-20", "70-30"])]
    xpos = {("marmoset", "90-10"): 0, ("marmoset", "80-20"): 1, ("mouse_beron", "90-10"): 2.6, ("mouse_beron", "80-20"): 3.6,
            ("mouse_beron", "70-30"): 4.6}
    for g, sch in steps[:2]:
        piv = per_animal[per_animal.group == g].pivot(index="animal", columns="set", values="excess_stickiness")[sch].dropna()
        xs = [xpos[(g, s)] for s in sch]
        cols = _dot_colors(g, piv.index, config)
        for (a, r), c in zip(piv.iterrows(), cols):
            axb.plot(xs, r.values, color=c, lw=0.6, alpha=0.6, marker=GROUP_MARKER[g], ms=2.5, zorder=2)
        mean, sem = piv.mean(), piv.sem()
        axb.errorbar(xs, mean.values, yerr=sem.values, color=GROUP_COLOR[g], lw=1.4, marker=GROUP_MARKER[g], ms=4,
                     capsize=2, zorder=4)
        rows.append(piv.reset_index().melt(id_vars="animal", var_name="set", value_name="excess_stickiness").assign(group=g, panel="b"))
    tm = tests["within_animal_steps"]["marmoset|80-20_minus_90-10"]; tb = tests["within_animal_steps"]["mouse_beron|80-20_minus_90-10"]
    ts = tests["shared_step_species"]["excess_stickiness_change"]
    _bracket(axb, 0, 1, 0.95, _stars(tm["p"]), fs); _bracket(axb, 2.6, 3.6, 0.95, _stars(tb["p"]), fs)
    axb.text(1.8, 1.04, f"species difference in change: {_stars(ts['p'])}", ha="center", fontsize=fs - 1,
             transform=axb.get_xaxis_transform())
    axb.axhline(0, color="black", lw=lw)
    axb.set_xticks([0, 1, 2.6, 3.6, 4.6]); axb.set_xticklabels(["90/10", "80/20", "90/10", "80/20", "70/30"], fontsize=fs - 1)
    axb.text(0.5, -0.32, "marmoset", ha="center", fontsize=fs - 1, transform=axb.get_xaxis_transform())
    axb.text(3.6, -0.32, "mouse (Beron)", ha="center", fontsize=fs - 1, transform=axb.get_xaxis_transform())
    axb.set_xlim(-0.5, 5.1)
    axb.set_ylabel("excess stickiness", fontsize=fs)

    # c: summed loss weight at 80/20, animals vs ideal observer
    for i, g in enumerate(GROUPS):
        d = per_animal[(per_animal.group == g) & (per_animal.set == m80[g])]
        v = d["loss_sum"].to_numpy()
        axc.bar(i - 0.15, v.mean(), 0.35, color=GROUP_COLOR[g], alpha=0.25, edgecolor="black", linewidth=lw, zorder=2)
        axc.scatter(i - 0.15 + jitter(rng, len(v), 0.06), v, s=7, marker=GROUP_MARKER[g],
                    color=_dot_colors(g, d["animal"], config), zorder=3)
        lo, hi, mu = d["ideal_loss_lo95"].mean(), d["ideal_loss_hi95"].mean(), d["ideal_loss_mean"].mean()
        axc.plot([i + 0.2, i + 0.2], [lo, hi], color=NULL_GREY, lw=5, solid_capstyle="butt", zorder=2)
        axc.scatter(i + 0.2, mu, marker="D", s=12, facecolor="white", edgecolor="#7a7a7a", linewidth=0.8, zorder=3)
    axc.axhline(0, color="black", lw=lw)
    axc.set_xticks(range(3)); axc.set_xticklabels([GROUP_LABEL[g] for g in GROUPS], rotation=35, ha="right", fontsize=fs - 1)
    axc.set_ylabel("summed weight of an\nunrewarded choice (log-odds)", fontsize=fs)
    axc.scatter([], [], marker="D", s=12, facecolor="white", edgecolor="#7a7a7a", label="ideal observer (95%)")
    axc.legend(fontsize=fs - 2, frameon=False, loc="lower left", handletextpad=0.2, borderaxespad=0.1)
    axc.set_title("80/20", fontsize=fs)

    for ax in (axa, axb, axc):
        clean_axes(ax); ax.tick_params(labelsize=fs - 1, length=p["tick_length"])
    record(out_path, pd.concat(rows, ignore_index=True),
           note="Panels a-b: excess stickiness = summed stickiness weight of the animal's frozen strategy minus the mean over "
                "100 ideal-observer runs on the same sessions (log-odds). One row per animal and data set; set '80-20 main' "
                "is the Figs 6-7 marmoset data set, other marmoset sets are Fig 8's.")
    record(out_path, per_animal[["group", "set", "animal", "loss_sum", "ideal_loss_mean", "ideal_loss_lo95", "ideal_loss_hi95"]],
           suffix="loss_weight",
           note="Panel c: summed weight (log-odds, 5 lags) pushing toward a side after an unrewarded choice there; the "
                "animal's frozen strategy vs the ideal observer's mean and 2.5-97.5 percentiles over 100 runs on the same sessions.")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_ra14b(steps, config, out_path):
    """Fig 8 steps: observed change in state occupancy (per animal, mean +/- SEM) against the ideal
    observer's predicted change, for both choice rules (grey 95% band over runs of the group mean;
    open diamond = 'belief' (Thompson), open square = 'greedy'). `steps`: list of dicts with keys
    group, label, state, observed (array), ideal = {policy: {"mean", "lo95", "hi95"}}, animals."""
    p = config["plotting"]; fs = p["fontsize"]; lw = p["line_width"]
    rng = np.random.default_rng(config["random_seed"])
    states = ["Exploitation", "Exploration", "Bias"]
    sc = config["plotting"].get("state_colors_kmeans", {})
    labels = [s["label"] for s in steps if s["state"] == states[0]]
    W, H = 7.2, 2.2
    fig = plt.figure(figsize=(W, H))
    rows = []
    for j, st in enumerate(states):
        ax = fig.add_axes([(0.55 + j * 2.35) / W, 0.75 / H, 1.85 / W, 1.2 / H])
        for i, s in enumerate([s for s in steps if s["state"] == st]):
            g = s["group"]; v = np.asarray(s["observed"], float)
            ax.scatter(i - 0.12 + jitter(rng, len(v), 0.05), v, s=8, marker=GROUP_MARKER[g],
                       color=_dot_colors(g, s["animals"], config), zorder=3)
            ax.errorbar(i - 0.12, v.mean(), yerr=v.std(ddof=1) / np.sqrt(len(v)), fmt="_", color="black", ms=8,
                        capsize=2, lw=lw, zorder=4)
            for k, (pol, mk) in enumerate([("thompson", "D"), ("greedy", "s")]):
                x = i + 0.12 + 0.13 * k
                r = s["ideal"][pol]
                ax.plot([x, x], [r["lo95"], r["hi95"]], color=NULL_GREY, lw=4, solid_capstyle="butt", zorder=2)
                ax.scatter(x, r["mean"], marker=mk, s=10, facecolor="white", edgecolor="#7a7a7a", linewidth=0.8, zorder=3)
                rows.append({"state": st, "step": s["label"], "policy": pol, **r})
            rows += [{"state": st, "step": s["label"], "policy": "observed", "animal": a, "change": float(x_)}
                     for a, x_ in zip(s["animals"], v)]
        ax.axhline(0, color="black", lw=lw, ls=":")
        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=fs - 2)
        ax.set_title(st, fontsize=fs, color=sc.get(st, "black"))
        clean_axes(ax); ax.tick_params(labelsize=fs - 1, length=p["tick_length"])
        if j == 0:
            ax.set_ylabel("Δ fraction of trials", fontsize=fs)
    ax.scatter([], [], marker="D", s=10, facecolor="white", edgecolor="#7a7a7a", label="ideal, choice ∝ belief")
    ax.scatter([], [], marker="s", s=10, facecolor="white", edgecolor="#7a7a7a", label="ideal, greedy")
    ax.legend(fontsize=fs - 2, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0), handletextpad=0.2)
    record(out_path, pd.DataFrame(rows),
           note="Change in state occupancy (labelled trials outside the 5-trial post-reversal window) between schedules: "
                "observed per animal, and the ideal observer's group-mean change (mean and 2.5-97.5 percentiles over 100 "
                "runs on each animal's own sessions) for each choice rule.")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
