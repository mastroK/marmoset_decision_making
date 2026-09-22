"""Figures for the marmoset-vs-mouse 90-10 -> 80-20 comparison. Not part
of Final_Paper_Pipeline or cross_species_comparison -- self-contained,
writes only into this analysis's own figures/ directory."""

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["svg.fonttype"] = "none"  # real, editable <text> in every SVG, not glyph outlines
import matplotlib.pyplot as plt
import numpy as np

MARMOSET_COLOR = "#1f77b4"
MOUSE_COLOR = "#d62728"
WCL_COLOR = "#2ca02c"
FONTSIZE = 9


def _clean(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_species_comparison_step(occ_m, occ_mo, id_col_m, id_col_mo, cond_col_m, cond_col_mo, from_cond, to_cond,
                                 panels, out_path):
    """One panel per state in `panels` (list of (column, label)): each
    animal/mouse's occupancy at from_cond -> to_cond as a colored point
    pair connected by a thin line, species distinguished by color. Makes
    directly visible whether the two species move the same way or
    oppositely across this matched step."""
    fig, axes = plt.subplots(1, len(panels), figsize=(3.1 * len(panels), 3.2), sharex=True)
    if len(panels) == 1:
        axes = [axes]
    x = [0, 1]
    for ax, (col, label) in zip(axes, panels):
        for species_df, id_col, cond_col, color, species_label in (
            (occ_m, id_col_m, cond_col_m, MARMOSET_COLOR, "Marmoset"),
            (occ_mo, id_col_mo, cond_col_mo, MOUSE_COLOR, "Mouse"),
        ):
            piv = species_df.set_index([id_col, cond_col])[col]
            ids = sorted({i for (i, c) in piv.index if (i, from_cond) in piv.index and (i, to_cond) in piv.index})
            for i in ids:
                y = [piv[(i, from_cond)], piv[(i, to_cond)]]
                ax.plot(x, y, "-o", color=color, alpha=0.75, markersize=4.5, linewidth=1.1, zorder=2)
        ax.set_xticks(x)
        ax.set_xticklabels([from_cond, to_cond], fontsize=FONTSIZE)
        ax.set_title(label, fontsize=FONTSIZE + 1)
        ax.set_xlim(-0.3, 1.3)
        ax.tick_params(axis="y", labelsize=FONTSIZE - 1)
        _clean(ax)
    axes[0].set_ylabel("Occupancy proportion", fontsize=FONTSIZE)
    handles = [
        plt.Line2D([0], [0], color=MARMOSET_COLOR, marker="o", label="Marmoset (n=5)"),
        plt.Line2D([0], [0], color=MOUSE_COLOR, marker="o", label="Mouse (n=6)"),
    ]
    axes[-1].legend(handles=handles, loc="best", fontsize=FONTSIZE - 1, frameon=False)
    fig.suptitle(f"Matched step: {from_cond} → {to_cond}", fontsize=FONTSIZE + 1, y=1.03)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_block_length_histogram(marmoset_lengths, mouse_lengths, out_path):
    """Two panels (different x-scales -- marmoset blocks are a near-fixed
    ~20 trials, mouse blocks range 1-450+ trials, so a single shared axis
    would make one of the two invisible). Marmoset: linear x. Mouse:
    log x, since the distribution is strongly right-skewed. Median (solid)
    and mean (dashed) marked on each; each panel's own n (blocks, not
    trials -- a block-length histogram must count each block once, not
    once per trial it lasted)."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))

    ax = axes[0]
    bins_m = np.arange(marmoset_lengths.min() - 0.5, marmoset_lengths.max() + 1.5, 1)
    ax.hist(marmoset_lengths, bins=bins_m, color=MARMOSET_COLOR, alpha=0.75, edgecolor="white", linewidth=0.3)
    ax.axvline(marmoset_lengths.median(), color="black", linewidth=1.3, label=f"median={marmoset_lengths.median():.0f}")
    ax.axvline(marmoset_lengths.mean(), color="black", linewidth=1.1, linestyle="--",
              label=f"mean={marmoset_lengths.mean():.1f}")
    ax.set_title(f"Marmoset (n={len(marmoset_lengths)} blocks)", fontsize=FONTSIZE + 1)
    ax.set_xlabel("Block length (trials)", fontsize=FONTSIZE)
    ax.set_ylabel("Count", fontsize=FONTSIZE)
    ax.legend(fontsize=FONTSIZE - 2, frameon=False, loc="upper right")
    _clean(ax)

    ax = axes[1]
    log_bins = np.logspace(0, np.log10(mouse_lengths.max()), 30)
    ax.hist(mouse_lengths, bins=log_bins, color=MOUSE_COLOR, alpha=0.75, edgecolor="white", linewidth=0.3)
    ax.set_xscale("log")
    ax.axvline(mouse_lengths.median(), color="black", linewidth=1.3, label=f"median={mouse_lengths.median():.0f}")
    ax.axvline(mouse_lengths.mean(), color="black", linewidth=1.1, linestyle="--",
              label=f"mean={mouse_lengths.mean():.1f}")
    ax.set_title(f"Mouse (n={len(mouse_lengths)} blocks)", fontsize=FONTSIZE + 1)
    ax.set_xlabel("Block length (trials, log scale)", fontsize=FONTSIZE)
    ax.legend(fontsize=FONTSIZE - 2, frameon=False, loc="upper right")
    _clean(ax)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_accuracy_by_block_position(curve_m, curve_mo, out_path):
    """Two panels, different x-ranges (marmoset blocks essentially end by
    position ~20; mouse curve extends out to where at least `min_blocks`
    blocks still contribute -- see `lib.accuracy_by_block_position`).
    Mean accuracy +/- SEM per position bin."""
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2))

    ax = axes[0]
    ax.errorbar(curve_m["position"], curve_m["accuracy"], yerr=curve_m["sem"], color=MARMOSET_COLOR,
               marker="o", markersize=3.5, linewidth=1.3, capsize=2, elinewidth=0.8)
    ax.set_title("Marmoset", fontsize=FONTSIZE + 1)
    ax.set_xlabel("Trial position within block", fontsize=FONTSIZE)
    ax.set_ylabel("Accuracy: P(chose high-prob option)", fontsize=FONTSIZE)
    _clean(ax)

    ax = axes[1]
    ax.errorbar(curve_mo["position"], curve_mo["accuracy"], yerr=curve_mo["sem"], color=MOUSE_COLOR,
               marker="o", markersize=3, linewidth=1.1, capsize=1.5, elinewidth=0.6)
    ax.set_title("Mouse", fontsize=FONTSIZE + 1)
    ax.set_xlabel("Trial position within block", fontsize=FONTSIZE)
    _clean(ax)

    ylo = min(curve_m["accuracy"].min(), curve_mo["accuracy"].min()) - 0.05
    yhi = max(curve_m["accuracy"].max(), curve_mo["accuracy"].max()) + 0.05
    axes[0].set_ylim(ylo, yhi)
    axes[1].set_ylim(ylo, yhi)
    fig.suptitle("Accuracy vs. trial position within block (bins with < 20 contributing blocks dropped)",
                fontsize=FONTSIZE, y=1.03)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def mouse_like_vs_marmoset_like_points(bootstrap_per_id_path, id_col, label, color,
                                      x_state="Bias_Total", y_state="Directed Exploration"):
    """One row per animal/mouse: (x, y) = bootstrap mean 90-10->80-20
    delta for `x_state`/`y_state`, plus asymmetric error bars from that
    animal's own 95% CI. Reads an existing `bootstrap_per_id_*.csv`
    (from `age_statistics`-style `bootstrap_occupancy_delta`, or the
    matched-volatility cohort's own copy) -- does not recompute the
    bootstrap."""
    import pandas as pd
    d = pd.read_csv(bootstrap_per_id_path)
    piv = d.set_index([id_col, "state"])
    rows = []
    for ident in sorted(d[id_col].unique()):
        bx, xlo, xhi = piv.loc[(ident, x_state), ["boot_mean", "ci_lo", "ci_hi"]]
        by, ylo, yhi = piv.loc[(ident, y_state), ["boot_mean", "ci_lo", "ci_hi"]]
        rows.append(dict(id=ident, x=bx, xerr_lo=bx - xlo, xerr_hi=xhi - bx,
                         y=by, yerr_lo=by - ylo, yerr_hi=yhi - by, label=label, color=color))
    return pd.DataFrame(rows)


def plot_mouse_vs_marmoset_axis(arms_df, out_path, x_label="Δ Bias (pooled), 90-10 → 80-20",
                                y_label="Δ Directed Exploration, 90-10 → 80-20", connect_pairs=None,
                                step_markers=None):
    """`arms_df`: concatenated output of `mouse_like_vs_marmoset_like_points`
    across cohorts/steps. Unity line (y=x): points above reallocate more
    into exploration than bias (marmoset-like); points below reallocate
    more into bias (mouse-like).

    `connect_pairs`: optional list of (label_from, label_to) -- for each
    pair, draws a thin arrow from every id's point in `label_from` to its
    point in `label_to` (matched by `id`), so the SAME individual's shift
    across two different steps is visible in this one space, not just two
    unconnected point clouds. `step_markers`: optional {label: marker}
    override (default 'o' for every label) -- e.g. a later step can use
    '^' so it's visually distinct from the step it was connected from."""
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    lo = min(arms_df["x"].min(), arms_df["y"].min()) - 0.02
    hi = max(arms_df["x"].max(), arms_df["y"].max()) + 0.02
    ax.plot([lo, hi], [lo, hi], "--", color="gray", linewidth=1, zorder=0)
    ax.axhline(0, color="gray", linewidth=0.6, zorder=0)
    ax.axvline(0, color="gray", linewidth=0.6, zorder=0)

    for label_from, label_to in connect_pairs or []:
        g_from = arms_df[arms_df["label"] == label_from].set_index("id")
        g_to = arms_df[arms_df["label"] == label_to].set_index("id")
        for ident in g_from.index.intersection(g_to.index):
            ax.annotate("", xy=(g_to.loc[ident, "x"], g_to.loc[ident, "y"]),
                       xytext=(g_from.loc[ident, "x"], g_from.loc[ident, "y"]),
                       arrowprops=dict(arrowstyle="-|>", color=g_to.loc[ident, "color"], alpha=0.5, linewidth=0.9,
                                       shrinkA=4, shrinkB=4), zorder=1)

    step_markers = step_markers or {}
    for label, g in arms_df.groupby("label", sort=False):
        ax.errorbar(g["x"], g["y"], xerr=[g["xerr_lo"], g["xerr_hi"]], yerr=[g["yerr_lo"], g["yerr_hi"]],
                    fmt=step_markers.get(label, "o"), color=g["color"].iloc[0], label=label, markersize=6,
                    capsize=2, elinewidth=1, alpha=0.85)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(x_label, fontsize=FONTSIZE)
    ax.set_ylabel(y_label, fontsize=FONTSIZE)
    ax.set_aspect("equal")
    ax.legend(loc="upper left", frameon=False, fontsize=FONTSIZE - 1)
    ax.set_title("Mouse-like (below unity) vs. marmoset-like (above unity)", fontsize=FONTSIZE)
    _clean(ax)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_single_species_trajectory(occ_df, id_col, cond_col, conditions, panels, color, out_path,
                                   species_label="Mouse", n=None):
    """One panel per state in `panels`: each animal/mouse's occupancy
    across ALL of `conditions` (in the given order), as a colored line --
    for a species/arm with more than two conditions (e.g. mouse's
    90-10 -> 80-20 -> 70-30), where `plot_species_comparison_step`'s
    two-condition-only design doesn't show the full trajectory."""
    fig, axes = plt.subplots(1, len(panels), figsize=(3.1 * len(panels), 3.2), sharex=True)
    if len(panels) == 1:
        axes = [axes]
    x = list(range(len(conditions)))
    piv = occ_df.set_index([id_col, cond_col])
    ids = sorted({i for (i, c) in piv.index if all((i, cc) in piv.index for cc in conditions)})
    for ax, (col, label) in zip(axes, panels):
        for i in ids:
            y = [piv.loc[(i, c), col] for c in conditions]
            ax.plot(x, y, "-o", color=color, alpha=0.6, markersize=4, linewidth=1.0, zorder=2)
        mean_y = [occ_df.loc[occ_df[cond_col] == c, col].mean() for c in conditions]
        ax.plot(x, mean_y, "-o", color="black", markersize=5.5, linewidth=2.0, zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels(conditions, fontsize=FONTSIZE)
        ax.set_title(label, fontsize=FONTSIZE + 1)
        ax.set_xlim(-0.3, len(conditions) - 0.7)
        ax.tick_params(axis="y", labelsize=FONTSIZE - 1)
        _clean(ax)
    axes[0].set_ylabel("Occupancy proportion", fontsize=FONTSIZE)
    n_label = f" (n={n})" if n else f" (n={len(ids)})"
    fig.suptitle(f"{species_label}{n_label}: full trajectory {' → '.join(conditions)}",
                fontsize=FONTSIZE + 1, y=1.03)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_qdiff_dissociation(fit_results, out_path, title=None):
    """Fig 7 panel g's own plotting convention: binned means +/- SEM per
    state, with each state's own linear fit line overlaid."""
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    colors = {"Directed Exploration": "#2ca02c", "Random Exploration": "#7f7f7f"}
    for state, result in fit_results.items():
        if result is None:
            continue
        b = result["binned"]
        c = colors.get(state, "#333333")
        ax.errorbar(b["x_mean"], b["y_mean"], yerr=b["y_sem"], fmt="o", color=c, markersize=4, capsize=2,
                    elinewidth=0.8, label=f"{state} (slope={result['slope']:.3f}, p={result['p']:.3g})")
        xs = np.linspace(b["x_mean"].min(), b["x_mean"].max(), 20)
        ax.plot(xs, result["intercept"] + result["slope"] * xs, color=c, linewidth=1.4)
    ax.set_xlabel("|Q_right - Q_left|", fontsize=FONTSIZE)
    ax.set_ylabel("Violation rate (1 - P(chose higher Q))", fontsize=FONTSIZE)
    ax.legend(fontsize=FONTSIZE - 2, frameon=False, loc="best")
    if title:
        ax.set_title(title, fontsize=FONTSIZE)
    _clean(ax)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
