"""Step 4 figure: marmoset | this cohort | Beron mice, three columns,
absolute occupancy at each contingency the arm ran. Self-contained to
this directory; pulls marmoset/Beron values from the existing
RA6_9010_vs_8020 CSVs (read-only) rather than recomputing them."""

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["svg.fonttype"] = "none"  # real, editable <text> in every SVG, not glyph outlines
import matplotlib.pyplot as plt
import numpy as np

FONTSIZE = 9


def _clean(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_three_arm_comparison(arms, rows, out_path):
    """`arms`: list of dicts, one per column --
        {label, occ_df, id_col, cond_col, conditions (ordered list),
         color, block_length_median}
    `rows`: list of (state_col, row_label) -- one row per state category.
    Each panel: one line per animal/mouse across that arm's own ordered
    conditions, plus the group mean overlaid in black."""
    n_cols, n_rows = len(arms), len(rows)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.6 * n_cols, 2.6 * n_rows), squeeze=False)

    for j, arm in enumerate(arms):
        conds = arm["conditions"]
        x = np.arange(len(conds))
        piv = arm["occ_df"].set_index([arm["id_col"], arm["cond_col"]])
        ids = sorted(arm["occ_df"][arm["id_col"]].unique())
        for i, (state_col, row_label) in enumerate(rows):
            ax = axes[i, j]
            values = []
            for ident in ids:
                y = [piv.loc[(ident, c), state_col] if (ident, c) in piv.index else np.nan for c in conds]
                ax.plot(x, y, "-o", color=arm["color"], alpha=0.35, markersize=3, linewidth=0.9, zorder=1)
                values.append(y)
            mean_y = np.nanmean(np.array(values, dtype=float), axis=0)
            ax.plot(x, mean_y, "-o", color="black", markersize=4.5, linewidth=1.8, zorder=2)
            ax.set_xticks(x)
            ax.set_xticklabels(conds, fontsize=FONTSIZE - 1)
            if i == 0:
                ax.set_title(f"{arm['label']}\n(block length median={arm['block_length_median']:.0f})",
                            fontsize=FONTSIZE, color=arm["color"])
            if j == 0:
                ax.set_ylabel(row_label, fontsize=FONTSIZE)
            ax.tick_params(axis="y", labelsize=FONTSIZE - 1)
            _clean(ax)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
