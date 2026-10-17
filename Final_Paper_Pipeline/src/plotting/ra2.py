"""Reviewer-response addition (RA2_validation_statistics.ipynb, R2-Maj1,
R2-2, R2-8, R1-C2). PAPER-candidate panels: cross-validated ARI, k-selection
curves, PCA loadings, RF confusion matrix. LETTER-ONLY: control-clustering
ARI comparison.
"""

import numpy as np
import matplotlib.pyplot as plt

from .style import clean_axes

COL_KMEANS = "#4878CF"
COL_HMM = "#D65F5F"
FONTSIZE = 8


def plot_cross_validated_ari(kmeans_summary, hmm_summary, out_path, per_fold=None, original_single_split=None):
    """PAPER candidate. K-Means vs. HMM cross-validated ARI, mean +/- 95%
    CI across the 5 folds (bar), each fold's own ARI overlaid as a
    jittered dot so the actual spread is visible (not just the CI), and --
    when `original_single_split` is given -- a dashed reference tick for
    the manuscript's original single-split ARI (Fig6.json's
    `kmeans.ari_test` / `hmm.ari_test_3state`), so the CV estimate's
    consistency with the original number is visual, not just textual.
    `per_fold` is `cross_validated_ari.per_fold` from the manifest (list
    of dicts with `kmeans_ari_test`/`hmm_ari_test`); omit either optional
    arg to fall back to the plain bar+CI.
    """
    fig, ax = plt.subplots(figsize=(2.4, 2.6))
    x = np.array([0, 1])
    means = [kmeans_summary["mean"], hmm_summary["mean"]]
    los = [kmeans_summary["mean"] - kmeans_summary["ci95_low"], hmm_summary["mean"] - hmm_summary["ci95_low"]]
    his = [kmeans_summary["ci95_high"] - kmeans_summary["mean"], hmm_summary["ci95_high"] - hmm_summary["mean"]]
    colors = [COL_KMEANS, COL_HMM]
    ax.bar(x, means, color=colors, width=0.6, edgecolor="black", linewidth=0.6, alpha=0.55, zorder=1)
    ax.errorbar(x, means, yerr=[los, his], fmt="none", ecolor="black", elinewidth=1.2, capsize=3, zorder=3)

    if per_fold:
        rng = np.random.default_rng(0)
        for xi, key in zip(x, ("kmeans_ari_test", "hmm_ari_test")):
            vals = [row[key] for row in per_fold]
            jitter = rng.uniform(-0.12, 0.12, size=len(vals))
            ax.scatter(xi + jitter, vals, color="black", s=14, zorder=4, edgecolor="white", linewidth=0.4)

    if original_single_split:
        for xi, key in zip(x, ("kmeans", "hmm")):
            val = original_single_split.get(key)
            if val is not None:
                ax.plot([xi - 0.3, xi + 0.3], [val, val], color="black", linewidth=1.2, linestyle="--", zorder=5)
        ax.plot([], [], color="black", linewidth=1.2, linestyle="--", label="original single-split (Fig 6)")
        ax.legend(fontsize=6, frameon=False, loc="lower center")

    ax.set_xticks(x)
    ax.set_xticklabels(["K-Means\n(K=4)", "HMM\n(K=3)"], fontsize=FONTSIZE)
    ax.set_ylabel("ARI (5-fold CV: bar+CI, dots;\noriginal single-split: dashed)", fontsize=FONTSIZE - 0.5)
    ax.set_ylim(0, 1.0)
    clean_axes(ax)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_k_selection(k_selection_table, k_used, out_path, per_fold=None,
                      silhouette_optimal_k_per_fold=None, bic_optimal_k_per_fold=None):
    """PAPER candidate. Silhouette and BIC vs. k, with the actually-used k
    marked. When `per_fold` is given (a list of dicts with
    `kmeans_silhouette_by_k`/`kmeans_bic_by_k`, same length/order as
    `k_selection_table`), each fold's own curve is drawn as a thin grey
    line behind the bold mean-across-folds curve -- this is what actually
    shows BIC saturating at the tested range's edge rather than turning
    over: every fold's own curve keeps decreasing to the right edge, not
    just the mean. `silhouette_optimal_k_per_fold`/`bic_optimal_k_per_fold`
    (from the manifest) are marked as a small dot on each fold's own curve
    at that fold's own chosen k, so fold-to-fold disagreement (e.g.
    silhouette preferring k=3 in one fold) is visible directly rather than
    only reported as a list of numbers.
    """
    ks = [row["k"] for row in k_selection_table]
    sil = [row["mean_silhouette"] for row in k_selection_table]
    bic = [row["mean_bic"] for row in k_selection_table]

    fig, axes = plt.subplots(1, 2, figsize=(4.6, 2.4))

    if per_fold:
        for fold_idx, row in enumerate(per_fold):
            axes[0].plot(ks, row["kmeans_silhouette_by_k"], color="#AAAAAA", linewidth=0.7, zorder=1)
            axes[1].plot(ks, row["kmeans_bic_by_k"], color="#AAAAAA", linewidth=0.7, zorder=1)
            if silhouette_optimal_k_per_fold is not None:
                best_k = silhouette_optimal_k_per_fold[fold_idx]
                axes[0].scatter([best_k], [row["kmeans_silhouette_by_k"][ks.index(best_k)]],
                                 color=COL_KMEANS, s=14, zorder=3, edgecolor="black", linewidth=0.3)
            if bic_optimal_k_per_fold is not None:
                best_k = bic_optimal_k_per_fold[fold_idx]
                axes[1].scatter([best_k], [row["kmeans_bic_by_k"][ks.index(best_k)]],
                                 color=COL_HMM, s=14, zorder=3, edgecolor="black", linewidth=0.3)

    axes[0].plot(ks, sil, "o-", color=COL_KMEANS, markersize=4, linewidth=1.6, zorder=2)
    axes[0].axvline(k_used, color="black", linewidth=0.8, linestyle=":")
    axes[0].set_xlabel("k", fontsize=FONTSIZE)
    axes[0].set_ylabel("silhouette\n(mean bold; folds grey; dot = fold optimum)", fontsize=FONTSIZE - 1.5)
    clean_axes(axes[0])

    axes[1].plot(ks, bic, "o-", color=COL_HMM, markersize=4, linewidth=1.6, zorder=2)
    axes[1].axvline(k_used, color="black", linewidth=0.8, linestyle=":")
    axes[1].set_xlabel("k", fontsize=FONTSIZE)
    axes[1].set_ylabel("BIC\n(mean bold; folds grey; dot = fold optimum)", fontsize=FONTSIZE - 1.5)
    clean_axes(axes[1])

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_pca_loadings(loadings_df, out_path):
    """PAPER candidate. Feature x component loading heatmap (answers R2-8)."""
    fig, ax = plt.subplots(figsize=(3.2, 2.8))
    mat = loadings_df.values
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(mat.shape[1]))
    ax.set_xticklabels(loadings_df.columns, fontsize=FONTSIZE)
    ax.set_yticks(range(mat.shape[0]))
    ax.set_yticklabels(loadings_df.index, fontsize=FONTSIZE)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=6,
                     color="white" if abs(mat[i, j]) > 0.5 else "black")
    fig.colorbar(im, ax=ax, shrink=0.8, label="loading")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_rf_per_class_metrics(per_class_df, out_path, state_colors):
    """PAPER candidate. Precision/recall/F1 per class (mean +/- 95% CI
    across folds), one panel per metric, bars colored by the canonical
    v3-target state palette (`config["plotting"]["state_colors"]`) -- n
    (support, summed across folds) annotated above each bar in the recall
    panel so class imbalance sits next to the metric it most affects.
    """
    states = list(per_class_df["state"])
    colors = [state_colors.get(s, "#888888") for s in states]
    x = np.arange(len(states))

    fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.6), sharey=True)
    for ax, metric, title in (
        (axes[0], "precision", "precision"),
        (axes[1], "recall", "recall"),
        (axes[2], "f1", "F1"),
    ):
        means = per_class_df[f"{metric}_mean"].values
        los = means - per_class_df[f"{metric}_ci95_low"].values
        his = per_class_df[f"{metric}_ci95_high"].values - means
        ax.bar(x, means, color=colors, edgecolor="black", linewidth=0.6, width=0.6)
        ax.errorbar(x, means, yerr=[los, his], fmt="none", ecolor="black", elinewidth=1.0, capsize=3)
        if metric == "recall":
            for xi, n in zip(x, per_class_df["n_trials_total"]):
                ax.annotate(f"n={n:,}", (xi, 1.0), ha="center", fontsize=5.5)
        ax.set_xticks(x)
        ax.set_xticklabels(states, rotation=45, ha="right", fontsize=FONTSIZE - 1)
        ax.set_title(title, fontsize=FONTSIZE)
        ax.set_ylim(0, 1.08)
        clean_axes(ax)
    axes[0].set_ylabel("mean ± 95% CI\nacross folds", fontsize=FONTSIZE)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_cluster_stability_by_k(stability_summary_df, k_used, out_path):
    """PAPER candidate. Mean pairwise ARI (bootstrap cluster-stability)
    vs. k, with 95% CI band -- the fourth independent line on k, alongside
    silhouette/CV-ARI/RF. `k_used` (4) marked with a dotted vertical line."""
    ks = stability_summary_df["k"].values
    means = stability_summary_df["mean_pairwise_ari"].values
    los = stability_summary_df["ci95_low"].values
    his = stability_summary_df["ci95_high"].values

    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ax.plot(ks, means, "o-", color=COL_KMEANS, markersize=5, zorder=2)
    ax.fill_between(ks, los, his, color=COL_KMEANS, alpha=0.2, zorder=1)
    ax.axvline(k_used, color="black", linewidth=0.6, linestyle=":", alpha=0.6)
    ax.set_xticks(ks)
    ax.set_xlabel("k", fontsize=FONTSIZE)
    ax.set_ylabel("mean pairwise ARI\n(bootstrap stability, 95% CI)", fontsize=FONTSIZE)
    ax.set_ylim(0, 1.05)
    clean_axes(ax)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_k3_crosstab(crosstab, out_path):
    """PAPER candidate. True-state (Behavioral_State_v3) x K-Means-at-k=3
    cluster-id heatmap (row-normalized) -- the comparison artifact
    supporting k=4 as a recovery criterion: at k=3, Left Bias and Right
    Bias each remain their own pure cluster, while Exploration fails to
    form a distinct cluster and disperses across all three."""
    row_sums = crosstab.values.sum(axis=1, keepdims=True)
    norm = crosstab.values / row_sums

    fig, ax = plt.subplots(figsize=(3.0, 2.8))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(crosstab.columns)))
    ax.set_xticklabels([f"cluster {c}" for c in crosstab.columns], rotation=45, ha="right", fontsize=FONTSIZE - 1)
    ax.set_yticks(range(len(crosstab.index)))
    ax.set_yticklabels(crosstab.index, fontsize=FONTSIZE - 1)
    ax.set_xlabel("K-Means cluster (k=3)", fontsize=FONTSIZE)
    ax.set_ylabel("true (Behavioral_State_v3)", fontsize=FONTSIZE)
    for i in range(norm.shape[0]):
        for j in range(norm.shape[1]):
            ax.text(j, i, f"{int(crosstab.values[i, j])}\n({norm[i, j]:.2f})", ha="center", va="center", fontsize=5.5,
                     color="white" if norm[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, shrink=0.8, label="row-normalized")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_rf_confusion_matrix(cm_df, out_path):
    """PAPER candidate. Row-normalized (recall-view) RF confusion matrix,
    summed across the 5 folds."""
    row_sums = cm_df.values.sum(axis=1, keepdims=True)
    norm = cm_df.values / row_sums

    fig, ax = plt.subplots(figsize=(3.2, 2.8))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cm_df.columns)))
    ax.set_xticklabels(cm_df.columns, rotation=45, ha="right", fontsize=FONTSIZE - 1)
    ax.set_yticks(range(len(cm_df.index)))
    ax.set_yticklabels(cm_df.index, fontsize=FONTSIZE - 1)
    ax.set_xlabel("RF-predicted", fontsize=FONTSIZE)
    ax.set_ylabel("true (Behavioral_State_v3)", fontsize=FONTSIZE)
    for i in range(norm.shape[0]):
        for j in range(norm.shape[1]):
            ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=6,
                     color="white" if norm[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, shrink=0.8, label="row-normalized (recall)")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_control_clustering_comparison(base_summary, control_summary, out_path):
    """LETTER-ONLY. Base 4-feature vs. control (+WSLS/violation) K-Means
    ARI, mean +/- 95% CI across the same 5 folds."""
    fig, ax = plt.subplots(figsize=(2.0, 2.6))
    x = np.array([0, 1])
    means = [base_summary["mean"], control_summary["mean"]]
    los = [base_summary["mean"] - base_summary["ci95_low"], control_summary["mean"] - control_summary["ci95_low"]]
    his = [base_summary["ci95_high"] - base_summary["mean"], control_summary["ci95_high"] - control_summary["mean"]]
    ax.bar(x, means, color=[COL_KMEANS, "#888888"], width=0.6, edgecolor="black", linewidth=0.6)
    ax.errorbar(x, means, yerr=[los, his], fmt="none", ecolor="black", elinewidth=1.2, capsize=3)
    ax.set_xticks(x)
    ax.set_xticklabels(["4 features\n(base)", "+ WSLS/\nviolation"], fontsize=FONTSIZE)
    ax.set_ylabel("K-Means ARI\n(mean ± 95% CI, 5 folds)", fontsize=FONTSIZE)
    ax.set_ylim(0, 1.0)
    clean_axes(ax)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
