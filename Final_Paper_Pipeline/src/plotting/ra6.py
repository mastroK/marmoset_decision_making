"""RA6 -- age-effects analysis (new, not tied to a specific reviewer comment
ID). Visual grammar matches the rest of this project's reviewer-response
notebooks: per-animal-colored connecting lines (`add_animal_legend`,
`config["plotting"]["animal_colors"]`), canonical state colors
(`config["plotting"]["state_colors_v7"]`), `clean_axes`, small
(2.6-3.2 inch) panels, SVG output with real text (svg.fonttype set
globally by `style.apply_style`).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf

from .style import clean_axes, add_animal_legend

FONTSIZE = 8
GRID_FONT = 7


def _binned_means(g, metric, age_col, n_bins):
    g = g.sort_values(age_col)
    out = []
    for chunk in np.array_split(g, min(n_bins, max(len(g) // 5, 1))):
        if len(chunk):
            out.append((chunk[age_col].mean(), chunk[metric].mean(), chunk[metric].sem() if len(chunk) > 1 else 0.0))
    return np.array(out)


def _session_panel(ax, g, metric, color, age_col, n_bins, annotate=True, fit_kind="linear"):
    """One animal x one metric: faint session points (no connecting
    lines -- those encode session-to-session noise, not trend), OLS fit
    with 95% CI band, equal-count binned means +/- SEM, and an
    annotation. `fit_kind="linear"`: straight-line fit, annotated with
    r/p/n (as before). `fit_kind="quadratic"`: adds an age^2 term --
    curvature within THIS animal's own tested window, unconfounded by
    animal identity but limited to that window (see
    `age_statistics.per_animal_nonlinear_trends`) -- annotated with the
    quadratic coefficient's sign/p (the curvature test itself) and the
    AIC improvement over the linear fit."""
    g = g.dropna(subset=[metric, age_col]).sort_values(age_col)
    ax.scatter(g[age_col], g[metric], s=6, color=color, alpha=0.30, edgecolor="none", zorder=1)
    if len(g) < 3 or (fit_kind == "quadratic" and len(g) < 5):
        clean_axes(ax)
        return
    age_term = f"Q('{age_col}')"
    if fit_kind == "quadratic":
        quad_term = f"I({age_term} ** 2)"
        fit = smf.ols(f"Q('{metric}') ~ {age_term} + {quad_term}", data=g).fit()
        fit_lin = smf.ols(f"Q('{metric}') ~ {age_term}", data=g).fit()
    else:
        fit = smf.ols(f"Q('{metric}') ~ {age_term}", data=g).fit()
    xg = np.linspace(g[age_col].min(), g[age_col].max(), 50)
    pred = fit.get_prediction(pd.DataFrame({age_col: xg})).summary_frame(alpha=0.05)
    ax.fill_between(xg, pred["mean_ci_lower"], pred["mean_ci_upper"], color=color, alpha=0.18, linewidth=0, zorder=2)
    ax.plot(xg, pred["mean"], color=color, linewidth=1.6, zorder=3)
    b = _binned_means(g, metric, age_col, n_bins)
    ax.errorbar(b[:, 0], b[:, 1], yerr=b[:, 2], fmt="o", color="black", markerfacecolor=color, markersize=3.8,
                elinewidth=0.7, capsize=1.5, zorder=4)
    if annotate:
        if fit_kind == "quadratic":
            p = fit.pvalues[quad_term]
            ptxt = "p<0.001" if p < 0.001 else f"p={p:.3f}"
            dAIC = fit_lin.aic - fit.aic
            ax.text(0.03, 0.97, f"quad {ptxt}\nΔAIC={dAIC:+.1f}\nn={len(g)}", transform=ax.transAxes,
                    fontsize=GRID_FONT - 1, va="top", ha="left")
        else:
            r = np.sign(fit.params[age_term]) * np.sqrt(fit.rsquared)
            p = fit.pvalues[age_term]
            ptxt = "p<0.001" if p < 0.001 else f"p={p:.3f}"
            ax.text(0.03, 0.97, f"r={r:+.2f}\n{ptxt}\nn={len(g)}", transform=ax.transAxes, fontsize=GRID_FONT - 1,
                    va="top", ha="left")
    clean_axes(ax)


def plot_metric_grid_vs_age(session_df, metrics, animals, animal_colors, out_path, age_col="Age_Years",
                            animal_col="Animal_Name", n_bins=8, fit_kind="linear"):
    """Small multiples: rows = metrics (list of (column, short label)),
    columns = animals, each panel via `_session_panel`. Shared y per row
    with robust (1st-99th percentile) limits so a few outlier sessions
    don't flatten the bulk of the data. Each animal gets its own age
    range on x -- animals are NOT overlaid, which is what made the
    single-panel version unreadable. `fit_kind="quadratic"` reuses this
    same grid layout for the within-animal curvature figure."""
    fig, axes = plt.subplots(len(metrics), len(animals), figsize=(2.1 * len(animals), 1.75 * len(metrics)),
                             sharey="row", squeeze=False)
    for i, (metric, label) in enumerate(metrics):
        for j, animal in enumerate(animals):
            ax = axes[i, j]
            _session_panel(ax, session_df[session_df[animal_col] == animal], metric, animal_colors.get(animal, "#888"),
                           age_col, n_bins, fit_kind=fit_kind)
            if i == 0:
                ax.set_title(animal, fontsize=GRID_FONT + 1, color=animal_colors.get(animal, "#888"))
            if j == 0:
                ax.set_ylabel(label, fontsize=GRID_FONT)
            if i == len(metrics) - 1:
                ax.set_xlabel("Age (yr)", fontsize=GRID_FONT)
            ax.tick_params(labelsize=GRID_FONT - 1)
        vals = session_df[metric].dropna()
        if len(vals):
            lo, hi = np.percentile(vals, [1, 99])
            pad = 0.08 * (hi - lo) if hi > lo else 0.05
            axes[i, 0].set_ylim(lo - pad, hi + pad)
    plt.tight_layout(h_pad=0.4, w_pad=0.3)
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_forest_r(stats_df, metrics, animals, animal_colors, out_path, ncol=6):
    """Per metric (one panel), per animal (one row): unadjusted r with its
    95% Fisher CI (filled) and the condition-adjusted partial r (hollow,
    offset below). Zero line dotted. `stats_df` from
    `age_statistics.per_animal_age_trends`."""
    nrow = int(np.ceil(len(metrics) / ncol))
    fig, axes_grid = plt.subplots(nrow, ncol, figsize=(1.55 * ncol, 2.5 * nrow), sharey=True, squeeze=False)
    axes = axes_grid.ravel()
    for ax in axes[len(metrics):]:
        ax.axis("off")
    y = np.arange(len(animals))[::-1]
    for ax, (metric, label) in zip(axes, metrics):
        s = stats_df[stats_df["metric"] == metric].set_index("animal")
        for k, animal in enumerate(animals):
            if animal not in s.index:
                continue
            c = animal_colors.get(animal, "#888")
            ax.plot([s.loc[animal, "r_lo"], s.loc[animal, "r_hi"]], [y[k] + 0.12, y[k] + 0.12], color=c, linewidth=1.2)
            ax.plot(s.loc[animal, "r"], y[k] + 0.12, "o", color=c, markersize=4.5)
            if not np.isnan(s.loc[animal, "adj_partial_r"]):
                ax.plot(s.loc[animal, "adj_partial_r"], y[k] - 0.18, "o", markerfacecolor="white", markeredgecolor=c,
                        markersize=4.5, markeredgewidth=1.1)
        ax.axvline(0, color="black", linewidth=0.6, linestyle=":")
        ax.set_xlim(-0.8, 0.8)
        ax.set_title(label, fontsize=GRID_FONT - 0.5)
        ax.set_yticks(y)
        ax.set_yticklabels(animals, fontsize=GRID_FONT)
        ax.tick_params(axis="x", labelsize=GRID_FONT - 1)
        clean_axes(ax)
    for ax in axes_grid[-1]:
        ax.set_xlabel("r (age)", fontsize=GRID_FONT)
    fig.suptitle("filled = unadjusted r (95% CI);  hollow = partial r for age, controlling for prob_Condition",
                 fontsize=GRID_FONT, y=1.01)
    plt.tight_layout(w_pad=0.4, h_pad=0.8)
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_cross_animal_summary(stats_df, summary_df, animal_colors, out_path, value="r", p_col="p",
                              xlabel="per-animal r with age (dots), Fisher-mean (bar)"):
    """One row per metric (sorted by mean effect): each animal's r as a
    colored dot, the Fisher-z mean as a black bar, and the across-animal
    (animal = unit, n=5) p-value at right. Pass value='adj_partial_r',
    p_col='p_adj' for the condition-adjusted version."""
    mean_col = "mean_r" if value == "r" else "mean_adj_partial_r"
    order = summary_df.sort_values(mean_col)["metric"].tolist()
    labels = dict(zip(summary_df["metric"], summary_df["label"]))
    fig, ax = plt.subplots(figsize=(3.8, 0.29 * len(order) + 0.8))
    for i, metric in enumerate(order):
        s = stats_df[stats_df["metric"] == metric]
        for _, row in s.iterrows():
            if not np.isnan(row[value]):
                ax.plot(row[value], i, "o", color=animal_colors.get(row["animal"], "#888"), markersize=4, alpha=0.9)
        srow = summary_df.set_index("metric").loc[metric]
        ax.plot(srow[mean_col], i, "|", color="black", markersize=14, markeredgewidth=2)
        ax.text(0.83, i, f"p={srow[p_col]:.3f}", fontsize=GRID_FONT - 1, va="center")
    ax.axvline(0, color="black", linewidth=0.6, linestyle=":")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([labels[m] for m in order], fontsize=GRID_FONT)
    ax.set_xlim(-0.8, 1.0)
    ax.set_xlabel(xlabel, fontsize=GRID_FONT)
    ax.tick_params(axis="x", labelsize=GRID_FONT - 1)
    clean_axes(ax)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_epoch_means(epoch_df, metrics, animals, animal_colors, out_path, age_col="Age_Years",
                     animal_col="Animal_Name", ncol=3, min_sessions=5):
    """One panel per metric: each animal's EPOCH means (+/- 95% CI across
    that epoch's sessions) at the epoch's mean age, connected within
    animal -- connecting lines are legitimate here because epochs (not
    sessions) are the real repeated-measures units. Epochs with fewer
    than `min_sessions` sessions (excluded from the epoch-level
    regressions -- a lone session is a stray, not an epoch) are drawn as
    hollow markers and left out of the connecting line, so they stay
    visible without dominating the picture. `epoch_df` from
    `age_statistics.epoch_means`."""
    nrow = int(np.ceil(len(metrics) / ncol))
    fig, axes_grid = plt.subplots(nrow, ncol, figsize=(2.6 * ncol, 2.3 * nrow), squeeze=False)
    axes = axes_grid.ravel()
    for ax in axes[len(metrics):]:
        ax.axis("off")
    for ax, (metric, label) in zip(axes, metrics):
        for animal in animals:
            g = epoch_df[epoch_df[animal_col] == animal].sort_values(age_col)
            if g.empty:
                continue
            c = animal_colors.get(animal, "#888")
            full = g[g["n_sessions"] >= min_sessions]
            stray = g[g["n_sessions"] < min_sessions]
            ax.errorbar(full[age_col], full[metric], yerr=full[f"{metric}_ci"], color=c, marker="o", markersize=4.5,
                        linewidth=1.2, elinewidth=0.8, capsize=2, zorder=2)
            if len(stray):
                ax.plot(stray[age_col], stray[metric], "o", markerfacecolor="white", markeredgecolor=c, markersize=4.5,
                        markeredgewidth=1.1, linestyle="none", zorder=1)
        ax.set_title(label, fontsize=GRID_FONT + 0.5)
        ax.set_xlabel("Age (yr, epoch mean)", fontsize=GRID_FONT)
        ax.tick_params(labelsize=GRID_FONT - 1)
        clean_axes(ax)
    add_animal_legend(axes[0], animals, animal_colors, loc="best")
    fig.suptitle(f"epoch mean +/- 95% CI; hollow = epoch with < {min_sessions} sessions (excluded from the regressions)",
                 fontsize=GRID_FONT, y=1.01)
    plt.tight_layout(h_pad=0.6, w_pad=0.5)
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def _low_coverage_mask(age_grid, coverage_df, min_animals=2, animal_col="Animal_Name"):
    """For each point in `age_grid`, count how many animals' own
    [age_min, age_max] window contains it; return a boolean mask where
    that count is below `min_animals` -- the region any pooled curve is
    really extrapolating from a single animal (or none), not a
    cohort-supported pattern."""
    n_covering = np.zeros(len(age_grid), dtype=int)
    for _, row in coverage_df.iterrows():
        n_covering += (age_grid >= row["age_min"]) & (age_grid <= row["age_max"])
    return n_covering < min_animals


def plot_age_coverage(coverage_df, epoch_summary_df, animal_colors, out_path, animal_col="Animal_Name",
                      min_animals=2):
    """Swimlane: one horizontal bar per animal spanning its own tested
    age window (`coverage_df` from `age_effects.age_coverage_by_animal`),
    animals ordered by age_min so the cohort's staircase of windows is
    visible at a glance. Tick marks show each animal's individual testing
    EPOCH boundaries (`epoch_summary_df` from `age_effects.assign_epochs`)
    so within-animal gaps are visible too. The region covered by fewer
    than `min_animals` animals is shaded -- any pooled curve there is
    reporting what one animal (or none) did, not a cohort pattern; this
    is the same shading convention `plot_pooled_nonlinear_fit` uses."""
    order = coverage_df.sort_values("age_min")[animal_col].tolist()
    fig, ax = plt.subplots(figsize=(5.0, 0.45 * len(order) + 0.8))
    age_grid = np.linspace(coverage_df["age_min"].min(), coverage_df["age_max"].max(), 300)
    low = _low_coverage_mask(age_grid, coverage_df, min_animals=min_animals)
    ax.fill_between(age_grid, -0.5, len(order) - 0.5, where=low, color="#cccccc", alpha=0.4, step="mid", zorder=0)
    for i, animal in enumerate(order):
        row = coverage_df[coverage_df[animal_col] == animal].iloc[0]
        color = animal_colors.get(animal, "#888888")
        ax.plot([row["age_min"], row["age_max"]], [i, i], color=color, linewidth=5, solid_capstyle="round", zorder=2)
        if epoch_summary_df is not None and len(epoch_summary_df):
            eg = epoch_summary_df[epoch_summary_df[animal_col] == animal]
            for _, erow in eg.iterrows():
                ax.plot([erow["age_min"], erow["age_min"]], [i - 0.3, i + 0.3], color="black", linewidth=1.0, zorder=3)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order, fontsize=FONTSIZE)
    ax.set_xlabel("Age (yr)", fontsize=FONTSIZE)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_title(f"shaded = fewer than {min_animals} animals tested at that age; black ticks = epoch boundaries",
                 fontsize=GRID_FONT)
    clean_axes(ax)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_pooled_nonlinear_fit(session_df, metrics, coverage_df, curve_df, animal_colors, out_path,
                              age_col="Age_Years", animal_col="Animal_Name", ncol=3, min_animals=2):
    """One panel per metric: pooled session points (colored by animal --
    NOT adjusted for animal identity, matching `curve_df`'s descriptive
    pooled spline fit from `age_statistics.pooled_nonlinear_age_effects`)
    with the fitted curve + 95% CI, and the same low-coverage shading as
    `plot_age_coverage` so a viewer never reads a shape in a region only
    one animal contributed to as a cohort finding."""
    nrow = int(np.ceil(len(metrics) / ncol))
    fig, axes_grid = plt.subplots(nrow, ncol, figsize=(2.6 * ncol, 2.4 * nrow), squeeze=False)
    axes = axes_grid.ravel()
    for ax in axes[len(metrics):]:
        ax.axis("off")
    age_grid = np.linspace(session_df[age_col].min(), session_df[age_col].max(), 300)
    low = _low_coverage_mask(age_grid, coverage_df, min_animals=min_animals)
    for ax, (metric, label) in zip(axes, metrics):
        for animal, g in session_df.groupby(animal_col, observed=True):
            ax.scatter(g[age_col], g[metric], s=5, color=animal_colors.get(animal, "#888"), alpha=0.35,
                      edgecolor="none", zorder=1)
        c = curve_df[curve_df["metric"] == metric].sort_values(age_col)
        y0, y1 = ax.get_ylim()
        ax.fill_between(age_grid, y0, y1, where=low, color="#cccccc", alpha=0.35, step="mid", zorder=0)
        ax.set_ylim(y0, y1)
        ax.fill_between(c[age_col], c["ci_lo"], c["ci_hi"], color="black", alpha=0.15, linewidth=0, zorder=2)
        ax.plot(c[age_col], c["pred"], color="black", linewidth=1.6, zorder=3)
        ax.set_title(label, fontsize=GRID_FONT + 0.5)
        ax.set_xlabel("Age (yr)", fontsize=GRID_FONT)
        ax.tick_params(labelsize=GRID_FONT - 1)
        clean_axes(ax)
    add_animal_legend(axes[0], sorted(session_df[animal_col].unique()), animal_colors, loc="best")
    fig.suptitle(f"pooled, NOT animal-adjusted (descriptive only); shaded = fewer than {min_animals} animals at that age",
                 fontsize=GRID_FONT, y=1.02)
    plt.tight_layout(h_pad=0.6, w_pad=0.5)
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_param_by_age_bin(param_df, param, out_path, animal_colors, ylabel=None,
                           animal_col="Animal_Name", age_bin_col="Age_Bin", age_x_col="age_mean"):
    """Per-animal line across that animal's own age-tercile bins (plotted
    at each bin's REAL mean age, not a categorical 0/1/2 position), with
    the param's 95% CI as an error bar at each point. `param_df` must have
    `{param}`, `{param}_ci95_low`, `{param}_ci95_high`, `age_x_col`.

    The point estimate can fall outside its own bootstrap CI (a real
    fit-instability signal on small per-bin subsets, e.g. the point
    landing in a different local optimum than most bootstrap replicates
    -- not a plotting error) -- the error bar is clipped at 0 on the
    offending side rather than raising, since matplotlib rejects a
    negative `yerr`.
    """
    fig, ax = plt.subplots(figsize=(3.2, 2.8))
    for animal, g in param_df.groupby(animal_col, observed=True):
        g_sorted = g.sort_values(age_x_col)
        color = animal_colors.get(animal, "#888888")
        yerr = np.array([
            np.clip(g_sorted[param] - g_sorted[f"{param}_ci95_low"], 0, None),
            np.clip(g_sorted[f"{param}_ci95_high"] - g_sorted[param], 0, None),
        ])
        ax.errorbar(g_sorted[age_x_col], g_sorted[param], yerr=yerr, color=color,
                    marker="o", markersize=3.5, linewidth=1.2, capsize=2, elinewidth=0.8, zorder=2)
    add_animal_legend(ax, sorted(param_df[animal_col].unique()), animal_colors, loc="best")

    ax.set_xlabel("Age (years, tercile mean)", fontsize=FONTSIZE)
    ax.set_ylabel(ylabel or param, fontsize=FONTSIZE)
    clean_axes(ax)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_state_occupancy_by_age_bin(occ_df, states, out_path, state_colors, animal_colors,
                                     animal_col="Animal_Name", state_col="Behavioral_State",
                                     age_x_col="age_mean"):
    """Small multiples: one subplot per state in `states`, each showing
    every animal's occupancy-proportion trajectory across its own
    age-tercile bins (plotted at real tercile-mean age). Point color =
    state color (consistency with the rest of the project's state-colored
    panels); line color = animal (this panel's own age trend).
    """
    n = len(states)
    fig, axes = plt.subplots(1, n, figsize=(2.6 * n, 2.8), sharey=True)
    if n == 1:
        axes = [axes]
    for ax, state in zip(axes, states):
        sub = occ_df[occ_df[state_col] == state]
        for animal, g in sub.groupby(animal_col, observed=True):
            g_sorted = g.sort_values(age_x_col)
            color = animal_colors.get(animal, "#888888")
            ax.plot(g_sorted[age_x_col], g_sorted["Proportion"], color=color, linewidth=1.2, zorder=1)
            ax.scatter(g_sorted[age_x_col], g_sorted["Proportion"], color=state_colors.get(state, "#888888"),
                       s=22, zorder=2, edgecolor="black", linewidth=0.4)
        ax.set_title(state, fontsize=FONTSIZE)
        ax.set_xlabel("Age (yr)", fontsize=FONTSIZE)
        clean_axes(ax)
    axes[0].set_ylabel("Occupancy proportion", fontsize=FONTSIZE)
    add_animal_legend(axes[-1], sorted(occ_df[animal_col].unique()), animal_colors, loc="best")

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_episode_length_by_age_bin(summary_df, state, out_path, animal_colors,
                                    animal_col="Animal_Name", age_x_col="age_mean",
                                    length_col="median"):
    """Per-animal median episode length (for one `state`) across that
    animal's own age-tercile bins, at real tercile-mean age.
    """
    fig, ax = plt.subplots(figsize=(3.2, 2.8))
    sub = summary_df[summary_df["state"] == state]
    for animal, g in sub.groupby(animal_col, observed=True):
        g_sorted = g.sort_values(age_x_col)
        color = animal_colors.get(animal, "#888888")
        ax.plot(g_sorted[age_x_col], g_sorted[length_col], color=color, marker="o", markersize=3.5,
                linewidth=1.2, zorder=2)
    add_animal_legend(ax, sorted(sub[animal_col].unique()), animal_colors, loc="best")

    ax.set_xlabel("Age (years, tercile mean)", fontsize=FONTSIZE)
    ax.set_ylabel(f"{state}\nmedian episode length (trials)", fontsize=FONTSIZE)
    clean_axes(ax)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_pca_scree(explained_variance_ratio, out_path, title=None):
    """Scree plot: per-PC explained variance ratio (bars) + cumulative
    (line), for one PCA run (pooled or demeaned -- caller distinguishes
    via `title`)."""
    fig, ax = plt.subplots(figsize=(3.2, 2.6))
    n = len(explained_variance_ratio)
    x = np.arange(1, n + 1)
    ax.bar(x, explained_variance_ratio, color="#888888", zorder=1)
    ax2 = ax.twinx()
    ax2.plot(x, np.cumsum(explained_variance_ratio), color="black", marker="o", markersize=3, linewidth=1.2, zorder=2)
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("cumulative", fontsize=FONTSIZE)
    ax.set_xticks(x)
    ax.set_xlabel("PC", fontsize=FONTSIZE)
    ax.set_ylabel("explained variance ratio", fontsize=FONTSIZE)
    if title:
        ax.set_title(title, fontsize=FONTSIZE)
    clean_axes(ax)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


LIFE_STAGE_COLORS = {"Adolescent": "#e67e22", "Adult": "#34495e"}


def plot_metric_cdf_by_life_stage(session_df, animals, metrics, out_path, bin_col="Life_Stage",
                                   life_stage_colors=None):
    """Grid: one row per animal, one column per metric -- CDF (not a
    mean+/-SEM point) of that animal's own Adolescent vs. Adult session
    values, since several of these metrics (e.g. Median_ITI_sec) are
    skewed enough that a single point misrepresents the comparison (same
    reasoning as RA7's ITI-by-state CDF)."""
    colors = life_stage_colors or LIFE_STAGE_COLORS
    fig, axes = plt.subplots(len(animals), len(metrics), figsize=(2.0 * len(metrics), 2.0 * len(animals)),
                             squeeze=False)
    for i, animal in enumerate(animals):
        d_animal = session_df[session_df["Animal_Name"] == animal]
        for j, (metric, label) in enumerate(metrics):
            ax = axes[i, j]
            for stage in ["Adolescent", "Adult"]:
                values = d_animal.loc[d_animal[bin_col] == stage, metric].dropna().values
                if len(values) == 0:
                    continue
                x = np.sort(values)
                y = np.arange(1, len(x) + 1) / len(x)
                ax.step(x, y, where="post", color=colors[stage], linewidth=1.2, label=stage)
            if i == 0:
                ax.set_title(label, fontsize=GRID_FONT)
            if j == 0:
                ax.set_ylabel(f"{animal}\ncum. fraction", fontsize=GRID_FONT)
            ax.set_ylim(0, 1.02)
            ax.tick_params(labelsize=GRID_FONT - 1)
            clean_axes(ax)
    axes[0, -1].legend(fontsize=GRID_FONT, frameon=False, loc="center left", bbox_to_anchor=(1.05, 0.5))
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_pca_loadings(loadings, pc, out_path, top_n=None):
    """Horizontal bar chart of one PC's loadings, ranked by |loading| --
    "which features are driving this axis." `top_n` restricts to the
    top-|loading| features (None = all)."""
    vals = loadings[pc].sort_values(key=lambda s: s.abs(), ascending=True)
    if top_n:
        vals = vals.iloc[-top_n:]
    fig, ax = plt.subplots(figsize=(3.6, 0.28 * len(vals) + 1.0))
    colors = ["#c0392b" if v < 0 else "#2980b9" for v in vals]
    ax.barh(vals.index, vals.values, color=colors)
    ax.axvline(0, color="black", linewidth=0.6)
    ax.set_xlabel(f"{pc} loading", fontsize=FONTSIZE)
    ax.tick_params(axis="y", labelsize=FONTSIZE - 1)
    clean_axes(ax)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
