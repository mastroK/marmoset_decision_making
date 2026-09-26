"""Figures for the synthetic bias-identifiability study. Self-contained;
writes only into this analysis's own figures/ directory. Every "change"
plot shows the deltas themselves (per-seed or per-mouse), never a
before/after slope."""

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["svg.fonttype"] = "none"  # real, editable <text> in every SVG
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FONTSIZE = 9
NULL_COLOR = "#7f7f7f"
BIAS_COLOR = "#d62728"
LR_COLOR = "#1f77b4"
REAL_COLOR = "#2ca02c"
STEP_LABEL = "80-20 → 90-10"
STATE_SHORT = {"Exploitation": "Exploit.", "Directed Exploration": "Directed\nExpl.",
               "Random Exploration": "Random\nExpl.", "Left Bias": "Left\nBias", "Right Bias": "Right\nBias",
               "Bias_Total": "Bias\nTotal"}


def _clean(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _save(fig, out_path):
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.savefig(out_path.replace(".svg", ".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)


def plot_power_curve(summary, readouts, out_path, mde=None, power_target=0.8, step_label=STEP_LABEL):
    """Power (fraction of seeds with p<0.05) vs. injected bias delta, one
    line per readout. The value at delta=0 is the false-positive rate under
    the environment-only null. `mde`: {readout: minimum detectable delta}."""
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for readout, label, color in readouts:
        s = summary[summary["readout"] == readout].sort_values("delta")
        ax.plot(s["delta"], s["power_ttest"], "-o", color=color, markersize=4.5, linewidth=1.5, label=f"{label} (t-test)")
        ax.plot(s["delta"], s["power_wilcoxon"], "--s", color=color, markersize=3.5, linewidth=1.0, alpha=0.7,
                label=f"{label} (Wilcoxon)")
        if mde and readout in mde and np.isfinite(mde[readout]):
            ax.axvline(mde[readout], color=color, linestyle=":", linewidth=0.9, alpha=0.7)
            ax.text(mde[readout], 0.05, f"MDE={mde[readout]:.2f}", color=color, fontsize=FONTSIZE - 2, rotation=90,
                    va="bottom", ha="right")
    ax.axhline(power_target, color="black", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.axhline(0.05, color="black", linestyle=":", linewidth=0.7, alpha=0.5)
    ax.text(ax.get_xlim()[1], 0.05, " α=0.05", fontsize=FONTSIZE - 2, va="center", ha="left")
    ax.set_xlabel("Injected bias intercept δ at the switch (logit units)", fontsize=FONTSIZE)
    ax.set_ylabel("Power: fraction of seeds with p < 0.05", fontsize=FONTSIZE)
    ax.set_ylim(-0.02, 1.05)
    ax.set_title(f"Detecting an introduced bias, {step_label}\n(δ=0 is the fixed-strategy null: its power is the false-positive rate)",
                 fontsize=FONTSIZE)
    ax.legend(fontsize=FONTSIZE - 2, frameon=False, loc="center right")
    _clean(ax)
    _save(fig, out_path)


def plot_shift_by_delta(sweep_per_seed, readout, out_path, y_label, real_shift=None, color=BIAS_COLOR, seed=0,
                        title=None):
    """The change itself: per-seed cohort-mean shift for `readout`, one
    x-position per delta (jittered dots), mean +/- SD bar. delta=0 (grey) is
    the null. Optional horizontal line(s) at the real observed shift."""
    rng = np.random.default_rng(seed)
    g = sweep_per_seed[sweep_per_seed["readout"] == readout]
    deltas = sorted(g["delta"].unique())
    fig, ax = plt.subplots(figsize=(1.0 * len(deltas) + 1.6, 3.6))
    x = np.arange(len(deltas))
    for xi, d in zip(x, deltas):
        vals = g.loc[g["delta"] == d, "mean_delta"].to_numpy()
        c = NULL_COLOR if d == 0 else color
        ax.bar(xi, vals.mean(), width=0.6, color=c, alpha=0.25, edgecolor=c, linewidth=1.2, zorder=2)
        ax.errorbar(xi, vals.mean(), yerr=vals.std(ddof=1) if len(vals) > 1 else 0, color=c, capsize=3,
                    elinewidth=1.2, zorder=3)
        ax.scatter(xi + rng.normal(0, 0.07, len(vals)), vals, s=7, color=c, alpha=0.35, linewidths=0, zorder=4)
    ax.axhline(0, color="black", linewidth=0.8, zorder=1)
    if real_shift is not None:
        ax.axhline(real_shift, color=REAL_COLOR, linestyle="--", linewidth=1.2, zorder=5)
        ax.axhline(-real_shift, color=REAL_COLOR, linestyle=":", linewidth=1.0, alpha=0.7, zorder=5)
        ax.text(len(deltas) - 0.5, real_shift, f" real mice {real_shift:+.3f}", color=REAL_COLOR, fontsize=FONTSIZE - 2,
                va="center", ha="left")
    ax.set_xticks(x)
    ax.set_xticklabels([("null\nδ=0" if d == 0 else f"δ={d:g}") for d in deltas], fontsize=FONTSIZE - 1)
    ax.set_ylabel(y_label, fontsize=FONTSIZE)
    ax.set_title(title or f"{readout}: cohort-mean shift, {STEP_LABEL} (one dot per seed)", fontsize=FONTSIZE)
    ax.tick_params(axis="y", labelsize=FONTSIZE - 1)
    _clean(ax)
    _save(fig, out_path)


def plot_recovered_theta(summary, param_names, out_path):
    """Mean recovered parameter change (90-10 minus 80-20) vs. injected
    delta, all LR parameters. The intercept should track the identity line;
    every other weight should stay flat at zero."""
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    deltas = np.array(sorted(summary["delta"].unique()))
    ax.plot(deltas, deltas, color="black", linestyle="--", linewidth=0.9, alpha=0.6, label="identity (Δbias = δ)")
    cmap = plt.get_cmap("tab20")
    for i, p in enumerate(param_names):
        s = summary[summary["readout"] == f"lr:{p}"].sort_values("delta")
        if s.empty:
            continue
        is_bias = p == "bias"
        ax.errorbar(s["delta"], s["mean_of_mean_delta"], yerr=s["sd_of_mean_delta"],
                    fmt="-o" if is_bias else "-", color=LR_COLOR if is_bias else cmap(i % 20),
                    linewidth=2.0 if is_bias else 0.9, markersize=4 if is_bias else 0, capsize=2 if is_bias else 0,
                    alpha=1.0 if is_bias else 0.7, label=p if is_bias else None)
    ax.plot([], [], color="gray", linewidth=0.9, label="all other weights (b_k, c_k)")
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_xlabel("Injected bias intercept δ (logit units)", fontsize=FONTSIZE)
    ax.set_ylabel("Recovered parameter change, 90-10 − 80-20\n(mean ± SD across seeds)", fontsize=FONTSIZE)
    ax.set_title("Refitted logistic regression: only the intercept should move", fontsize=FONTSIZE)
    ax.legend(fontsize=FONTSIZE - 2, frameon=False, loc="upper left")
    _clean(ax)
    _save(fig, out_path)


def plot_calibration(calib, metrics, labels, out_path):
    """Real vs. null-agent 80-20 behavior per mouse, one panel per metric:
    x = real, y = null-agent mean across seeds (error bar = SD), unity line."""
    fig, axes = plt.subplots(1, len(metrics), figsize=(2.6 * len(metrics), 2.8))
    for ax, m, lab in zip(np.atleast_1d(axes), metrics, labels):
        xr, yn, ys = calib[f"{m}_real"], calib[f"{m}_null_mean"], calib[f"{m}_null_sd"]
        lo, hi = min(xr.min(), yn.min()), max(xr.max(), yn.max())
        pad = 0.08 * (hi - lo if hi > lo else 1)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "--", color="gray", linewidth=0.8)
        ax.errorbar(xr, yn, yerr=ys, fmt="o", color=NULL_COLOR, markersize=5, capsize=2, elinewidth=0.9)
        for _, r in calib.iterrows():
            ax.text(r[f"{m}_real"], r[f"{m}_null_mean"], f" {r['Mouse']}", fontsize=FONTSIZE - 3, va="center")
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_title(lab, fontsize=FONTSIZE)
        ax.set_xlabel("real mouse, 80-20", fontsize=FONTSIZE - 1)
        ax.tick_params(labelsize=FONTSIZE - 2)
        _clean(ax)
    np.atleast_1d(axes)[0].set_ylabel("null LR agent, same schedules", fontsize=FONTSIZE - 1)
    fig.suptitle("Calibration: does the fixed-θ agent reproduce real 80-20 behavior?", fontsize=FONTSIZE, y=1.04)
    _save(fig, out_path)


def plot_null_artifact_by_threshold_set(artifact, real_step, states, out_path, seed=0, panel_col="threshold_set",
                                        panel_title="threshold set: {}", step_label=STEP_LABEL, real_label="real mice",
                                        suptitle="Environment-only artifact: occupancy shift with strategy held FIXED",
                                        sharey=True):
    """One panel per value of `panel_col` (threshold sets by default; species
    when the two species' nulls are stacked into one frame): the null
    agent's from->to shift per state (one dot per seed, bar = mean) with the
    REAL animals' observed shift as a diamond. Anything non-zero here is
    produced by the classifier reacting to the schedule change with strategy
    held fixed."""
    rng = np.random.default_rng(seed)
    panels = list(artifact[panel_col].unique())
    fig, axes = plt.subplots(1, len(panels), figsize=(3.3 * len(panels), 3.6), sharey=sharey)
    x = np.arange(len(states))
    for ax, key in zip(np.atleast_1d(axes), panels):
        a = artifact[artifact[panel_col] == key]
        r = real_step[real_step[panel_col] == key].set_index("state")["mean_delta"]
        for xi, s in zip(x, states):
            vals = a.loc[a["state"] == s, "mean_delta"].to_numpy()
            ax.bar(xi, vals.mean(), width=0.6, color=NULL_COLOR, alpha=0.3, edgecolor=NULL_COLOR, linewidth=1.1, zorder=2)
            ax.scatter(xi + rng.normal(0, 0.07, len(vals)), vals, s=9, color=NULL_COLOR, alpha=0.6, linewidths=0, zorder=3)
            ax.scatter([xi], [r.get(s, np.nan)], marker="D", s=40, color=REAL_COLOR, edgecolor="black", linewidth=0.5,
                       zorder=5, label=real_label if xi == 0 else None)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([STATE_SHORT.get(s, s) for s in states], fontsize=FONTSIZE - 2)
        ax.set_title(panel_title.format(key), fontsize=FONTSIZE)
        _clean(ax)
    np.atleast_1d(axes)[0].set_ylabel(f"Δ occupancy, {step_label}\n(null agent: grey dots = seeds)", fontsize=FONTSIZE)
    np.atleast_1d(axes)[0].legend(fontsize=FONTSIZE - 2, frameon=False, loc="best")
    fig.suptitle(suptitle, fontsize=FONTSIZE, y=1.04)
    _save(fig, out_path)


def plot_cohort_whatif(summaries, readout, out_path, power_target=0.8):
    """Power curves for one readout across alternative cohort specs.
    `summaries`: list of (label, summary_df, color)."""
    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    for label, summary, color in summaries:
        s = summary[summary["readout"] == readout].sort_values("delta")
        ax.plot(s["delta"], s["power_ttest"], "-o", color=color, markersize=4, linewidth=1.4, label=label)
    ax.axhline(power_target, color="black", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.axhline(0.05, color="black", linestyle=":", linewidth=0.7, alpha=0.5)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("Injected bias intercept δ (logit units)", fontsize=FONTSIZE)
    ax.set_ylabel("Power (t-test, p < 0.05)", fontsize=FONTSIZE)
    ax.set_title(f"{readout}: power by cohort size", fontsize=FONTSIZE)
    ax.legend(fontsize=FONTSIZE - 2, frameon=False)
    _clean(ax)
    _save(fig, out_path)


def plot_reward_kernels(species_thetas, out_path, conditions=("90-10", "80-20"), k_lags=5):
    """Fitted history-LR kernels per animal: reward-history weights b_k
    (row 1) and choice-history weights c_k (row 2) vs. trials back, one
    thin line per animal per condition (first condition grey, second in
    the species color), bold = mean across animals. Last column plots the
    CHANGE itself (second minus first condition) per animal, both species
    overlaid. `species_thetas`: list of dict(label, theta_long, id_col,
    cond_col, color); theta_long is lib.fit_theta_by_id_condition's output."""
    lags = np.arange(1, k_lags + 1)
    n_sp = len(species_thetas)
    fig, axes = plt.subplots(2, n_sp + 1, figsize=(3.3 * (n_sp + 1), 5.8), sharex=True)
    kernels = [("rc_lag", "Reward-history weight $b_k$\n(follow the side rewarded k trials ago)"),
               ("c_lag", "Choice-history weight $c_k$\n(repeat the side chosen k trials ago)")]
    c0, c1 = conditions

    def _piv(spt):
        return spt["theta_long"].pivot_table(index=[spt["id_col"], spt["cond_col"]], columns="param", values="value")

    for row, (prefix, ylabel) in enumerate(kernels):
        cols = [f"{prefix}{k}" for k in lags]
        ylo, yhi = np.inf, -np.inf
        for col, spt in enumerate(species_thetas):
            ax = axes[row, col]
            piv = _piv(spt)
            for cond in conditions:
                color = "#555555" if cond == c0 else spt["color"]
                W = piv.xs(cond, level=spt["cond_col"])[cols].to_numpy()
                for w in W:
                    ax.plot(lags, w, "-o", color=color, alpha=0.35, linewidth=1.0, markersize=3)
                ax.plot(lags, W.mean(0), "-o", color=color, linewidth=2.4, markersize=6, zorder=5,
                        label=f"{cond} (mean of {len(W)})")
                ylo, yhi = min(ylo, W.min()), max(yhi, W.max())
            ax.axhline(0, color="black", linewidth=0.6)
            if row == 0:
                ax.set_title(spt["label"], fontsize=FONTSIZE + 1)
            if col == 0:
                ax.set_ylabel(ylabel, fontsize=FONTSIZE)
            ax.legend(fontsize=FONTSIZE - 2, frameon=False, loc="upper right")
            ax.tick_params(labelsize=FONTSIZE - 1)
            _clean(ax)
        pad = 0.06 * (yhi - ylo)
        for col in range(n_sp):
            axes[row, col].set_ylim(ylo - pad, yhi + pad)

        ax = axes[row, -1]
        for spt in species_thetas:
            piv = _piv(spt)
            a, b = piv.xs(c0, level=spt["cond_col"]), piv.xs(c1, level=spt["cond_col"])
            ids = a.index.intersection(b.index)
            D = (b.loc[ids, cols] - a.loc[ids, cols]).to_numpy()
            for d in D:
                ax.plot(lags, d, "-o", color=spt["color"], alpha=0.35, linewidth=1.0, markersize=3)
            ax.plot(lags, D.mean(0), "-o", color=spt["color"], linewidth=2.4, markersize=6, zorder=5,
                    label=f"{spt['label']} mean")
        ax.axhline(0, color="black", linewidth=0.8)
        if row == 0:
            ax.set_title(f"Change per animal: {c1} − {c0}", fontsize=FONTSIZE + 1)
        ax.legend(fontsize=FONTSIZE - 2, frameon=False, loc="best")
        ax.tick_params(labelsize=FONTSIZE - 1)
        _clean(ax)

    for ax in axes[-1]:
        ax.set_xlabel("Trials back (k)", fontsize=FONTSIZE)
        ax.set_xticks(lags)
    fig.suptitle("Fitted choice-history kernels (Beron-style logistic regression, 5 lags): "
                 "thin = one animal, bold = mean", fontsize=FONTSIZE + 1, y=1.01)
    _save(fig, out_path)


def plot_param_deltas(groups, params, out_path, step_label=STEP_LABEL, seed=0, title=None):
    """The change itself, per animal, for every LR parameter: one
    x-position per parameter, one jittered dot per animal (colored by
    group), group mean +/- SEM as a marker with error bar. `groups`: list of
    (label, delta_df, color) where delta_df has one row per animal and one
    column per parameter (lib.lr_step's delta output)."""
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(figsize=(0.75 * len(params) + 2.2, 3.8))
    x = np.arange(len(params))
    n_g = len(groups)
    offsets = np.linspace(-0.18, 0.18, n_g) if n_g > 1 else [0.0]
    for (label, d, color), off in zip(groups, offsets):
        for xi, p in zip(x, params):
            vals = d[p].to_numpy(dtype=float)
            ax.scatter(xi + off + rng.normal(0, 0.035, len(vals)), vals, s=16, color=color, alpha=0.55, linewidths=0, zorder=3)
            sem = vals.std(ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else 0.0
            ax.errorbar(xi + off, vals.mean(), yerr=sem, fmt="D", color=color, markersize=6, capsize=3, elinewidth=1.3,
                        markeredgecolor="black", markeredgewidth=0.5, zorder=5, label=label if xi == 0 else None)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([p.replace("rc_lag", "b").replace("c_lag", "c").replace("bias", "bias\n(side)") for p in params],
                       fontsize=FONTSIZE - 1)
    ax.set_ylabel(f"Δ fitted weight, {step_label}\n(dot = animal; diamond = mean ± SEM)", fontsize=FONTSIZE)
    ax.set_title(title or "Change in fitted choice-model parameters per animal", fontsize=FONTSIZE)
    ax.legend(fontsize=FONTSIZE - 2, frameon=False, loc="best")
    ax.tick_params(axis="y", labelsize=FONTSIZE - 1)
    _clean(ax)
    _save(fig, out_path)


def plot_residuals_by_species(h1_table, states, out_path, step_label="90-10 → 80-20", threshold_set="marmoset"):
    """Real-minus-null occupancy residual per state, both species side by
    side (bar = residual, text = z relative to the null's seed-to-seed SD).
    A residual near zero means the real animals did what a fixed policy
    would; this is the species comparison AFTER each species' own null."""
    t = h1_table[h1_table["threshold_set"] == threshold_set]
    species = list(t["species"].unique())
    colors = {"Marmoset": "#1f77b4", "Mouse": "#d62728"}
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    x = np.arange(len(states))
    w = 0.36
    for i, spn in enumerate(species):
        g = t[t["species"] == spn].set_index("state").reindex(states)
        off = (i - (len(species) - 1) / 2) * w
        ax.bar(x + off, g["real_minus_null"], width=w, color=colors.get(spn, f"C{i}"), alpha=0.8, label=spn,
               yerr=g["null_sd"], capsize=2, error_kw=dict(elinewidth=0.9))
        for xi, (s, row) in zip(x, g.iterrows()):
            ax.text(xi + off, row["real_minus_null"] + (0.003 if row["real_minus_null"] >= 0 else -0.003),
                    f"z={row['z']:+.0f}", ha="center", va="bottom" if row["real_minus_null"] >= 0 else "top",
                    fontsize=FONTSIZE - 3, color="dimgray")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([STATE_SHORT.get(s, s) for s in states], fontsize=FONTSIZE - 2)
    ax.set_ylabel(f"Real − fixed-strategy null, {step_label}\n(Δ occupancy; error bar = null SD)", fontsize=FONTSIZE)
    ax.set_title("What remains after each species' own null", fontsize=FONTSIZE)
    ax.legend(fontsize=FONTSIZE - 2, frameon=False)
    _clean(ax)
    _save(fig, out_path)


MEASURE_LABELS = {
    "policy_entropy_bits": "Policy entropy\n(bits)", "lr_loglik_per_trial": "LR log-lik\nper trial",
    "q_violation_rate": "P(chose\nlower-Q)", "q_violation_lowgap": "P(lower-Q)\nlow-gap tercile", "q_violation_highgap": "P(lower-Q)\nhigh-gap tercile",
    "q_directedness": "Directedness\n(low \u2212 high gap)", "q_violation_gap_corr": "corr(violate,\n|\u0394Q|)",
    "win_shift": "Win-shift", "lose_stay": "Lose-stay", "switch_rate": "Switch rate",
    "alpha_refit": "\u03b1 (refit)", "beta_refit": "\u03b2 (refit)", "kappa_refit": "\u03ba (refit)",
}


def plot_exploration_real_vs_null(panels, measures, out_path, step_label="90-10 → 80-20", seed=0):
    """One panel per species: for each exploration measure, the frozen-policy
    null's cohort-mean change (grey dots = seeds, grey bar = mean) and the
    REAL cohort-mean change (green diamond) with the per-animal real changes
    (small green dots). `panels`: list of (label, null_step_df, real_delta_df,
    id_col). Each measure gets its own y-scale (a per-measure inset would hide
    the comparison), so values are plotted as z-scores relative to the null
    SD -- the residual in null-SD units is the quantity of interest."""
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(1, len(panels), figsize=(0.95 * len(measures) + 1.5, 3.9) if len(panels) == 1
                             else (0.75 * len(measures) * len(panels) + 2, 3.9), sharey=True)
    axes = np.atleast_1d(axes)
    x = np.arange(len(measures))
    for ax, (label, null_step, real_delta, id_col) in zip(axes, panels):
        for xi, mcol in zip(x, measures):
            nd = null_step.loc[null_step["measure"] == mcol, "mean_delta"].dropna().to_numpy()
            if len(nd) < 2 or mcol not in real_delta:
                continue
            mu, sd = nd.mean(), nd.std(ddof=1)
            if sd == 0:
                continue
            zn = (nd - mu) / sd
            ax.scatter(xi + rng.normal(0, 0.07, len(zn)), zn, s=7, color=NULL_COLOR, alpha=0.4, linewidths=0, zorder=2)
            ra = (real_delta[mcol].to_numpy(float) - mu) / sd
            ax.scatter(xi + rng.normal(0, 0.05, len(ra)), ra, s=14, color=REAL_COLOR, alpha=0.6, linewidths=0, zorder=3)
            ax.scatter([xi], [ra.mean()], marker="D", s=55, color=REAL_COLOR, edgecolor="black", linewidth=0.6, zorder=5)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.axhspan(-2, 2, color=NULL_COLOR, alpha=0.08, zorder=0)
        ax.set_xticks(x)
        ax.set_xticklabels([MEASURE_LABELS.get(m, m) for m in measures], fontsize=FONTSIZE - 2.5)
        ax.set_title(label, fontsize=FONTSIZE + 1)
        _clean(ax)
    axes[0].set_ylabel(f"Change {step_label}, in null-SD units\n(grey = frozen policy; green = real: dots animals, diamond cohort)",
                       fontsize=FONTSIZE - 1)
    fig.suptitle("Exploration measured against the animal's own policy/values: what a fixed policy predicts vs. what the animals did",
                 fontsize=FONTSIZE, y=1.03)
    _save(fig, out_path)


def plot_exploration_levels(levels, measures, out_path, conditions=("90-10", "80-20")):
    """Baseline levels per species and condition (real data): one panel per
    measure, x = species, one dot per animal per condition (grey = first
    condition, colored = second), bold marker = mean."""
    fig, axes = plt.subplots(1, len(measures), figsize=(2.3 * len(measures) + 0.5, 3.2))
    for ax, mcol in zip(np.atleast_1d(axes), measures):
        for si, (label, df, id_col, cond_col, color) in enumerate(levels):
            for ci, cond in enumerate(conditions):
                vals = df.loc[df[cond_col] == cond, mcol].to_numpy(float)
                xx = si + (ci - 0.5) * 0.3
                c = "#555555" if ci == 0 else color
                ax.scatter(np.full(len(vals), xx) + np.random.default_rng(si).normal(0, 0.03, len(vals)), vals, s=14, color=c, alpha=0.6, linewidths=0)
                ax.scatter([xx], [np.nanmean(vals)], marker="_", s=300, color=c, linewidths=2.5, zorder=5)
        ax.set_xticks(range(len(levels)))
        ax.set_xticklabels([l[0] for l in levels], fontsize=FONTSIZE - 1)
        ax.set_title(MEASURE_LABELS.get(mcol, mcol).replace("\n", " "), fontsize=FONTSIZE)
        ax.tick_params(axis="y", labelsize=FONTSIZE - 2)
        _clean(ax)
    fig.suptitle(f"Baseline levels: grey = {conditions[0]}, colored = {conditions[1]}; dash = mean", fontsize=FONTSIZE, y=1.04)
    _save(fig, out_path)
