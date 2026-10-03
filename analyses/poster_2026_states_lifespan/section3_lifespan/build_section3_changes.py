#!/usr/bin/env python3
"""Section 3 (mouse lifespan) -- within-state / rigidity / bias changes with age: S3_05..S3_08.

Builds on the caches written by build_section3_states.py (Part 3a):
  cache/trials_classified_marmoset_thresholds.parquet   per-trial states (marmoset thresholds) + age_wk, sex
  cache/block_summary_marmoset.csv                      one row per (Mouse, retrain) block

Figures (section3_lifespan/figures/):
  S3_05_within_state_iti_vs_age.svg     mean ITI inside Exploitation / inside exploration states per block vs age
  S3_06_side_bias_vs_age.svg            Left+Right Bias occupancy and mean |choice deviation| per block vs age
  S3_07_choice_rigidity_vs_age.svg      win-stay, lose-switch (and sticky-Q kappa if the fits finish) per block vs age
  S3_08_first_exposure_lifespan.svg     per-mouse first-exposure measures vs age, derived from the trial cache (or --cross-sectional CSV)

Sticky Q-learning kappa (stage 'kappa'): run_pipeline.fit_sticky_model (the manuscript's 3-parameter
alpha/beta/kappa model, L-BFGS-B) fit per (Mouse, retrain) block on that block's 80-20 trials in
chronological order, N_RESTARTS restarts (default 3, the pipeline uses 10), in parallel, under a
wall-clock budget.  Results -> cache/sticky_fits_by_block.csv, timing -> cache/sticky_fits_log.json.
If the budget is exceeded S3_07 is shipped with two panels and kappa is listed in not_built.

Usage:
  python3 build_section3_changes.py --stage kappa   [--n-restarts 3] [--budget-min 20] [--n-jobs 8]
  python3 build_section3_changes.py --stage figures [--block-summary CSV] [--trials PARQUET]
                                                    [--cross-sectional CSV]
  python3 build_section3_changes.py                 (= kappa then figures)
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import ScalarFormatter  # noqa: E402

POSTER = Path("/Users/kevinmastro/Documents/Github/marmoset_decision_making/analyses/poster_2026_states_lifespan")
sys.path.insert(0, str(POSTER))
import poster_style as ps  # noqa: E402

CSC = Path("/Users/kevinmastro/Documents/Github/marmoset_decision_making/cross_species_comparison")
sys.path.insert(0, str(CSC))
import run_pipeline as rp  # noqa: E402  (fit_sticky_model, qlearn_sticky_nll)

THY = Path("/Users/kevinmastro/Documents/Github/thyroid_aging_behavior")
SEC = POSTER / "section3_lifespan"
FIG = SEC / "figures"
CACHE = SEC / "cache"

DEFAULT_BLOCKS = CACHE / "block_summary_marmoset.csv"
DEFAULT_TRIALS = CACHE / "trials_classified_marmoset_thresholds.parquet"
DEFAULT_CROSS = THY / "results/05_hochbaum_t3_comparison/per_animal_measures.csv"
AGE_TRENDS = THY / "results/05_hochbaum_t3_comparison/age_trends.csv"
MANIFEST = SEC / "manifest_changes.json"


def kappa_paths(suffix: str = "") -> tuple[Path, Path]:
    """Headline fits have no suffix; a sensitivity run (e.g. --fits-suffix _10restarts) gets its own files."""
    return CACHE / f"sticky_fits_by_block{suffix}.csv", CACHE / f"sticky_fits_log{suffix}.json"


KAPPA_CSV, KAPPA_LOG = kappa_paths()
SENS_SUFFIX = "_10restarts"

STATES_5 = ps.STATES_5
EXPLORE_STATES = ["Directed Exploration", "Random Exploration"]
SEX_LABEL = {"M": "Male", "F": "Female"}
AGE_XLIM = (0, 140)
AGE_XTICKS = [0, 40, 80, 120]

# Response-timing exclusions (S3_05).  The session-level rule is the bandit repo's
# (mastro_mouse_bandit_analysis/src/.../data.py: flag_anomalous_timing_sessions,
# DEFAULT_MAX_SESSION_MEDIAN_ITI = 3.0 s); the trial-level cap is the spec's.
ITI_MAX_S = 60.0
SESSION_MAX_MEDIAN_ITI_S = 3.0

# RA6_9010_vs_8020/lib.py: QLEARN_BOUNDS / BOUND_TOL (bounds = run_pipeline.fit_sticky_model's)
QLEARN_BOUNDS = dict(alpha=(1e-4, 1 - 1e-4), beta=(1e-3, 50.0), kappa=(-10.0, 10.0))
BOUND_TOL = 1e-3

LOG: dict = {}


def log(key, value):
    LOG[key] = value
    print(f"  [{key}] {value}")


# ============================================================================
# Loading
# ============================================================================

def load_blocks(path: Path) -> pd.DataFrame:
    bs = pd.read_csv(path, parse_dates=["date_first", "date_last"])
    log("blocks_total", int(len(bs)))
    log("blocks_include_in_means", int(bs["include_in_means"].sum()))
    return bs


def load_trials(path: Path, columns=None) -> pd.DataFrame:
    return pd.read_parquet(path, columns=columns)


def choose_age_bins(bs: pd.DataFrame, candidate_edges=(0, 30, 50, 70, 90, 110, np.inf), min_blocks=4):
    """Same rule as build_section3_states.choose_age_bins: merge the last bins until every sex has
    >= min_blocks blocks in every bin (gives <30, 30-50, 50-70, 70-90, >=90 wk on this cohort)."""
    edges = list(candidate_edges)
    while len(edges) > 2:
        cut = pd.cut(bs["age_wk_mean"], edges)
        counts = bs.groupby(["sex", cut], observed=False).size().unstack(0)
        if (counts.fillna(0) >= min_blocks).all().all():
            break
        edges.pop(-2)
    labels = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        if lo == 0:
            labels.append(f"<{hi:g}")
        elif np.isinf(hi):
            labels.append(f"≥{lo:g}")
        else:
            labels.append(f"{lo:g}–{hi:g}")
    return edges, labels


def prepare_blocks(bs: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    bsm = bs[bs["include_in_means"]].copy()
    edges, labels = choose_age_bins(bsm)
    bsm["bin"] = pd.cut(bsm["age_wk_mean"], edges, labels=labels)
    return bsm, labels


# ============================================================================
# Shared plotting pieces (S3_03 style at poster scale)
# ============================================================================

def finish(fig, name: str) -> Path:
    path = ps.save(fig, FIG / f"{name}.svg")
    ps.assert_text_is_text(path)
    plt.close(fig)
    print(f"  saved {path}")
    return path


def age_panel(ax, bsm: pd.DataFrame, col: str, scale: float = 1.0, title: str = "", ylabel: str = "",
              ymin_zero: bool = False):
    """Thin per-mouse lines across retrain blocks (sex colors) + age-bin mean +/- SEM per sex."""
    d = bsm.dropna(subset=[col])
    for (_, sx), b in d.groupby(["Mouse", "sex"]):
        b = b.sort_values("age_wk_mean")
        ax.plot(b["age_wk_mean"], scale * b[col], color=ps.SEX_COLORS[sx], lw=1.2, alpha=0.35, marker="o",
                ms=3.5, zorder=2)
    for k, sx in enumerate(["M", "F"]):
        g = d[d.sex == sx].groupby("bin", observed=False)
        xm = g["age_wk_mean"].mean()
        ym = scale * g[col].mean()
        ye = scale * g[col].sem()
        ax.errorbar(xm + (k - 0.5) * 2.0, ym, yerr=ye, color=ps.SEX_COLORS[sx], lw=ps.LW_LINE, marker="o",
                    ms=9, capsize=4, zorder=5, markeredgecolor="white", markeredgewidth=1)
    if title:
        ax.set_title(title, pad=6)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.set_xlim(*AGE_XLIM)
    ax.set_xticks(AGE_XTICKS)
    ax.set_xlabel("Age (weeks)")
    if ymin_zero:
        ax.set_ylim(bottom=0)
    ax.margins(y=0.08)


def sex_block_legend(fig, bsm: pd.DataFrame, y=1.0, ncol=3):
    n_mice = bsm.groupby("sex")["Mouse"].nunique().to_dict()
    n_blocks = bsm.groupby("sex").size().to_dict()
    # labels kept short so the 3-column legend stays inside the 12-in figure width (tight bbox would otherwise grow)
    handles = [Line2D([], [], color=ps.SEX_COLORS[sx], lw=1.2, alpha=0.6, marker="o", ms=4,
                      label=f"{SEX_LABEL[sx]}: {n_mice.get(sx, 0)} mice, {n_blocks.get(sx, 0)} blocks")
               for sx in ["M", "F"]]
    # grey, not ps.DARK: DARK (#2c3e50) is the male color, so a dark handle would read as a second male entry
    handles.append(Line2D([], [], color=ps.GREY, lw=ps.LW_LINE, marker="o", ms=9, markeredgecolor="white",
                          label="age-bin mean ± SEM"))
    fig.legend(handles=handles, loc="upper center", ncol=ncol, bbox_to_anchor=(0.5, y), handlelength=1.5,
               columnspacing=1.2, handletextpad=0.5)
    return n_mice, n_blocks


def svg_size_in(path: Path) -> str:
    """Actual saved size (tight bbox) from the SVG header, in inches -- what the author will place on the poster."""
    import re
    head = Path(path).read_text(errors="ignore")[:2000]
    w = re.search(r'width="([\d.]+)pt"', head)
    h = re.search(r'height="([\d.]+)pt"', head)
    if not (w and h):
        return "unknown"
    return f"{float(w.group(1)) / 72:.1f} x {float(h.group(1)) / 72:.1f}"


def spearman_by_sex(bsm: pd.DataFrame, col: str, x: str = "age_wk_mean") -> dict:
    out = {}
    for sx in ["M", "F"]:
        b = bsm[bsm.sex == sx].dropna(subset=[col, x])
        rho, p = stats.spearmanr(b[x], b[col])
        out[sx] = {"rho": round(float(rho), 3), "p": float(p), "n": int(len(b))}
    return out


def spearman_line(label: str, sp: dict, unit: str = "blocks") -> str:
    m, f = sp["M"], sp["F"]
    return (f"Spearman {label} vs age: males rho={m['rho']:+.3f} p={m['p']:.3g} (n={m['n']} {unit}); "
            f"females rho={f['rho']:+.3f} p={f['p']:.3g} (n={f['n']} {unit}) -- descriptive, uncorrected")


BLOCK_CAVEATS = [
    "Spearman values are descriptive and uncorrected; retrain blocks from the same mouse are not independent and "
    "age is confounded with task exposure (retrain number) and with cohort/sex (KM cohort = males only).",
    "37-animal local subset (bandit_trials_subset.parquet) of the 95-mouse longitudinal cohort; the full "
    "ALL_merged_df.csv on /Volumes/Neurobio was offline (the Part 3a builder takes --data to rebuild the caches on it).",
    "Age bins and the block set (254 (mouse, retrain) blocks with >= 5 sessions; marmoset thresholds) are those of S3_03.",
]


# ============================================================================
# S3_05 -- within-state response timing vs age
# ============================================================================

def within_state_iti(tr: pd.DataFrame) -> pd.DataFrame:
    sess_med = tr.groupby("Session ID")["0_ITI"].median()
    bad_sessions = set(sess_med[sess_med > SESSION_MAX_MEDIAN_ITI_S].index)
    long_iti = tr["0_ITI"] > ITI_MAX_S
    log("s3_05_sessions_excluded_median_iti_gt3s", int(len(bad_sessions)))
    log("s3_05_sessions_total", int(len(sess_med)))
    log("s3_05_trials_excluded_iti_gt60s", int(long_iti.sum()))
    log("s3_05_trials_excluded_iti_gt60s_frac", round(float(long_iti.mean()), 5))
    d = tr[~tr["Session ID"].isin(bad_sessions) & ~long_iti].copy()
    log("s3_05_trials_kept", int(len(d)))
    d["grp"] = np.select([d["Behavioral_State"] == "Exploitation", d["Behavioral_State"].isin(EXPLORE_STATES)],
                         ["Exploitation", "Exploration"], default=None)
    d = d[d["grp"].notna()]
    agg = d.groupby(["Mouse", "retrain", "grp"])["0_ITI"].agg(["mean", "count"]).unstack("grp")
    agg.columns = [f"{stat}_{grp}" for stat, grp in agg.columns]
    return agg.reset_index().rename(columns={"mean_Exploitation": "iti_Exploitation", "mean_Exploration": "iti_Exploration",
                                             "count_Exploitation": "n_iti_Exploitation", "count_Exploration": "n_iti_Exploration"})


def fig_s3_05(bsm: pd.DataFrame, tr: pd.DataFrame, labels: list) -> dict:
    iti = within_state_iti(tr)
    b = bsm.merge(iti, on=["Mouse", "retrain"], how="left", suffixes=("_cache", ""))
    cols = {"iti_Exploitation": "Exploitation", "iti_Exploration": "Exploration (Directed + Random)"}

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True)
    for ax, (col, title) in zip(axes, cols.items()):
        age_panel(ax, b, col, title=title, ymin_zero=True)
    axes[0].set_ylabel("Mean ITI (s)")
    n_mice, n_blocks = sex_block_legend(fig, b)
    fig.tight_layout(rect=[0, 0, 1, 0.90], w_pad=2.0)
    path = finish(fig, "S3_05_within_state_iti_vs_age")

    key = [f"blocks plotted: {len(b)} ({n_blocks} by sex), {sum(n_mice.values())} mice (block_summary_marmoset.csv)",
           f"exclusions (trial cache): {LOG['s3_05_trials_excluded_iti_gt60s']} ITIs > {ITI_MAX_S:g} s "
           f"({100 * LOG['s3_05_trials_excluded_iti_gt60s_frac']:.2f} % of trials) and "
           f"{LOG['s3_05_sessions_excluded_median_iti_gt3s']} of {LOG['s3_05_sessions_total']} sessions with median ITI > "
           f"{SESSION_MAX_MEDIAN_ITI_S:g} s; {LOG['s3_05_trials_kept']} trials kept before the state split"]
    for col, title in cols.items():
        key.append(spearman_line(f"mean ITI in {title}", spearman_by_sex(b, col)))
    gm = b.groupby("sex")[list(cols)].mean().round(3)
    key.append(f"mean within-state ITI (s) across blocks by sex: {gm.to_dict(orient='index')}")
    ratio = (b["iti_Exploration"] / b["iti_Exploitation"])
    key.append(f"exploration / exploitation ITI ratio per block: median {ratio.median():.2f} "
               f"(IQR {ratio.quantile(.25):.2f}-{ratio.quantile(.75):.2f}); blocks with ratio > 1: {int((ratio > 1).sum())} of {len(b)}")
    # how much the exclusions move the numbers relative to Part 3a's unfiltered cache means
    for col, cache_col in {"iti_Exploitation": "iti_mean_Exploitation", "iti_Exploration": "iti_mean_Exploration"}.items():
        diff = b[col] - b[cache_col]
        rho = stats.spearmanr(b[col], b[cache_col])[0]
        key.append(f"{col} plotted (with exclusions) minus cache {cache_col} (no exclusions): median {diff.median():+.3f} s, "
                   f"range {diff.min():+.3f} to {diff.max():+.3f} s; Spearman between the two = {rho:.3f} (block_summary_marmoset.csv)")
    return {
        "id": "S3_05", "file": str(path), "title": "Within-state response timing vs age", "size_in": svg_size_in(path),
        "description": (f"Mean inter-trial interval (0_ITI, s) of trials classified as Exploitation (left) and as Directed + Random "
                        f"Exploration (right), per (mouse, retrain block) vs mean age of the block; shared y. Thin lines = one mouse "
                        f"across its blocks (sex colors); heavy points = mean +/- SEM per sex within age bins {labels} wk "
                        f"(x = mean block age in bin, sexes offset +/-1 wk). Rule: ITIs > {ITI_MAX_S:g} s dropped and sessions with "
                        f"median ITI > {SESSION_MAX_MEDIAN_ITI_S:g} s dropped before averaging. n = {len(b)} blocks, {sum(n_mice.values())} mice."),
        "data_sources": [str(DEFAULT_TRIALS), str(DEFAULT_BLOCKS)],
        "key_numbers": key,
        "caveats": [
            "The session-level rule (median ITI > 3 s) is the bandit repo's flag_anomalous_timing_sessions "
            "(mastro_mouse_bandit_analysis data.py, DEFAULT_MAX_SESSION_MEDIAN_ITI = 3.0); that repo deliberately does NOT drop "
            f"single long ITIs, so the {ITI_MAX_S:g}-s trial cap here follows the poster spec, not the bandit repo (it removes "
            f"{100 * LOG['s3_05_trials_excluded_iti_gt60s_frac']:.2f} % of trials).",
            "0_ITI is the ITI column attached to each trial row ('{n}_ITI for n in 0-3: current trial (0) and lagged trials', "
            "bandit-repo README column notes, which are marked 'inferred'); whether it is measured before or after that trial's "
            "response was not verified here. ITI is not a classifier input. Means (not medians) are shown so the right-skewed "
            "ITI tail still counts; the cache's iti_mean_* columns (no exclusions) differ slightly (see key_numbers).",
            "Direction agrees with the bandit repo's own analyses: NB10 (males, session-median ITI averaged per block, "
            "MIN_SESSIONS = 10) shows a smooth decline from ~1.8 s at ~18 wk to ~1.4 s at ~130 wk, and NB09 found age keeps its "
            "correlation with ITI after partialling out exposure index (Spearman -0.53 raw -> -0.47 partial) while exposure does "
            "not. Values here are higher because they are per-trial means (right-skewed), not session medians.",
            "The bandit repo's own within-state analysis (mastro_mouse_bandit_analysis NB08 Part A2 / NB14) reports exploration "
            "trials ~1.7x slower than exploitation trials in males; the ratio here is computed on the pooled-sex block set.",
        ] + BLOCK_CAVEATS,
    }


# ============================================================================
# S3_06 -- side bias vs age
# ============================================================================

def fig_s3_06(bsm: pd.DataFrame, labels: list) -> dict:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    age_panel(axes[0], bsm, "Bias_Total", scale=100, title="Left + Right Bias", ylabel="Occupancy (%)", ymin_zero=True)
    age_panel(axes[1], bsm, "mean_abs_choice_deviation", title="Choice deviation", ylabel="Mean |choice deviation|",
              ymin_zero=True)
    n_mice, n_blocks = sex_block_legend(fig, bsm)
    fig.tight_layout(rect=[0, 0, 1, 0.90], w_pad=2.5)
    path = finish(fig, "S3_06_side_bias_vs_age")

    key = [f"blocks plotted: {len(bsm)} ({n_blocks} by sex), {sum(n_mice.values())} mice (block_summary_marmoset.csv)",
           spearman_line("Left+Right Bias occupancy", spearman_by_sex(bsm, "Bias_Total")),
           spearman_line("mean |choice deviation|", spearman_by_sex(bsm, "mean_abs_choice_deviation"))]
    gm = bsm.groupby("sex")[["Bias_Total", "mean_abs_choice_deviation"]].mean()
    key.append(f"means across blocks by sex: Bias occupancy (%) {gm['Bias_Total'].mul(100).round(1).to_dict()}, "
               f"|choice deviation| {gm['mean_abs_choice_deviation'].round(3).to_dict()}")
    rho_bd = stats.spearmanr(bsm["Bias_Total"], bsm["mean_abs_choice_deviation"])[0]
    key.append(f"Spearman between the two measures across blocks: rho={rho_bd:+.3f} (they share the rolling P(right) input)")
    return {
        "id": "S3_06", "file": str(path), "title": "Side bias vs age", "size_in": svg_size_in(path),
        "description": (f"Left: Left + Right Bias occupancy (%, denominator = trials in the 5 named states) per (mouse, retrain block) "
                        f"vs mean block age. Right: mean |choice deviation| per block, where choice deviation = |5-trial rolling "
                        f"P(right) - P(right) of the high-reward side (1 or 0)| (run_pipeline.add_rolling_features; the classifier's "
                        f"bias input, > 0.4 -> Bias). Thin lines = one mouse across blocks (sex colors); heavy points = mean +/- SEM "
                        f"per sex within age bins {labels} wk (sexes offset +/-1 wk). n = {len(bsm)} blocks, {sum(n_mice.values())} mice."),
        "data_sources": [str(DEFAULT_BLOCKS)],
        "key_numbers": key,
        "caveats": [
            "Both measures are derived from the same rolling P(right); |choice deviation| is also lowered by high accuracy, so "
            "it reads as 'distance from always choosing the high side', not pure side preference.",
            "Bias occupancy is high overall (~40 %) because with Expected_PRight = 1/0 any 5-trial window with <= 2 high-side "
            "choices is Bias (see S3_03 caveats); Spearman vs age for Bias_Total matches S3_03's value by construction.",
        ] + BLOCK_CAVEATS,
    }


# ============================================================================
# Sticky Q-learning kappa per block (stage 'kappa')
# ============================================================================

def _flag_bounds(alpha, beta, kappa) -> str:
    flags = []
    for name, val in (("alpha", alpha), ("beta", beta), ("kappa", kappa)):
        lo, hi = QLEARN_BOUNDS[name]
        if abs(val - lo) < BOUND_TOL or abs(val - hi) < BOUND_TOL:
            flags.append(name)
    return ",".join(flags)


def _fit_block(task):
    idx, mouse, retrain, choices, rewards, n_restarts = task
    rp.N_RESTARTS = n_restarts  # worker-local override of the pipeline's 10 restarts
    t0 = time.time()
    res = rp.fit_sticky_model(choices, rewards, seed_base=idx)
    alpha, beta, kappa = (float(v) for v in res.x)
    return {"Mouse": mouse, "retrain": int(retrain), "alpha": alpha, "beta": beta, "kappa": kappa,
            "nll": float(res.fun), "nll_per_trial": float(res.fun) / len(choices), "n_trials": int(len(choices)),
            "converged": bool(res.success), "at_bound": _flag_bounds(alpha, beta, kappa),
            "n_restarts": n_restarts, "seed_base": idx, "fit_seconds": round(time.time() - t0, 1)}


def fit_kappa(trials_path: Path, blocks_path: Path, n_restarts: int, budget_min: float, n_jobs: int,
              suffix: str = "") -> dict:
    csv_path, log_path = kappa_paths(suffix)
    tr = load_trials(trials_path, ["Mouse", "retrain", "Session ID", "Date", "Trial", "Decision", "Reward"])
    tr = tr.sort_values(["Mouse", "retrain", "Date", "Session ID", "Trial"])  # chronological within block
    tasks = []
    for idx, ((mouse, retrain), g) in enumerate(tr.groupby(["Mouse", "retrain"], sort=True)):
        tasks.append((idx, mouse, int(retrain), g["Decision"].to_numpy().astype(int), g["Reward"].to_numpy().astype(int),
                      n_restarts))
    tasks.sort(key=lambda t: -len(t[3]))  # largest blocks first for load balance (seed_base = idx stays fixed)
    n_blocks = len(tasks)
    budget_s = budget_min * 60
    print(f"Fitting sticky Q-learning per block: {n_blocks} blocks, {n_restarts} restarts, {n_jobs} workers, "
          f"budget {budget_min:g} min")
    rows, exceeded = [], False
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(n_jobs) as pool:
        it = pool.imap_unordered(_fit_block, tasks, chunksize=1)
        while True:
            remaining = budget_s - (time.time() - t0)
            if remaining <= 0:
                exceeded = True
                break
            try:
                row = it.next(timeout=remaining)
            except StopIteration:
                break
            except mp.TimeoutError:
                exceeded = True
                break
            rows.append(row)
            if len(rows) % 20 == 0 or len(rows) == n_blocks:
                print(f"  {len(rows)}/{n_blocks} fits done, {time.time() - t0:.0f}s elapsed")
        if exceeded:
            pool.terminate()
    elapsed = time.time() - t0
    fits = pd.DataFrame(rows)
    bs = pd.read_csv(blocks_path)
    if len(fits):
        fits = fits.merge(bs[["Mouse", "retrain", "sex", "cohort", "age_wk_mean", "n_sessions", "include_in_means"]],
                          on=["Mouse", "retrain"], how="left").sort_values(["Mouse", "retrain"])
    CACHE.mkdir(parents=True, exist_ok=True)
    fits.to_csv(csv_path, index=False)
    info = {"n_blocks": n_blocks, "n_fitted": int(len(fits)), "budget_exceeded": exceeded, "budget_min": budget_min,
            "elapsed_s": round(elapsed, 1), "n_restarts": n_restarts, "n_jobs": n_jobs,
            "model": "run_pipeline.fit_sticky_model (qlearn_sticky_nll: alpha, beta, kappa; L-BFGS-B; Q0 = 0.5/0.5, "
                     "no forgetting, Q carried across sessions within a block)",
            "trial_order": "chronological (Date, Session ID, Trial) within each (Mouse, retrain) block",
            "fits_csv": str(csv_path)}
    if len(fits):
        info["n_at_bound"] = int((fits["at_bound"] != "").sum())
        info["at_bound_breakdown"] = fits["at_bound"].replace("", "none").value_counts().to_dict()
        info["n_not_converged"] = int((~fits["converged"]).sum())
        info["mean_fit_seconds"] = round(float(fits["fit_seconds"].mean()), 1)
    log_path.write_text(json.dumps(info, indent=2))
    print(f"  wrote {csv_path} ({len(fits)} rows) and {log_path}; elapsed {elapsed / 60:.1f} min; exceeded={exceeded}")
    return info


def load_kappa(suffix: str = "") -> tuple[pd.DataFrame | None, dict]:
    csv_path, log_path = kappa_paths(suffix)
    if not log_path.exists() or not csv_path.exists():
        return None, {}
    info = json.loads(log_path.read_text())
    fits = pd.read_csv(csv_path)
    fits["at_bound"] = fits["at_bound"].fillna("")
    return fits, info


# ============================================================================
# S3_07 -- choice rigidity vs age
# ============================================================================

def fig_s3_07(bsm: pd.DataFrame, labels: list, fits: pd.DataFrame | None, kinfo: dict) -> tuple[dict, list]:
    not_built = []
    have_kappa = fits is not None and len(fits) and kinfo.get("n_fitted", 0) == kinfo.get("n_blocks", -1) \
        and not kinfo.get("budget_exceeded", True)
    b = bsm.copy()
    if have_kappa:
        b = b.merge(fits[["Mouse", "retrain", "alpha", "beta", "kappa", "at_bound", "converged"]], on=["Mouse", "retrain"], how="left")
        b["at_bound"] = b["at_bound"].fillna("")
    else:
        if kinfo:
            not_built.append(f"S3_07 kappa panel: sticky-Q fits incomplete -- {kinfo.get('n_fitted')}/{kinfo.get('n_blocks')} blocks "
                             f"in {kinfo.get('elapsed_s', 0) / 60:.1f} min ({kinfo.get('n_restarts')} restarts, {kinfo.get('n_jobs')} workers, "
                             f"budget {kinfo.get('budget_min')} min, exceeded={kinfo.get('budget_exceeded')}); S3_07 shipped with two panels")
        else:
            not_built.append("S3_07 kappa panel: sticky-Q fits not run (no cache/sticky_fits_log.json); S3_07 shipped with two panels")

    ncol = 3 if have_kappa else 2
    fig, axes = plt.subplots(1, ncol, figsize=(12, 5.5 if ncol == 2 else 5.2))
    age_panel(axes[0], b, "win_stay", title="Win-stay", ylabel="P(stay | rewarded)")
    age_panel(axes[1], b, "lose_switch", title="Lose-switch", ylabel="P(switch | unrewarded)")
    if have_kappa:
        age_panel(axes[2], b, "kappa", title="Choice stickiness", ylabel="Sticky-Q κ")  # κ > 0 = tends to repeat last choice
    n_mice, n_blocks = sex_block_legend(fig, b)
    fig.tight_layout(rect=[0, 0, 1, 0.90], w_pad=2.5 if ncol == 2 else 1.8)
    path = finish(fig, "S3_07_choice_rigidity_vs_age")

    key = [f"blocks plotted: {len(b)} ({n_blocks} by sex), {sum(n_mice.values())} mice (block_summary_marmoset.csv)",
           spearman_line("win-stay", spearman_by_sex(b, "win_stay")),
           spearman_line("lose-switch", spearman_by_sex(b, "lose_switch"))]
    gm = b.groupby("sex")[["win_stay", "lose_switch"]].mean().round(3)
    key.append(f"means across blocks by sex: {gm.to_dict(orient='index')}")
    desc_k = ""
    caveats = [
        "Win-stay = P(repeat previous choice | previous trial rewarded), lose-switch = P(switch | previous unrewarded), "
        "previous trial within the same session (compute_win_stay_lose_switch logic), all 80-20 trials of the block, "
        "not split by state.",
    ]
    if have_kappa:
        key.append(spearman_line("sticky-Q kappa", spearman_by_sex(b, "kappa")))
        gk = b.groupby("sex")[["alpha", "beta", "kappa"]].agg(["mean", "sem"]).round(3)
        key.append(f"sticky-Q parameters across blocks by sex (mean, SEM): {gk.to_dict(orient='index')}")
        key.append(f"kappa fits: {kinfo['n_fitted']} blocks in {kinfo['elapsed_s'] / 60:.1f} min ({kinfo['n_restarts']} restarts, "
                   f"{kinfo['n_jobs']} workers); at a parameter bound: {kinfo.get('n_at_bound', 0)} "
                   f"({kinfo.get('at_bound_breakdown', b['at_bound'].replace('', 'none').value_counts().to_dict())}); not converged: "
                   f"{kinfo.get('n_not_converged', 0)} (sticky_fits_by_block.csv)")
        key.append(f"Spearman kappa vs win-stay across blocks rho={stats.spearmanr(b['kappa'], b['win_stay'])[0]:+.3f}; "
                   f"kappa vs lose-switch rho={stats.spearmanr(b['kappa'], b['lose_switch'])[0]:+.3f}")
        kb = b[b["at_bound"] != ""]
        key.append(f"kappa in at-bound fits: mean {kb['kappa'].mean():.2f} (n={len(kb)}) vs {b.loc[b['at_bound'] == '', 'kappa'].mean():.2f} "
                   f"in interior fits; Spearman kappa vs age per sex excluding at-bound fits: "
                   + "; ".join(f"{SEX_LABEL[sx]} rho={stats.spearmanr(g['age_wk_mean'], g['kappa'])[0]:+.3f} (n={len(g)})"
                               for sx, g in b[b['at_bound'] == ''].groupby('sex')))
        # sensitivity: the pipeline's own 10 restarts, if that run was done (--stage kappa --n-restarts 10 --fits-suffix _10restarts)
        fits10, kinfo10 = load_kappa(SENS_SUFFIX)
        if fits10 is not None and len(fits10) == kinfo10.get("n_blocks", -1) and not kinfo10.get("budget_exceeded", True):
            mm = fits[["Mouse", "retrain", "kappa", "nll"]].merge(fits10[["Mouse", "retrain", "kappa", "nll", "at_bound"]],
                                                                 on=["Mouse", "retrain"], suffixes=("_3", "_10"))
            diff = mm["kappa_10"] - mm["kappa_3"]
            key.append(f"sensitivity, {kinfo10['n_restarts']} restarts (sticky_fits_by_block{SENS_SUFFIX}.csv, {kinfo10['elapsed_s'] / 60:.1f} min): "
                       f"Spearman kappa({kinfo['n_restarts']} restarts) vs kappa({kinfo10['n_restarts']}) = "
                       f"{stats.spearmanr(mm['kappa_3'], mm['kappa_10'])[0]:.4f}; median |diff| {diff.abs().median():.4f}, max |diff| "
                       f"{diff.abs().max():.3f}; blocks with |diff| > 0.05: {int((diff.abs() > 0.05).sum())} of {len(mm)}; blocks where "
                       f"{kinfo10['n_restarts']} restarts found a lower NLL: {int((mm['nll_10'] < mm['nll_3'] - 1e-6).sum())}; at a bound with "
                       f"{kinfo10['n_restarts']} restarts: {int((mm['at_bound'] != '').sum())}")
        desc_k = (f" Right: choice-kernel weight κ of the manuscript's sticky Q-learning model (α, β, κ; run_pipeline.fit_sticky_model, "
                  f"L-BFGS-B) fit to each block's 80-20 trials in chronological order with {kinfo['n_restarts']} random restarts.")
        caveats += [
            f"kappa fits use {kinfo['n_restarts']} restarts (the pipeline's run_pipeline/RA6 fits use 10) as the task specified; "
            "trials are concatenated chronologically within a block (run_pipeline main sorts by the Session string) and Q is "
            "carried across session boundaries as in the pipeline. A 10-restart sensitivity run is compared in key_numbers when present.",
            f"{kinfo.get('n_at_bound', 0)} of {kinfo['n_fitted']} fits have a parameter within 1e-3 of a bound (flagged in at_bound, "
            "RA6 lib._flag_bounds rule: alpha -> 0 or 1 and/or beta -> 50, i.e. the Q term is degenerate and the choice kernel "
            "carries the fit); they are plotted unchanged and key_numbers give kappa vs age with them excluded.",
            "kappa is close to a re-description of lose-switch across these blocks (Spearman in key_numbers), so the two right "
            "panels are not independent evidence.",
            "The bandit repo's own sticky fit (mastro_mouse_bandit_analysis NB10, males, its own fit-quality filter, MIN_SESSIONS = 10) "
            "also reports kappa rising with age (~1.5-1.6 at 40-70 wk to ~1.7-1.9 by 100-135 wk) and lose-switch declining after "
            "~110 wk; NB03 attributes the retrain 0 -> 1 kappa jump to training history, not aging.",
        ]
    return {
        "id": "S3_07", "file": str(path), "title": "Choice rigidity vs age", "size_in": svg_size_in(path),
        "description": (f"Left: win-stay probability per (mouse, retrain block) vs mean block age; middle: lose-switch probability."
                        f"{desc_k} Thin lines = one mouse across blocks (sex colors); heavy points = mean +/- SEM per sex within age bins "
                        f"{labels} wk (sexes offset +/-1 wk). n = {len(b)} blocks, {sum(n_mice.values())} mice."),
        "data_sources": [str(DEFAULT_BLOCKS)] + ([str(KAPPA_CSV), str(DEFAULT_TRIALS)] if have_kappa else []),
        "key_numbers": key,
        "caveats": caveats + BLOCK_CAVEATS,
    }, not_built


# ============================================================================
# S3_08 -- first exposure across the lifespan (113-mouse cross-sectional set)
# ============================================================================

# (column, panel title, short y label <= 14 chars so it fits a ~3-in-tall panel, name used in key_numbers)
CROSS_PANELS = [
    ("p_high", "Choice accuracy", "P(high side)", "P(high)"),
    ("p_switch_aa", "Switch after two losses", "P(switch)", "P(switch | aa)"),
    ("trialDuration_median", "Trial duration", "Median (s)", "median trial duration"),
    ("iti_median", "Inter-trial interval", "Median (s)", "median ITI"),
]
LOG_X_TICKS = [3, 5, 10, 20, 40, 80]


def first_exposure_table(trials_path: Path, first_session: int = 6, last_session: int = 10, min_sessions: int = 3) -> pd.DataFrame:
    """Per-mouse first-exposure measures from the classified trial cache (retrain-0 block, 80-20 sessions).

    Mirrors the thyroid-repo Hochbaum table: steady-state sessions 6-10 of the first 80-20 block (all sessions if a
    mouse has fewer than 6; mice with < 3 sessions dropped). p_switch_aa = P(switch | previous two trials were
    unrewarded choices of the same side), computed within session.
    """
    cols = ["Mouse", "Session ID", "Date", "age_wk", "sex", "retrain", "Trial", "Decision", "Reward", "Target",
            "Switch", "0_ITI", "0_trialDuration"]
    t = pd.read_parquet(trials_path, columns=cols)
    t = t[t["retrain"] == 0].sort_values(["Mouse", "Date", "Session ID", "Trial"])
    order = (t.drop_duplicates(["Mouse", "Session ID"]).groupby("Mouse").cumcount() + 1)
    sess_rank = dict(zip(zip(t.drop_duplicates(["Mouse", "Session ID"])["Mouse"],
                             t.drop_duplicates(["Mouse", "Session ID"])["Session ID"]), order))
    t["sess_rank"] = [sess_rank[(m, s_)] for m, s_ in zip(t["Mouse"], t["Session ID"])]
    n_sess = t.groupby("Mouse")["sess_rank"].max()
    keep = t["sess_rank"].between(first_session, last_session) | t["Mouse"].map(n_sess < first_session)
    t = t[keep].copy()
    # two-back history within session
    g = t.groupby("Session ID")
    r1, r2 = g["Reward"].shift(1), g["Reward"].shift(2)
    d1, d2 = g["Decision"].shift(1), g["Decision"].shift(2)
    t["aa"] = (r1 == 0) & (r2 == 0) & (d1 == d2)
    rows = []
    for m, gm in t.groupby("Mouse"):
        if gm["Session ID"].nunique() < min_sessions:
            continue
        aa = gm[gm["aa"]]
        rows.append({"Mouse": m, "sex": gm["sex"].iloc[0], "age_wk": float(gm["age_wk"].mean()),
                     "n_sessions": int(gm["Session ID"].nunique()), "n_trials": int(len(gm)),
                     "p_high": float((gm["Decision"] == gm["Target"]).mean()),
                     "p_switch_aa": float(aa["Switch"].mean()) if len(aa) > 50 else np.nan,
                     "trialDuration_median": float(gm["0_trialDuration"].median()),
                     "iti_median": float(gm["0_ITI"].median())})
    d = pd.DataFrame(rows)
    d["Age_group"] = pd.cut(d["age_wk"], [0, 12, 18, 25, 40, 200], labels=["<12", "12-18", "18-25", "25-40", ">40"]).astype(str)
    return d


def fig_s3_08(cross_path: Path) -> dict:
    from statsmodels.nonparametric.smoothers_lowess import lowess
    if str(cross_path).endswith(".parquet"):
        d = first_exposure_table(cross_path)
        source_note = f"computed from {Path(cross_path).name} (retrain-0 block, 80-20 sessions 6-10 or all if < 6; >= 3 sessions)"
    else:
        d = pd.read_csv(cross_path)
        d["sex"] = d["Sex"].astype(str).str[0].str.upper().map({"M": "M", "F": "F"})
        source_note = f"{Path(cross_path).name}"
    assert d["sex"].notna().all(), "unexpected Sex labels"
    d = d.dropna(subset=["age_wk"])
    n_by_sex = d.groupby("sex").size().to_dict()
    switch_col_note = ("p_switch_aa present (P(switch | two consecutive unrewarded same-side choices), Hochbaum's "
                       "T3-sensitive history; histories with <= 50 occurrences are NaN)")

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    frac = 0.67
    for ax, (col, title, ylabel, _) in zip(axes.ravel(), CROSS_PANELS):
        for sx in ["M", "F"]:
            g = d[(d.sex == sx)].dropna(subset=[col])
            ax.scatter(g["age_wk"], g[col], s=55, color=ps.SEX_COLORS[sx], alpha=0.6, linewidths=0, zorder=2)
            if len(g) >= 10:
                sm = lowess(g[col].to_numpy(), np.log(g["age_wk"].to_numpy()), frac=frac, it=3, return_sorted=True)
                ax.plot(np.exp(sm[:, 0]), sm[:, 1], color=ps.SEX_COLORS[sx], lw=ps.LW_LINE, zorder=4)
        ax.set_xscale("log")
        ax.set_xticks(LOG_X_TICKS)
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlim(d["age_wk"].min() * 0.8, d["age_wk"].max() * 1.15)
        ax.set_title(title, pad=6)
        ax.set_ylabel(ylabel)
        ax.margins(y=0.1)
    for ax in axes[1]:
        ax.set_xlabel("Age during first 80-20 block (weeks)")
    handles = [Line2D([], [], marker="o", ls="none", ms=9, color=ps.SEX_COLORS[sx], alpha=0.75,
                      label=f"{SEX_LABEL[sx]} (n = {n_by_sex.get(sx, 0)})") for sx in ["M", "F"]]
    handles.append(Line2D([], [], color=ps.GREY, lw=ps.LW_LINE, label="LOWESS per sex"))
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), handlelength=1.6, columnspacing=2.0)
    fig.tight_layout(rect=[0, 0, 1, 0.94], w_pad=2.5, h_pad=1.5)
    path = finish(fig, "S3_08_first_exposure_lifespan")

    key = [f"mice: {len(d)} ({n_by_sex} by sex); age range males {d.loc[d.sex == 'M', 'age_wk'].min():.1f}-"
           f"{d.loc[d.sex == 'M', 'age_wk'].max():.1f} wk, females {d.loc[d.sex == 'F', 'age_wk'].min():.1f}-"
           f"{d.loc[d.sex == 'F', 'age_wk'].max():.1f} wk ({source_note})",
           f"P(switch) column: {switch_col_note}; missing p_switch_aa: {int(d['p_switch_aa'].isna().sum())}"]
    for col, _, _, short in CROSS_PANELS:
        key.append(spearman_line(short, spearman_by_sex(d, col, x="age_wk"), unit="mice"))
    gm = d.groupby("sex")[[c for c, *_ in CROSS_PANELS]].median().round(3)
    key.append(f"medians by sex: {gm.to_dict(orient='index')}")
    key.append(f"mice per Age_group: {d['Age_group'].value_counts().to_dict()}; per sex: "
               f"{d.groupby(['sex', 'Age_group']).size().unstack(0).fillna(0).astype(int).to_dict()}")
    caveats = [
        "Females only cover 3-27 wk of first-exposure age (males 3-95 wk), so sex comparisons at older ages are not possible "
        "and the female LOWESS is confined to that range.",
        "x is log-scaled to spread the many young animals (cohorts cluster at 9-15 wk); LOWESS (frac 0.67) is fit in log-age.",
        "Cross-sectional: each mouse contributes its first 80-20 exposure only (acquisition, not steady state); measures are the "
        "thyroid-repo notebook 05 Hochbaum-style per-animal measures (hochbaum.animal_measures on the late first-exposure "
        "sessions), not the state classifier. Trial duration and ITI are per-session medians averaged per mouse "
        "(bandit-repo build_session_features) after dropping sessions with median ITI > 3 s; no single-ITI cap is applied there.",
        "The male LOWESS for P(high) and P(switch) after two losses is inverted-U (highest at ~10-30 wk, lower at 2-5 wk and "
        "60+ wk), which a monotone Spearman test does not capture; the 60+ wk group has 9 males.",
    ]
    if AGE_TRENDS.exists():
        at = pd.read_csv(AGE_TRENDS)
        sig = at[at["age_direction"] != "n.s."][["sex", "endpoint", "spearman_rho", "p_adj", "loo_flip_significance"]]
        key.append("thyroid-repo NB05 age_trends.csv (Spearman; Holm within the male primary family p_high/tau/p_switch_aa/beta, "
                   "FDR-BH for every other endpoint x sex): significant only " +
                   "; ".join(f"{r.sex} {r.endpoint} rho={r.spearman_rho:+.2f} p_adj={r.p_adj:.2g}"
                             f"{' (flips under leave-one-animal-out)' if r.loo_flip_significance else ''}" for r in sig.itertuples()))
        m_td = at[(at.sex == "male") & (at.endpoint == "trialDuration_median")].iloc[0]
        caveats.append(f"Notebook 05 of the thyroid repo found no male age trend surviving multiple-comparison correction except "
                       f"trial duration (rho {m_td.spearman_rho:.2f}, FDR-BH p_adj {m_td.p_adj:.1e}; the Holm-corrected primary family "
                       f"p_high/tau/p_switch_aa/beta was all n.s.). In females p_switch_AA and p_switch_aA reached FDR p_adj 0.04 but "
                       f"flip under leave-one-animal-out, so NB05 treats them as fragile. The Spearman values here are the same "
                       f"descriptive statistics, uncorrected.")
    else:
        caveats.append("Notebook 05 of the thyroid repo found no male age trend surviving correction except trial duration (rho 0.50); "
                       "age_trends.csv was not found to quote exact adjusted p-values.")
    return {
        "id": "S3_08", "file": str(path), "title": "First exposure across the lifespan", "size_in": svg_size_in(path),
        "description": (f"Cross-sectional first 80-20 exposure for {len(d)} mice: P(choose high side), P(switch) after two consecutive "
                        f"unrewarded same-side choices (p_switch_aa), median trial duration (s) and median ITI (s) per mouse vs age at "
                        f"first exposure (weeks, log x). One dot per mouse colored by sex; lines = LOWESS per sex (frac 0.67, in log-age)."),
        "data_sources": [str(cross_path)] + ([str(AGE_TRENDS)] if AGE_TRENDS.exists() else []),
        "key_numbers": key,
        "caveats": caveats,
    }


# ============================================================================
# main
# ============================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["all", "kappa", "figures"], default="all")
    ap.add_argument("--block-summary", type=Path, default=DEFAULT_BLOCKS)
    ap.add_argument("--trials", type=Path, default=DEFAULT_TRIALS)
    ap.add_argument("--cross-sectional", type=Path, default=None, help="CSV of per-mouse first-exposure measures; default: derive from --trials")
    ap.add_argument("--n-restarts", type=int, default=3, help="sticky-Q restarts per block (pipeline default 10)")
    ap.add_argument("--budget-min", type=float, default=20.0, help="wall-clock budget for all kappa fits")
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--fits-suffix", default="", help=f"suffix for the sticky-fit cache files; '{SENS_SUFFIX}' marks the "
                                                       "10-restart sensitivity run that S3_07 compares against")
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)

    if args.stage in ("all", "kappa"):
        fit_kappa(args.trials, args.block_summary, args.n_restarts, args.budget_min, args.n_jobs, args.fits_suffix)
    if args.stage == "kappa":
        return

    ps.apply()
    bs = load_blocks(args.block_summary)
    bsm, labels = prepare_blocks(bs)
    log("age_bin_labels", labels)
    tr = load_trials(args.trials, ["Mouse", "retrain", "Session ID", "Trial", "0_ITI", "Behavioral_State"])

    manifest = {"section": "section3_lifespan", "part": "changes", "script": str(Path(__file__).resolve()),
                "figures": [], "not_built": [], "log": {}}
    print("S3_05 ..."); manifest["figures"].append(fig_s3_05(bsm, tr, labels))
    print("S3_06 ..."); manifest["figures"].append(fig_s3_06(bsm, labels))
    print("S3_07 ...")
    fits, kinfo = load_kappa()
    entry, nb = fig_s3_07(bsm, labels, fits, kinfo)
    manifest["figures"].append(entry)
    manifest["not_built"] += nb
    print("S3_08 ..."); manifest["figures"].append(fig_s3_08(args.cross_sectional or args.trials))
    manifest["log"] = LOG
    manifest["kappa_log"] = kinfo
    MANIFEST.write_text(json.dumps(manifest, indent=2, default=str))
    print(f"wrote {MANIFEST}")


if __name__ == "__main__":
    main()
