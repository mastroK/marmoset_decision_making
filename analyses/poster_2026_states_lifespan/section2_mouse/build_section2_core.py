#!/usr/bin/env python3
"""Section 2 (mouse) core poster figures: S2_01 .. S2_04.

S2_01  Block-length distributions: marmoset vs Beron mice vs WCL mice (+ dataset sizes).
S2_02  Representative Beron mouse session colored by the 5 states (marmoset thresholds).
S2_03  K-means / PCA validation in mice (Fig 6b equivalent), re-run through the
       pipeline's own code path (mouse_kmeans_pca_validation.py steps).
S2_04  State occupancy by reward probability, marmoset (100-0/90-10/80-20) and
       Beron mouse (90-10/80-20/70-30), per animal + mean +/- SEM.

Re-runnable:  python build_section2_core.py [--only S2_01 S2_03 ...] [--recompute]
Writes figures/S2_0X.svg (+ .png preview) and manifest_core.json next to this file.
Read-only everywhere else.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

POSTER_ROOT = "/Users/kevinmastro/Documents/Github/marmoset_decision_making/analyses/poster_2026_states_lifespan"
sys.path.insert(0, POSTER_ROOT)
import poster_style as ps  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

REPO = Path("/Users/kevinmastro/Documents/Github/marmoset_decision_making")
RA6 = REPO / "analyses" / "RA6_9010_vs_8020"
CSC = REPO / "cross_species_comparison"
FPP = REPO / "Final_Paper_Pipeline"
HERE = Path(__file__).resolve().parent
FIG_DIR = HERE / "figures"
CACHE_DIR = HERE / "cache"

# Fig 7a / Fig 6a block colors (Final_Paper_Pipeline/src/plotting/fig7.py, reversal_alignment.py)
BLOCK_COLORS = ["#e91e63", "#9b59b6"]
STATES_5 = ps.STATES_5
CLASSES_V3 = ["Engaged", "Exploration", "Left Bias", "Right Bias"]
FEATURES = ["Signed_Deviation", "Choice_Deviation", "Rolling_Accuracy", "Rolling_Switch_Rate"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", nargs="*", default=None, help="subset of S2_01 S2_02 S2_03 S2_04")
    p.add_argument("--recompute", action="store_true", help="ignore the S2_03 K-means cache")
    p.add_argument("--block-marmoset", default=str(RA6 / "block_lengths_marmoset.csv"))
    p.add_argument("--block-mouse", default=str(RA6 / "block_lengths_mouse.csv"))
    p.add_argument("--block-wcl", default=str(CSC / "matched_volatility_cohort1" / "block_lengths_wcl.csv"))
    p.add_argument("--counts-marmoset", default=str(RA6 / "session_trial_counts_marmoset.csv"))
    p.add_argument("--counts-mouse", default=str(RA6 / "session_trial_counts_mouse.csv"))
    p.add_argument("--counts-wcl", default=str(CSC / "matched_volatility_cohort1" / "session_trial_counts_wcl.csv"))
    p.add_argument("--df-classified", default=str(CSC / "outputs" / "marmoset_thresholds" / "df_classified.csv"))
    p.add_argument("--session", default=None,
                   help="Beron session id for S2_02 (default: auto-pick 300-500 trials, all 5 states)")
    p.add_argument("--kmeans-manifest",
                   default=str(CSC / "outputs" / "mouse_calibrated_thresholds" / "kmeans_pca_validation_manifest.json"))
    p.add_argument("--occ-marmoset", default=str(RA6 / "occupancy_marmoset.csv"))
    p.add_argument("--occ-mouse", default=str(RA6 / "occupancy_mouse.csv"))
    p.add_argument("--ra6-manifest", default=str(RA6 / "manifest.json"))
    return p.parse_args()


def _svg_size_in(path):
    """Actual rendered size (inches) from the SVG header -- bbox='tight' alters figsize."""
    import re
    head = Path(path).read_text(errors="ignore")[:3000]
    m = re.search(r'width="([\d.]+)pt"\s+height="([\d.]+)pt"', head)
    return f"{float(m.group(1)) / 72:.1f} x {float(m.group(2)) / 72:.1f}" if m else "unknown"


def _save(fig, name):
    path = FIG_DIR / f"{name}.svg"
    ps.save(fig, path)
    ps.assert_text_is_text(path)
    plt.close(fig)
    size_mb = path.stat().st_size / 1e6
    print(f"  saved {path}  ({size_mb:.2f} MB, {_svg_size_in(path)} in)")
    return str(path), size_mb


# =============================================================================
# S2_01  block-length distributions
# =============================================================================
def build_s2_01(args):
    bm = pd.read_csv(args.block_marmoset)
    bb = pd.read_csv(args.block_mouse)
    bw = pd.read_csv(args.block_wcl)
    cm = pd.read_csv(args.counts_marmoset)
    cb = pd.read_csv(args.counts_mouse)
    cw = pd.read_csv(args.counts_wcl)

    # WCL: the cohort manifest's block-length summary (median 27, n=3919) covers the
    # 90-10 / 80-20 sessions only; the 100-0 shaping sessions are excluded here too.
    bw_used = bw[bw["Condition"] != "100-0"]
    cw_used = cw[cw["Condition"] != "100-0"]

    rows = [
        dict(key="marmoset", label="Marmoset", lengths=bm["block_length"].to_numpy(float),
             color=ps.SPECIES_COLORS["marmoset"], alpha=0.9,
             n_animals=bm["Animal_Name"].nunique(), n_sessions=int(cm["n_sessions"].sum()),
             n_trials=int(cm["n_trials"].sum()), unit="animals"),
        dict(key="beron", label="Mouse (Beron)", lengths=bb["block_length"].to_numpy(float),
             color=ps.SPECIES_COLORS["mouse"], alpha=0.9,
             n_animals=bb["Mouse"].nunique(), n_sessions=int(cb["n_sessions"].sum()),
             n_trials=int(cb["n_trials"].sum()), unit="mice"),
        dict(key="wcl", label="Mouse (WCL)", lengths=bw_used["block_length"].to_numpy(float),
             color=ps.SPECIES_COLORS["mouse"], alpha=0.45,
             n_animals=bw_used["Mouse"].nunique(), n_sessions=int(cw_used["n_sessions"].sum()),
             n_trials=int(cw_used["n_trials"].sum()), unit="mice"),
    ]
    for r in rows:
        r["n_blocks"] = len(r["lengths"])
        r["median"] = float(np.median(r["lengths"]))
        r["mean"] = float(np.mean(r["lengths"]))
        r["max"] = float(np.max(r["lengths"]))

    xmax = max(r["max"] for r in rows)
    bins = np.logspace(0, np.log10(xmax * 1.12), 36)

    ps.apply()
    fig, axes = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True)
    for ax, r in zip(axes, rows):
        w = np.ones_like(r["lengths"]) / len(r["lengths"])
        ax.hist(r["lengths"], bins=bins, weights=w, color=r["color"], alpha=r["alpha"],
                edgecolor="white", linewidth=0.6)
        ax.axvline(r["median"], color="black", linewidth=2.2, linestyle="--", zorder=4)
        ymax = ax.get_ylim()[1]
        ax.set_ylim(0, ymax * 1.3)
        ax.text(r["median"] * 1.12, ymax * 1.22, f"median {r['median']:.0f}", ha="left", va="top",
                fontsize=ps.FS_ANNOT)
        ax.set_title(r["label"], loc="left", fontsize=ps.FS_LABEL)
        ax.set_title(f"{r['n_animals']} {r['unit']} · {r['n_sessions']} sessions\n"
                     f"{r['n_trials']:,} trials · {r['n_blocks']:,} blocks",
                     loc="right", fontsize=ps.FS_ANNOT, fontweight="normal", color=ps.DARK)
        ax.set_ylabel("Fraction\nof blocks")
        ax.yaxis.set_major_locator(mticker.MaxNLocator(3))
        ps.despine(ax)

    ax = axes[-1]
    ax.set_xscale("log")
    ax.set_xlim(0.9, xmax * 1.12)
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 200, 400])
    ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_xlabel("Block length (trials, log scale)")
    fig.subplots_adjust(hspace=0.55)
    path, size_mb = _save(fig, "S2_01_block_lengths")

    key_numbers = []
    for r in rows:
        src = {"marmoset": "block_lengths_marmoset.csv", "beron": "block_lengths_mouse.csv",
               "wcl": "block_lengths_wcl.csv (90-10 & 80-20 only)"}[r["key"]]
        key_numbers.append(
            f"{r['label']}: median block {r['median']:.0f}, mean {r['mean']:.1f}, max {r['max']:.0f}, "
            f"{r['n_blocks']:,} blocks; {r['n_animals']} {r['unit']} / {r['n_sessions']} sessions / "
            f"{r['n_trials']:,} trials ({src}; session_trial_counts_*.csv)")
    caveats = [
        "x axis is log-scaled (Beron blocks run 1-447 trials; marmoset blocks are a fixed 20) and each row has its "
        "own y (fraction of blocks) because the marmoset distribution is a spike at 20 that would flatten the mouse "
        "rows in a single overlay.",
        f"WCL row uses the 90-10 and 80-20 sessions only ({rows[2]['n_blocks']:,} blocks, median "
        f"{rows[2]['median']:.0f}), matching the cohort manifest's block_length_summary (count 3919, median 27). "
        f"The 22 WCL 100-0 shaping sessions (98 blocks, incl. one 409-trial anomalous block) are excluded, so the "
        f"dataset size shown is {rows[2]['n_sessions']} sessions / {rows[2]['n_trials']:,} trials rather than the "
        "260 sessions / 112,752 trials of the full WCL file.",
        "Marmoset counts include all three uncued conditions (100-0, 90-10, 80-20) exactly as in "
        "RA6 session_trial_counts_marmoset.csv (380 sessions / 130,452 trials; 6,665 blocks after the manifest's "
        "352 BlockCount-glitch trials were dropped). Marmoset block lengths >20 (max 35) are a handful of 100-0 "
        "sessions only.",
        "Beron 6 mice / 525 sessions / 378,351 trials verified against session_trial_counts_mouse.csv and the "
        "RA6 manifest (block_length_mouse_summary: n 8060, median 33, max 447).",
    ]
    return dict(
        id="S2_01", file=path, title="Block lengths across the three datasets",
        description=("Three stacked histograms (fraction of blocks per log-spaced bin) of block length for the "
                     "marmoset 2-ABT data, Celia Beron's 6 mice and the WCL 7-mouse cohort, on a shared log x. "
                     "Dashed line = median. Each row's title carries its dataset size (animals / sessions / trials) "
                     "and the number of blocks in the histogram."),
        data_sources=[args.block_marmoset, args.block_mouse, args.block_wcl, args.counts_marmoset,
                      args.counts_mouse, args.counts_wcl, args.ra6_manifest,
                      str(CSC / "matched_volatility_cohort1" / "manifest.json")],
        key_numbers=key_numbers, caveats=caveats, size_in=_svg_size_in(path),
        _svg_mb=size_mb,
    )


# =============================================================================
# S2_02  representative Beron session
# =============================================================================
def _pick_session(df):
    g = df.groupby("Session")
    stats = pd.DataFrame({
        "n": g.size(),
        "n_states": g["Behavioral_State"].apply(lambda s: s[s != "Unknown"].nunique()),
        "n_random": g["Behavioral_State"].apply(lambda s: (s == "Random Exploration").sum()),
        "n_blocks": g["block_id"].nunique(),
    })
    cand = stats[(stats["n"] >= 300) & (stats["n"] <= 500) & (stats["n_states"] == 5)]
    if cand.empty:
        cand = stats[(stats["n"] >= 300) & (stats["n"] <= 500)]
    # the session where the rarest state (Random Exploration) is most visible
    return cand.sort_values(["n_random", "n_blocks"], ascending=False).index[0], stats


def _rle(values):
    """Run-length encode -> list of (start, length, value)."""
    out, start = [], 0
    for i in range(1, len(values) + 1):
        if i == len(values) or values[i] != values[start]:
            out.append((start, i - start, values[start]))
            start = i
    return out


def build_s2_02(args):
    cols = ["Session", "Mouse", "Trial", "blockTrial", "Decision", "Reward", "Target", "Condition",
            "Rolling_Accuracy", "Behavioral_State", "block_id", "High_Prob_Is_Right"]
    df = pd.read_csv(args.df_classified, usecols=cols)
    sid, stats = _pick_session(df) if args.session is None else (args.session, None)
    d = df[df["Session"] == sid].sort_values("Trial").reset_index(drop=True)
    n = len(d)
    x = np.arange(n)
    mouse, cond = d["Mouse"].iloc[0], d["Condition"].iloc[0]
    blocks = d["block_id"].to_numpy()
    ublocks = list(dict.fromkeys(blocks))  # in order of appearance
    starts = {b: int(np.where(blocks == b)[0][0]) for b in ublocks}
    ends = {b: int(np.where(blocks == b)[0][-1]) for b in ublocks}
    state_counts = d["Behavioral_State"].value_counts()
    print(f"  S2_02 session {sid}: mouse {mouse}, {cond}, {n} trials, {len(ublocks)} blocks")
    print(state_counts.to_string())

    ps.apply()
    fig = plt.figure(figsize=(11.0, 7.0))
    gs = fig.add_gridspec(4, 1, height_ratios=[0.55, 0.95, 1.5, 0.55], hspace=0.28,
                          left=0.20, right=0.98, top=0.85, bottom=0.17)
    ax_block, ax_choice, ax_acc, ax_state = (fig.add_subplot(gs[i]) for i in range(4))
    for ax in (ax_choice, ax_acc, ax_state):
        ax.sharex(ax_block)

    # Row 1: block structure -- bar at the high-probability side, alternating block colors
    for i, b in enumerate(ublocks):
        side = float(d.loc[starts[b], "High_Prob_Is_Right"])
        ax_block.barh(side, ends[b] - starts[b] + 1, left=starts[b] - 0.5, height=0.72,
                      color=BLOCK_COLORS[i % 2], alpha=0.85, linewidth=0)
    ax_block.set_ylim(-0.65, 1.65)
    ax_block.set_yticks([0, 1])
    ax_block.set_yticklabels(["Left", "Right"])
    ax_block.set_ylabel("High-prob\nside", rotation=0, ha="right", va="center", labelpad=12)
    ax_block.tick_params(axis="x", labelbottom=False, length=0)
    ax_block.tick_params(axis="y", length=0)
    for sp in ax_block.spines.values():
        sp.set_visible(False)
    ax_block.set_title(f"Mouse {mouse}, {cond} session, {n} trials", loc="left", pad=10)

    # Row 2: choices as a raster, rewarded (dark) vs unrewarded (light)
    choice = d["Decision"].to_numpy(float)
    rew = d["Reward"].to_numpy(float) == 1
    ax_choice.vlines(x[rew], choice[rew] - 0.36, choice[rew] + 0.36, color=ps.DARK, linewidth=1.3)
    ax_choice.vlines(x[~rew], choice[~rew] - 0.36, choice[~rew] + 0.36, color=ps.LIGHT_GREY, linewidth=1.3)
    ax_choice.set_ylim(-0.65, 1.65)
    ax_choice.set_yticks([0, 1])
    ax_choice.set_yticklabels(["Left", "Right"])
    ax_choice.set_ylabel("Choice", rotation=0, ha="right", va="center", labelpad=12)
    ax_choice.tick_params(axis="x", labelbottom=False, length=0)
    ax_choice.tick_params(axis="y", length=0)
    for sp in ax_choice.spines.values():
        sp.set_visible(False)
    fig.legend(handles=[Line2D([], [], color=ps.DARK, lw=3, label="rewarded"),
                        Line2D([], [], color=ps.LIGHT_GREY, lw=3, label="unrewarded")],
               loc="lower right", bbox_to_anchor=(0.98, 0.005), ncol=2, handlelength=1.2, frameon=False,
               columnspacing=1.2)

    # Row 3: rolling accuracy (the pipeline's own 5-trial feature column)
    ax_acc.plot(x, d["Rolling_Accuracy"], color=ps.DARK, linewidth=2.0, zorder=3)
    ax_acc.axhline(0.5, color=ps.GREY, linestyle=":", linewidth=1.5, alpha=0.8)
    ax_acc.set_ylim(-0.02, 1.05)
    ax_acc.set_yticks([0, 0.5, 1.0])
    ax_acc.set_ylabel("Rolling\naccuracy")
    ax_acc.tick_params(axis="x", labelbottom=False, length=0)
    ps.despine(ax_acc)
    ax_acc.spines["bottom"].set_visible(False)

    # Row 4: trial-by-trial state strip (run-length encoded)
    for start, length, st in _rle(d["Behavioral_State"].tolist()):
        ax_state.barh(0, length, left=start - 0.5, height=1.0, color=ps.STATE_COLORS.get(st, "#dddddd"),
                      linewidth=0)
    ax_state.set_ylim(-0.5, 0.5)
    ax_state.set_yticks([])
    ax_state.set_ylabel("State", rotation=0, ha="right", va="center", labelpad=12)
    ax_state.set_xlabel("Trial")
    for sp in ax_state.spines.values():
        sp.set_visible(False)
    ax_state.tick_params(axis="x", length=ps.TICK_LEN)

    # block transitions on rows 2-4
    for b in ublocks[1:]:
        for ax in (ax_choice, ax_acc, ax_state):
            ax.axvline(starts[b] - 0.5, color="black", linestyle="--", linewidth=1.0, alpha=0.45, zorder=5)
    ax_block.set_xlim(-0.5, n - 0.5)
    ax_state.xaxis.set_major_locator(mticker.MultipleLocator(100))

    handles = [Patch(color=ps.STATE_COLORS[s], label=s) for s in STATES_5 if s in set(d["Behavioral_State"])]
    fig.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.985), handlelength=1.0,
               handletextpad=0.5, columnspacing=0.9, frameon=False)
    path, size_mb = _save(fig, "S2_02_mouse_example_session")

    occ = {s: f"{state_counts.get(s, 0)} trials ({100 * state_counts.get(s, 0) / n:.1f}%)" for s in STATES_5}
    key_numbers = [f"Session {sid} (mouse {mouse}, condition {cond}): {n} trials, {len(ublocks)} blocks "
                   f"(df_classified.csv, marmoset thresholds)"]
    key_numbers += [f"{s}: {v} (df_classified.csv)" for s, v in occ.items()]
    key_numbers.append(f"Unknown (first trials, rolling window not yet filled): {state_counts.get('Unknown', 0)} "
                       f"trials, drawn light grey (df_classified.csv)")
    caveats = [
        "Mouse rolling accuracy is P(chose the high-probability side) over the trailing 5-trial window "
        "(run_pipeline.py add_rolling_features: rolling mean of High_Prob = Decision==Target), whereas the "
        "marmoset pipeline's Rolling_Accuracy is the rolling reward rate (run_pipeline_marmoset.py: rolling mean of "
        "Outcome_Binary). Under 90-10 the two differ on ~10% of trials; the classifier thresholds (marmoset set) "
        "are applied to each species' own definition.",
        "Left/Right labels follow the pipeline convention Decision 1 = right (Rolling_PRight = rolling mean of "
        "Decision), which is what the Left Bias / Right Bias state names rest on; the Beron CSV does not document "
        "the physical port mapping (see cross_species_comparison/README.md).",
        f"Session auto-selected as the 300-500-trial Beron session with all five states present and the most "
        f"Random Exploration trials ({state_counts.get('Random Exploration', 0)}); 15 such sessions exist, 14 of "
        "them 90-10. The only 80-20 candidate (m2_77, 467 trials) has 2 Random Exploration trials; pass "
        "--session m2_77 to render it instead.",
        "Trial numbering in df_classified.csv starts at 11 for every session (the Beron export omits the first 10 "
        "trials); the x axis is the trial index within the exported session.",
        "Block colors alternate (Fig 7a convention) and the bar sits at the block's high-probability side; blocks "
        "are not numbered (15 blocks in 456 trials would not fit poster-size text).",
    ]
    return dict(
        id="S2_02", file=path, title="Representative mouse session, 5 states",
        description=(f"One Beron mouse session ({sid}: mouse {mouse}, {cond}, {n} trials) in the Fig 7a / S1_03 "
                     "layout: high-probability side per block (top), choice raster with rewarded vs unrewarded "
                     "trials, rolling 5-trial accuracy with block transitions dashed, and the trial-by-trial state "
                     "strip from classify_state_updated_noAdapting with the marmoset thresholds (canonical state "
                     "colors)."),
        data_sources=[args.df_classified, str(CSC / "run_pipeline.py"), str(CSC / "run_pipeline_marmoset.py")],
        key_numbers=key_numbers, caveats=caveats, size_in=_svg_size_in(path), _svg_mb=size_mb,
        _session=dict(session=str(sid), mouse=str(mouse), condition=str(cond), n_trials=int(n),
                      n_blocks=len(ublocks), state_counts={k: int(v) for k, v in state_counts.items()}),
    )


# =============================================================================
# S2_03  K-means / PCA validation (mouse Fig 6b)
# =============================================================================
def compute_kmeans(cache_path):
    """Verbatim data path of cross_species_comparison/mouse_kmeans_pca_validation.py,
    importing the same Final_Paper_Pipeline functions; the only addition is that the
    PCA plot subsample is rebuilt from df_test_classified (same seed / same call) so
    it also carries KMeans_State next to the rule-based Behavioral_State_v3."""
    import functools

    sys.path.insert(0, str(FPP))
    sys.path.insert(0, str(CSC))
    from src.io.load_snapshots import load_config  # noqa: E402
    from src.behavior_metrics import state_classifier, state_clustering  # noqa: E402
    import run_pipeline as mouse_pipeline  # noqa: E402

    config = load_config()
    cfg = config["state_taxonomy"]
    t0 = time.time()
    print("  loading Beron data + rolling features (run_pipeline.load_and_prepare / add_rolling_features)...")
    df = mouse_pipeline.load_and_prepare()
    df = mouse_pipeline.add_rolling_features(df)
    df["Signed_Deviation"] = df["Rolling_PRight"] - df["Expected_PRight"]
    df["Session_ID"] = df["Session"].astype(str)
    df["Animal_Name"] = df["Mouse"]
    mc = mouse_pipeline.THRESHOLD_SETS["mouse_calibrated"]
    mouse_v3_config = {
        "bias_abs_deviation_threshold": mc["bias_dev_floor"],
        "bias_prright_threshold_low": mc["bias_pright_lo"],
        "bias_prright_threshold_high": mc["bias_pright_hi"],
        "engaged_accuracy_threshold": mc["directed_acc_ceiling"],
        "engaged_switch_threshold": mc["directed_switch_floor"],
    }
    classify_v3_mouse = functools.partial(state_classifier.classify_state_v3, config=mouse_v3_config)
    print("  classify_state_v3 (mouse-calibrated config)...")
    df["Behavioral_State_v3"] = df.apply(classify_v3_mouse, axis=1)
    train_sessions, test_sessions = state_clustering.train_test_split_sessions(
        df, cfg["train_test_split"]["test_size"], cfg["train_test_split"]["seed"])
    print(f"  K-means validation (k_range {cfg['kmeans']['k_range']}, k_best {cfg['kmeans']['k_best']}) ...")
    res = state_clustering.run_kmeans_validation(
        df, "Behavioral_State_v3", CLASSES_V3, FEATURES, train_sessions, test_sessions,
        cfg["kmeans"]["k_range"], cfg["kmeans"]["k_best"], cfg["train_test_split"]["seed"],
        cfg["pca_n_components"], cfg["pca_plot_subsample_per_session"])
    seed = cfg["train_test_split"]["seed"]
    df_test = res["df_test_classified"]
    # identical subsample call to run_kmeans_validation's, so rows match pca_df_plot exactly
    df_plot = (df_test.groupby("Session_ID", group_keys=False)
               .apply(lambda g: g.sample(min(len(g), cfg["pca_plot_subsample_per_session"]), random_state=seed))
               .reset_index(drop=True).copy())
    rng = np.random.default_rng(seed)
    for col in ("PC1", "PC2", "PC3"):
        df_plot[f"{col}_j"] = df_plot[col] + rng.normal(0, 0.03, len(df_plot))
    ref = res["pca_df_plot"]
    assert len(ref) == len(df_plot) and np.allclose(ref["PC1_j"].to_numpy(), df_plot["PC1_j"].to_numpy()), \
        "rebuilt PCA subsample does not match the pipeline's pca_df_plot"
    out = {
        "n_trials": int(len(df)), "n_sessions": int(df["Session_ID"].nunique()), "n_mice": int(df["Mouse"].nunique()),
        "mouse_v3_config": mouse_v3_config,
        "state_v3_distribution": {k: int(v) for k, v in df["Behavioral_State_v3"].value_counts().items()},
        "kmeans": {k: v for k, v in res.items() if k not in ("pca_df_plot", "df_test_classified")},
        "pca_plot": df_plot[["Session_ID", "Mouse", "Behavioral_State_v3", "KMeans_State",
                             "PC1_j", "PC2_j", "PC3_j"]],
        "elapsed_s": time.time() - t0,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(out, f)
    print(f"  K-means path done in {out['elapsed_s'] / 60:.1f} min; cached -> {cache_path}")
    return out


def build_s2_03(args):
    cache_path = CACHE_DIR / "S2_03_kmeans_pca_result.pkl"
    if cache_path.exists() and not args.recompute:
        with open(cache_path, "rb") as f:
            res = pickle.load(f)
        print(f"  loaded K-means cache {cache_path}")
    else:
        res = compute_kmeans(cache_path)
    km = res["kmeans"]
    ev = km["pca_explained_variance"]
    dfp = res["pca_plot"]
    manifest_ref = json.load(open(args.kmeans_manifest))
    ref_km = manifest_ref["kmeans"]
    agree = float((dfp["KMeans_State"] == dfp["Behavioral_State_v3"]).mean())
    display = {"Engaged": "Exploitation", "Exploration": "Exploration", "Left Bias": "Left Bias",
               "Right Bias": "Right Bias"}

    ps.apply()
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(12, 5.8))
    colors = dfp["KMeans_State"].map(ps.STATE_COLORS)
    for ax, ycol, ylab in ((axL, "PC2_j", f"PC2 ({ev[1] * 100:.1f}% variance)"),
                           (axR, "PC3_j", f"PC3 ({ev[2] * 100:.1f}% variance)")):
        ax.axhline(0, color=ps.GREY, ls="--", lw=1.0, alpha=0.4, zorder=1)
        ax.axvline(0, color=ps.GREY, ls="--", lw=1.0, alpha=0.4, zorder=1)
        ax.scatter(dfp["PC1_j"], dfp[ycol], c=colors, s=16, alpha=0.45, linewidths=0, zorder=2)
        ax.set_xlabel(f"PC1 ({ev[0] * 100:.1f}% variance)")
        ax.set_ylabel(ylab)
        ps.despine(ax)
    handles = [Line2D([], [], marker="o", linestyle="", markersize=12, color=ps.STATE_COLORS[s],
                      label=display[s]) for s in CLASSES_V3]
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.93), frameon=False,
               columnspacing=1.6, handletextpad=0.4)
    fig.suptitle(f"K-means clusters in mice: ARI {km['ari_train']:.3f} train / {km['ari_test']:.3f} test",
                 fontsize=ps.FS_TITLE, fontweight="bold", y=1.0)
    fig.subplots_adjust(top=0.80, bottom=0.14, left=0.08, right=0.98, wspace=0.28)
    path, size_mb = _save(fig, "S2_03_mouse_kmeans_pca")

    mism = []
    for k in ("ari_train", "ari_test"):
        if abs(km[k] - ref_km[k]) > 1e-6:
            mism.append(f"{k}: recomputed {km[k]:.4f} vs manifest {ref_km[k]:.4f}")
    for i, (a, b) in enumerate(zip(ev, ref_km["pca_explained_variance"])):
        if abs(a - b) > 1e-6:
            mism.append(f"PC{i + 1} variance: recomputed {a:.4f} vs manifest {b:.4f}")
    key_numbers = [
        f"ARI train {km['ari_train']:.3f}, test {km['ari_test']:.3f} (recomputed; manifest "
        f"{ref_km['ari_train']:.3f} / {ref_km['ari_test']:.3f}) (kmeans_pca_validation_manifest.json)",
        "PC variance explained " + " / ".join(f"{v * 100:.1f}%" for v in ev) +
        f" (manifest {' / '.join(f'{v * 100:.1f}%' for v in ref_km['pca_explained_variance'])})",
        f"{res['n_mice']} mice, {res['n_sessions']} sessions, {res['n_trials']:,} trials; "
        f"train {km['n_train_trials']:,} / test {km['n_test_trials']:,} trials (80/20 session split, seed 42)",
        f"Points plotted: {len(dfp):,} = up to 30 trials per held-out test session (pipeline's own "
        f"pca_plot_subsample_per_session); {len(dfp['Session_ID'].unique())} test sessions",
        f"Fraction of plotted points whose K-means cluster equals the rule-based classify_state_v3 label: {agree:.3f}",
        f"K used = {km['k_used']} (silhouette/BIC best k over 2-8 = {km['best_k_silhouette']}/{km['best_k_bic']}, "
        "as in the manifest)",
    ]
    caveats = [
        "Points are colored by K-means cluster identity (Hungarian-matched to Exploitation / Exploration / Left "
        "Bias / Right Bias) as the spec asks; the manuscript's plot_kmeans_pca_scatter colors the same subsample by "
        f"the rule-based classify_state_v3 label. The two agree on {100 * agree:.1f}% of plotted points.",
        "Target labels are classify_state_v3 (4 states; Exploration not split into Directed/Random) with the "
        "mouse_calibrated threshold mapping documented in mouse_kmeans_pca_validation.py; this is the mouse "
        "equivalent of Fig 6b, not the 5-state marmoset-threshold classifier used in S2_02/S2_04.",
        "Points shown are the pipeline's own 30-per-test-session subsample with sigma=0.03 Gaussian jitter "
        "(seed 42); ARI and PCA variance are computed on all trials, not the subsample.",
        "No additional subsampling was needed (SVG < 8 MB).",
    ] + ([f"Recomputed values differ from the manifest: {'; '.join(mism)}"] if mism else
         ["Recomputed ARI and PC variances reproduce kmeans_pca_validation_manifest.json to 6 decimals."])
    return dict(
        id="S2_03", file=path, title="K-means recovers the same states in mice",
        description=("PCA projection of the held-out test trials' 4-feature behavioral space (signed deviation, "
                     "choice deviation, rolling accuracy, rolling switch rate), PC1 vs PC2 (left) and PC1 vs PC3 "
                     "(right), colored by K-means (K=4) cluster mapped to state. Adjusted Rand index between "
                     "clusters and the rule-based labels (train / test) in the title. Recomputed with the Final "
                     "Paper Pipeline's run_kmeans_validation on the Beron data via mouse_kmeans_pca_validation.py's "
                     "steps."),
        data_sources=[str(CSC / "celia_beron_bandit_data.csv"), str(CSC / "mouse_kmeans_pca_validation.py"),
                      str(CSC / "run_pipeline.py"), str(FPP / "src/behavior_metrics/state_clustering.py"),
                      str(FPP / "src/behavior_metrics/state_classifier.py"), args.kmeans_manifest,
                      str(cache_path)],
        key_numbers=key_numbers, caveats=caveats, size_in=_svg_size_in(path), _svg_mb=size_mb,
    )


# =============================================================================
# S2_04  occupancy by reward probability, both species
# =============================================================================
def build_s2_04(args):
    occ_m = pd.read_csv(args.occ_marmoset)
    occ_b = pd.read_csv(args.occ_mouse)
    man = json.load(open(args.ra6_manifest))
    # check the CSVs against the manifest copies
    ref_m = pd.DataFrame(man["occupancy_marmoset"])
    ref_b = pd.DataFrame(man["occupancy_mouse"])
    diff_m = float((occ_m.set_index(["Animal_Name", "prob_Condition"])[STATES_5]
                    - ref_m.set_index(["Animal_Name", "prob_Condition"])[STATES_5]).abs().max().max())
    diff_b = float((occ_b.set_index(["Mouse", "Condition"])[STATES_5]
                    - ref_b.set_index(["Mouse", "Condition"])[STATES_5]).abs().max().max())

    rows = [
        dict(label="Marmoset", df=occ_m, id_col="Animal_Name", cond_col="prob_Condition",
             conds=ps.COND_ORDER_MARMOSET, colors=ps.MARMOSET_COLORS, unit="marmosets"),
        dict(label="Mouse", df=occ_b, id_col="Mouse", cond_col="Condition",
             conds=ps.COND_ORDER_MOUSE, colors=ps.BERON_MOUSE_COLORS, unit="mice"),
    ]
    col_titles = {"Exploitation": "Exploitation", "Directed Exploration": "Directed\nexploration",
                  "Random Exploration": "Random\nexploration", "Left Bias": "Left bias", "Right Bias": "Right bias"}

    ps.apply()
    fig, axes = plt.subplots(2, 5, figsize=(12, 7.2))
    means = {}
    for r_i, r in enumerate(rows):
        piv = r["df"].set_index([r["id_col"], r["cond_col"]])
        ids = [i for i in r["colors"] if i in set(r["df"][r["id_col"]])]
        ids = [i for i in ids if all((i, c) in piv.index for c in r["conds"])]
        r["ids"] = ids
        xs = np.arange(len(r["conds"]))
        for c_i, st in enumerate(STATES_5):
            ax = axes[r_i, c_i]
            for i in ids:
                y = [100 * piv.loc[(i, c), st] for c in r["conds"]]
                ax.plot(xs, y, "-o", color=r["colors"][i], alpha=0.75, linewidth=1.8, markersize=6, zorder=2)
            vals = np.array([[100 * piv.loc[(i, c), st] for c in r["conds"]] for i in ids])
            mu = vals.mean(axis=0)
            sem = vals.std(axis=0, ddof=1) / np.sqrt(len(ids))
            means[(r["label"], st)] = {c: (float(m), float(s)) for c, m, s in zip(r["conds"], mu, sem)}
            ax.errorbar(xs, mu, yerr=sem, color="black", linewidth=2.8, marker="o", markersize=8, capsize=5,
                        capthick=2, zorder=4)
            ax.set_xticks(xs)
            # "100-0" -> "100": the better option's reward probability (the worse is its complement)
            ax.set_xticklabels([c.split("-")[0] for c in r["conds"]])
            ax.set_xlim(-0.4, len(r["conds"]) - 0.6)
            ax.tick_params(axis="x", length=0)
            ps.despine(ax)
            if r_i == 0:
                ax.set_title(col_titles[st], color=ps.STATE_COLORS[st], pad=8)
            if c_i == 0:
                ax.set_ylabel(f"{r['label']} (n = {len(ids)})\ntrials (%)")
    # shared y per column
    for c_i in range(5):
        top = max(axes[r, c_i].get_ylim()[1] for r in range(2))
        for r in range(2):
            axes[r, c_i].set_ylim(0, top)
            axes[r, c_i].yaxis.set_major_locator(mticker.MaxNLocator(4))
    axes[1, 2].set_xlabel("Reward probability of the better option (%)", labelpad=8)

    h_m = [Line2D([], [], color=rows[0]["colors"][i], lw=3, label=i) for i in rows[0]["ids"]]
    h_b = [Line2D([], [], color=rows[1]["colors"][i], lw=3, label=i) for i in rows[1]["ids"]]
    h_mean = [Line2D([], [], color="black", lw=3, marker="o", markersize=8, label="mean ± SEM")]
    row1, row2 = h_m + h_mean, h_b  # legend fills column-major: interleave so row 1 = marmosets, row 2 = mice
    handles = [h for pair in zip(row1, row2) for h in pair]
    fig.legend(handles=handles, loc="lower center", ncol=6, bbox_to_anchor=(0.5, 0.0), frameon=False,
               columnspacing=1.6, handlelength=1.6)
    fig.subplots_adjust(left=0.11, right=0.99, top=0.90, bottom=0.25, hspace=0.42, wspace=0.42)
    path, size_mb = _save(fig, "S2_04_occupancy_by_reward_probability")

    key_numbers = []
    for (lab, st), d in means.items():
        key_numbers.append(f"{lab} {st} mean % (SEM): " + ", ".join(f"{c} {m:.1f} ({s:.1f})" for c, (m, s) in d.items())
                           + f" (occupancy_{'marmoset' if lab == 'Marmoset' else 'mouse'}.csv)")
    key_numbers.append(f"CSV vs RA6 manifest.json occupancy rows: max |diff| marmoset {diff_m:.2e}, mouse {diff_b:.2e}")
    caveats = [
        "Occupancy = fraction of a given animal's trials in each state, pooled over that animal's sessions in the "
        "condition, with the denominator restricted to the five classified states (Unknown trials excluded; "
        "RA6 lib.occupancy_by_id_condition). Means are the unweighted mean across animals and SEM uses n-1.",
        "The 5-state classifier (classify_state_updated_noAdapting, marmoset thresholds) and 5-trial rolling "
        "features are identical across species, but rolling accuracy is P(high-prob choice) for mice and reward "
        "rate for marmosets (see S2_02 caveats).",
        "Shared y limits per column (state), so Random Exploration (max ~7%) is on its own scale; the mouse 70-30 "
        "point for m6 rests on only 6 sessions (flagged unstable=False in the manifest, but the smallest cell).",
        "Marmoset 100-0 and 90-10 sessions here are the uncued-reversal sessions used in the RA6 analysis "
        "(cued 100-0 VDT sessions excluded), 5 cohort marmosets only.",
        "The RA6 manifest stores per-animal occupancy rows, not condition means; the means above were computed "
        "from those rows and the CSVs match the manifest rows exactly.",
        "x tick labels give the better option's reward probability only (100 / 90 / 80 for marmoset = the 100-0, "
        "90-10, 80-20 conditions; 90 / 80 / 70 for mouse = 90-10, 80-20, 70-30) because the full 'xx-yy' names did "
        "not fit three-abreast at 18 pt in a 5-column grid; the worse option is always the complement.",
    ]
    return dict(
        id="S2_04", file=path, title="State occupancy across reward probability, both species",
        description=("2 x 5 grid: rows = marmoset (100-0 -> 90-10 -> 80-20) and Beron mouse (90-10 -> 80-20 -> "
                     "70-30), columns = the five states. Thin colored lines are individual animals (canonical animal "
                     "colors), black = mean +/- SEM across animals; y is percent of classified trials with limits "
                     "shared within each column."),
        data_sources=[args.occ_marmoset, args.occ_mouse, args.ra6_manifest, str(RA6 / "lib.py")],
        key_numbers=key_numbers, caveats=caveats, size_in=_svg_size_in(path), _svg_mb=size_mb,
    )


# =============================================================================
def main():
    args = parse_args()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    builders = {"S2_01": build_s2_01, "S2_02": build_s2_02, "S2_03": build_s2_03, "S2_04": build_s2_04}
    todo = args.only or list(builders)
    manifest_path = HERE / "manifest_core.json"
    built = {}
    for fid in todo:
        print(f"== {fid}")
        built[fid] = builders[fid](args)
    # merge with whatever is already on disk at write time (figures may be built in separate runs)
    existing = json.load(open(manifest_path)) if manifest_path.exists() else {"figures": [], "extra": {}}
    figs = {f["id"]: f for f in existing.get("figures", [])}
    extra = dict(existing.get("extra", {}))
    for fid, out in built.items():
        extra[fid] = {k.lstrip("_"): out.pop(k) for k in list(out) if k.startswith("_")}
        figs[fid] = out
    figures = [figs[k] for k in sorted(figs)]
    manifest = {
        "figures": figures,
        "scripts": [str(Path(__file__).resolve())],
        "not_built": [],
        "notes": ("Section 2 core figures (S2_01-S2_04). SVGs have text as text (svg.fonttype=none), Arial, "
                  "poster-native sizes; PNG previews alongside. S2_03 recomputes the K-means/PCA validation through "
                  "the pipeline's own functions and caches the result in cache/S2_03_kmeans_pca_result.pkl "
                  "(--recompute to redo). Beron data and all CSV inputs are local; no network volume needed."),
        "extra": extra,
    }
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    print(f"manifest -> {manifest_path}")


if __name__ == "__main__":
    main()
