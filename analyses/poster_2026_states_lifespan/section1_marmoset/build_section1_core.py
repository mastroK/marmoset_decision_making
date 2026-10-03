#!/usr/bin/env python3
"""Section 1 (marmoset) poster figures: S1_03, S1_05, S1_06, S1_07a, S1_07b, S1_07c, S1_08.

Reproduces the Fig 6 / Fig 7 data path of Final_Paper_Pipeline (notebooks/Fig6.ipynb and
notebooks/Fig7.ipynb) with the pipeline's own ``src`` modules and ``config.yaml`` on the
80-20 2-ABT snapshot (5 animals), checks every recomputed number against
``outputs/values_manifests/Fig6.json`` / ``Fig7.json``, then renders poster-scale SVGs
with ``poster_style``.  Intermediate frames are cached as parquet under ``cache/``.

Re-run:
    python3 build_section1_core.py                # uses cache if present
    python3 build_section1_core.py --rebuild      # recompute everything
    python3 build_section1_core.py --snapshot /other/path.csv
"""
from __future__ import annotations

import argparse
import functools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import yaml  # noqa: E402

POSTER_DIR = Path("/Users/kevinmastro/Documents/Github/marmoset_decision_making/analyses/poster_2026_states_lifespan")
FPP_DIR = Path("/Users/kevinmastro/Documents/Github/marmoset_decision_making/Final_Paper_Pipeline")
SECTION_DIR = POSTER_DIR / "section1_marmoset"
FIG_DIR = SECTION_DIR / "figures"
CACHE_DIR = SECTION_DIR / "cache"
DEFAULT_SNAPSHOT = Path("/Users/kevinmastro/Documents/Github/marmoset_decision_making/_source_archive/"
                        "data_snapshots/filtered_df_Reversal_80-20_2-ABT_100.csv")
MANIFEST_FIG6 = FPP_DIR / "outputs/values_manifests/Fig6.json"
MANIFEST_FIG7 = FPP_DIR / "outputs/values_manifests/Fig7.json"

sys.path.insert(0, str(POSTER_DIR))
sys.path.insert(0, str(FPP_DIR))
import poster_style as ps  # noqa: E402

ps.apply()
from src.features import state_features  # noqa: E402
from src.behavior_metrics import state_classifier  # noqa: E402
from src.behavior_metrics import state_clustering  # noqa: E402
from src.behavior_metrics import state_taxonomy_v7 as sx7  # noqa: E402
from src.behavior_metrics import q_following_model as qmodel  # noqa: E402
from src.behavior_metrics import reversal_alignment  # noqa: E402

# Internal (pipeline) state keys -> poster display names / colors / short labels.
DISPLAY = state_classifier.STATE_DISPLAY_NAMES
STATES_7_INTERNAL = ["Exploit", "Directed Exploration", "Random Exploration", "Left Bias", "Right Bias",
                     "Adapting (fast)", "Adapting (slow)"]            # == ps.STATES_7 order
STATES_5_INTERNAL = ["Exploit", "Directed Exploration", "Random Exploration", "Left Bias", "Right Bias"]
CLASSES_V3 = ["Engaged", "Exploration", "Left Bias", "Right Bias"]   # Fig 6 K-means target
DISPLAY_V3 = {"Engaged": "Exploitation", "Exploration": "Exploration", "Left Bias": "Left Bias",
              "Right Bias": "Right Bias"}
ANIMAL_ORDER = ["Fiona", "Knuckles", "Sonic", "Sunflower", "Zazu"]

KEEP_COLS = ["Animal_Name", "Session_ID", "Date", "Trial", "BlockCount", "Block_Transition",
             "Trials_Since_Transition", "PhysicalChoice", "Choice_Binary", "Outcome_Binary", "PhysicalSwitch",
             "High_Prob", "High_Prob_Is_Right", "Rolling_Accuracy", "Rolling_PRight", "Expected_PRight",
             "Rolling_Switch_Rate", "Signed_Deviation", "Choice_Deviation"]


def color_of(internal: str) -> str:
    return ps.STATE_COLORS[DISPLAY.get(internal, internal)]


def short_of(internal: str) -> str:
    return ps.STATE_SHORT[DISPLAY.get(internal, internal)]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# =============================================================================
# Data path (identical to Fig6.ipynb / Fig7.ipynb)
# =============================================================================
def load_config() -> dict:
    with open(FPP_DIR / "config.yaml") as f:
        return yaml.safe_load(f)


def build_classified_df(snapshot: Path, config: dict, rebuild: bool) -> pd.DataFrame:
    """Features + classify_state_v7 (Fig 7) + classify_state_v3 (Fig 6 target)."""
    cache = CACHE_DIR / "df_states.parquet"
    if cache.exists() and not rebuild:
        log(f"cache hit: {cache.name}")
        return pd.read_parquet(cache)

    st_cfg = config["state_taxonomy"]
    log(f"loading snapshot {snapshot}")
    df_raw = pd.read_csv(snapshot, low_memory=False)
    df = state_features.build_state_features_df(df_raw, st_cfg["task_type"], st_cfg["prob_condition"],
                                                st_cfg["rolling_window"])
    log(f"{len(df):,} trials, {df['Session_ID'].nunique()} sessions, {df['Animal_Name'].nunique()} animals")

    # Fig 7: canonical 7-state taxonomy (block-level fast/slow adaptation pre-pass)
    block_labels = state_classifier.label_block_adaptation_speed(
        df, st_cfg["adaptation_window"], st_cfg["adaptation_fast_accuracy_threshold"])
    adaptation_labels = state_classifier.compute_adaptation_labels(
        df, st_cfg["adaptation_window"], st_cfg["adaptation_fast_accuracy_threshold"], block_labels=block_labels)
    classify7 = functools.partial(state_classifier.classify_state_v7, adaptation_labels=adaptation_labels,
                                  config=st_cfg["classify_updated"])
    df["Behavioral_State"] = df.apply(classify7, axis=1)

    # Fig 6: 4-state target for the K-means validation
    classify3 = functools.partial(state_classifier.classify_state_v3, config=st_cfg["classify_v3"])
    df["Behavioral_State_v3"] = df.apply(classify3, axis=1)

    out = df[KEEP_COLS + ["Behavioral_State", "Behavioral_State_v3"]].copy()
    out["High_Prob_Is_Right"] = out["High_Prob_Is_Right"].astype(bool)
    out.to_parquet(cache, index=False)
    return out


def run_kmeans(df: pd.DataFrame, config: dict, rebuild: bool):
    """Fig 6 K-means validation (held-out test split, PCA of the test set)."""
    cache_df = CACHE_DIR / "kmeans_test_classified.parquet"
    cache_js = CACHE_DIR / "kmeans_summary.json"
    if cache_df.exists() and cache_js.exists() and not rebuild:
        log(f"cache hit: {cache_df.name}")
        return pd.read_parquet(cache_df), json.loads(cache_js.read_text())

    st = config["state_taxonomy"]
    train_s, test_s = state_clustering.train_test_split_sessions(
        df, st["train_test_split"]["test_size"], st["train_test_split"]["seed"])
    log("running K-means validation (model selection over k + final fit) ...")
    res = state_clustering.run_kmeans_validation(
        df, "Behavioral_State_v3", CLASSES_V3, st["features"], train_s, test_s,
        st["kmeans"]["k_range"], st["kmeans"]["k_best"], st["train_test_split"]["seed"],
        st["pca_n_components"], st["pca_plot_subsample_per_session"])
    test = res["df_test_classified"][["Session_ID", "Animal_Name", "Trial", "Behavioral_State_v3",
                                      "KMeans_State", "PC1", "PC2", "PC3"]].copy()
    summary = {k: v for k, v in res.items() if k not in ("pca_df_plot", "df_test_classified")}
    summary["n_test_sessions"] = int(len(test_s))
    summary["n_train_sessions"] = int(len(train_s))
    test.to_parquet(cache_df, index=False)
    cache_js.write_text(json.dumps(summary, indent=2, default=str))
    return test, summary


def run_sticky_q(df: pd.DataFrame, config: dict, rebuild: bool):
    """Fig 7: per-animal sticky Q-learning fit -> trial-wise Q-values -> Chose_Higher_Q."""
    cache_p = CACHE_DIR / "sticky_params.csv"
    cache_q = CACHE_DIR / "df_q_valid.parquet"
    if cache_p.exists() and cache_q.exists() and not rebuild:
        log(f"cache hit: {cache_q.name}")
        return pd.read_csv(cache_p), pd.read_parquet(cache_q)

    log("fitting sticky Q-learning per animal ...")
    params = qmodel.fit_sticky_qlearning(df, config["suppfig3"]["sticky_model_x0"],
                                         config["suppfig3"]["sticky_model_bounds"])
    log("forward-running Q-values ...")
    df_q = qmodel.compute_qvalues_sticky(df, params)
    df_valid = qmodel.add_chose_higher_q(df_q)
    params.to_csv(cache_p, index=False)
    df_valid.to_parquet(cache_q, index=False)
    return params, df_valid


# =============================================================================
# Checks against the pipeline's values manifests
# =============================================================================
def _close(a, b, tol=1e-6) -> bool:
    try:
        return abs(float(a) - float(b)) <= tol
    except (TypeError, ValueError):
        return False


def compare_to_manifests(df, kmeans_summary, example_session_id, n_example, probs_d, wsls, summary_viol,
                         summary_align, summary_ls, occupancy_h):
    """Return a list of human-readable mismatch strings (empty == everything reproduces)."""
    mism = []
    m6 = json.loads(MANIFEST_FIG6.read_text())
    m7 = json.loads(MANIFEST_FIG7.read_text())

    dist = df["Behavioral_State"].value_counts().to_dict()
    for k, v in m7["state_distribution"].items():
        if dist.get(k, 0) != v:
            mism.append(f"Fig7 state_distribution[{k}]: manifest {v} vs recomputed {dist.get(k, 0)}")
    if (example_session_id, n_example) != (m7["panel_a_example_session"]["session_id"],
                                            m7["panel_a_example_session"]["n_trials"]):
        mism.append(f"Fig7 example session: manifest {m7['panel_a_example_session']} vs "
                    f"recomputed {example_session_id} ({n_example})")

    for key in ("ari_train", "ari_test"):
        if not _close(kmeans_summary[key], m6["kmeans"][key], 1e-4):
            mism.append(f"Fig6 kmeans {key}: manifest {m6['kmeans'][key]:.4f} vs recomputed {kmeans_summary[key]:.4f}")
    for i, (a, b) in enumerate(zip(kmeans_summary["pca_explained_variance"], m6["kmeans"]["pca_explained_variance"])):
        if not _close(a, b, 1e-4):
            mism.append(f"Fig6 PCA var PC{i + 1}: manifest {b:.4f} vs recomputed {a:.4f}")

    man_probs = np.array(m7["panel_d_transition_matrix"]["probs"])
    if not np.allclose(man_probs, probs_d, atol=1e-6):
        mism.append(f"Fig7 transition matrix differs (max |diff| = {np.nanmax(np.abs(man_probs - probs_d)):.4f})")

    def _check_summary(name, summary_df, man, col="mean"):
        s = summary_df.set_index("Behavioral_State")
        for state, vals in man.items():
            if state not in s.index:
                mism.append(f"Fig7 {name}[{state}] missing in recomputation")
                continue
            if not _close(s.loc[state, col], vals[col], 1e-4):
                mism.append(f"Fig7 {name}[{state}] {col}: manifest {vals[col]:.4f} vs recomputed {s.loc[state, col]:.4f}")

    _check_summary("panel_e_win_stay", wsls["win_summary"], m7["panel_e_win_stay"])
    _check_summary("panel_e_lose_switch", wsls["lose_summary"], m7["panel_e_lose_switch"])
    _check_summary("panel_f_violation_rate", summary_viol, m7["panel_f_violation_rate"])
    _check_summary("panel_b_q_alignment", summary_align, m7["panel_b_q_alignment"])
    _check_summary("panel_b_lose_switch", summary_ls, m7["panel_b_lose_switch"])

    for animal, row in m7["panel_h_occupancy_pct"].items():
        for state, v in row.items():
            if not _close(occupancy_h.loc[animal, state], v, 1e-4):
                mism.append(f"Fig7 occupancy[{animal}][{state}]: manifest {v:.2f} vs recomputed "
                            f"{occupancy_h.loc[animal, state]:.2f}")
    return mism


# =============================================================================
# Figure helpers
# =============================================================================
def _runs(values):
    """Contiguous runs of equal values -> list of (start_idx, length, value)."""
    out, start = [], 0
    vals = list(values)
    for i in range(1, len(vals) + 1):
        if i == len(vals) or vals[i] != vals[start]:
            out.append((start, i - start, vals[start]))
            start = i
    return out


SIZES: dict[str, str] = {}   # figure stem -> rendered "W x H" inches (measured from the PNG preview)
PREVIEW_DPI = 200


def finish(fig, path: Path):
    from PIL import Image

    ps.save(fig, path, dpi=PREVIEW_DPI)
    plt.close(fig)
    ps.assert_text_is_text(path)
    with Image.open(path.with_suffix(".png")) as im:
        w_in, h_in = im.width / PREVIEW_DPI, im.height / PREVIEW_DPI
    SIZES[path.stem] = f"{w_in:.1f} x {h_in:.1f}"
    log(f"wrote {path.name} ({path.stat().st_size / 1e6:.2f} MB, rendered {w_in:.1f} x {h_in:.1f} in)")


# -----------------------------------------------------------------------------
# S1_03 -- representative session (Fig 7a layout + choice/outcome markers)
# -----------------------------------------------------------------------------
def fig_s1_03(df, session_id, out):
    d = df[df["Session_ID"] == session_id].sort_values("Trial").reset_index(drop=True)
    n = len(d)
    animal = d["Animal_Name"].iloc[0]
    x = np.arange(n)
    blocks = d["BlockCount"].values
    transitions = [np.where(blocks == b)[0][0] for b in np.unique(blocks)[1:]]

    fig = plt.figure(figsize=(12.5, 6.8))
    gs = fig.add_gridspec(3, 1, height_ratios=[0.55, 2.3, 0.7], hspace=0.28, left=0.1, right=0.80)
    ax_block = fig.add_subplot(gs[0])
    ax_mid = fig.add_subplot(gs[1], sharex=ax_block)
    ax_state = fig.add_subplot(gs[2], sharex=ax_block)

    # Row 1 -- which side carries the 80 % option in each block (step bars)
    for b in np.unique(blocks):
        idx = np.where(blocks == b)[0]
        right_high = bool(d.loc[idx, "High_Prob_Is_Right"].mode().iloc[0])
        ax_block.barh(1 if right_high else 0, len(idx), left=idx[0], height=0.7, color=ps.DARK, linewidth=0)
    ax_block.set_ylim(-0.6, 1.6)
    ax_block.set_yticks([0, 1])
    ax_block.set_yticklabels(["Left", "Right"])
    ax_block.set_ylabel("High-reward\nside", labelpad=14)
    ax_block.tick_params(axis="x", labelbottom=False, length=0)
    ax_block.tick_params(axis="y", length=0)
    for s in ("top", "right", "bottom", "left"):
        ax_block.spines[s].set_visible(False)
    ax_block.set_title(f"Example 2-ABT session: {animal}, {n} trials", loc="left", pad=14)

    # Row 2 -- rolling accuracy (the classifier's own 5-trial feature) + choice/outcome markers
    for t in transitions:
        ax_mid.axvline(t - 0.5, color=ps.LIGHT_GREY, linestyle="--", linewidth=ps.LW_THIN, zorder=1)
    ax_mid.axhline(0.5, color=ps.GREY, linestyle=":", linewidth=ps.LW_THIN, zorder=1)
    ax_mid.plot(x, d["Rolling_Accuracy"], color=ps.DARK, linewidth=ps.LW_LINE, zorder=3)
    y_choice = np.where(d["Choice_Binary"] == 1, 1.18, -0.18)
    rewarded = d["Outcome_Binary"] == 1
    ax_mid.scatter(x[rewarded], y_choice[rewarded], s=26, facecolor=ps.DARK, edgecolor=ps.DARK, linewidth=0.8,
                   zorder=4, clip_on=False)
    ax_mid.scatter(x[~rewarded], y_choice[~rewarded], s=26, facecolor="white", edgecolor=ps.DARK, linewidth=1.2,
                   zorder=4, clip_on=False)
    ax_mid.text(n + 5, 1.18, "Right", va="center", ha="left", fontsize=ps.FS_TICK, color=ps.DARK, clip_on=False)
    ax_mid.text(n + 5, -0.18, "Left", va="center", ha="left", fontsize=ps.FS_TICK, color=ps.DARK, clip_on=False)
    ax_mid.set_ylim(-0.32, 1.32)
    ax_mid.set_yticks([0, 0.5, 1.0])
    ax_mid.set_yticklabels(["0", "0.5", "1"])
    ax_mid.set_ylabel("Rolling accuracy\n(5 trials)")
    ax_mid.tick_params(axis="x", labelbottom=False, length=0)
    ax_mid.spines["bottom"].set_visible(False)
    handles_mid = [
        Line2D([], [], marker="o", linestyle="none", markersize=9, markerfacecolor=ps.DARK, markeredgecolor=ps.DARK,
               label="Rewarded"),
        Line2D([], [], marker="o", linestyle="none", markersize=9, markerfacecolor="white", markeredgecolor=ps.DARK,
               markeredgewidth=1.5, label="Unrewarded"),
    ]
    # sits between the "Right" and "Left" marker-row labels, to the right of the accuracy axes
    ax_mid.legend(handles=handles_mid, loc="center left", bbox_to_anchor=(1.0, 0.5), ncol=1, handletextpad=0.3,
                  labelspacing=0.5, title="Choice", alignment="left")

    # Row 3 -- 7-state strip (one patch per run of identical state)
    for start, length, state in _runs(d["Behavioral_State"]):
        ax_state.barh(0, length, left=start - 0.5, height=1.0, color=color_of(state), linewidth=0)
    for t in transitions:
        ax_state.axvline(t - 0.5, color="white", linestyle="--", linewidth=ps.LW_THIN, zorder=3)
    ax_state.set_ylim(-0.5, 0.5)
    ax_state.set_yticks([])
    ax_state.set_ylabel("State", labelpad=14)
    ax_state.set_xlabel("Trial")
    ax_state.set_xlim(-0.5, n - 0.5)
    ax_state.set_xticks(np.arange(0, n + 1, 100))
    for s in ("top", "right", "left"):
        ax_state.spines[s].set_visible(False)

    present = set(d["Behavioral_State"])
    handles = [Patch(color=color_of(s), label=DISPLAY[s]) for s in STATES_7_INTERNAL if s in present]
    ax_state.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.9), ncol=4, columnspacing=1.4,
                    handlelength=1.4, handletextpad=0.5)
    finish(fig, out)
    return {"animal": animal, "n_trials": int(n), "n_blocks": int(len(np.unique(blocks))),
            "states_present": sorted(present)}


# -----------------------------------------------------------------------------
# S1_05 -- K-means PCA scatter (Fig 6b)
# -----------------------------------------------------------------------------
def fig_s1_05(test_df, summary, seed, out, subsample_threshold_mb=8.0):
    explained = summary["pca_explained_variance"]
    rng = np.random.default_rng(seed)
    d = test_df.copy()
    for col in ("PC1", "PC2", "PC3"):
        d[f"{col}_j"] = d[col] + rng.normal(0, 0.03, len(d))        # same sigma=0.03 jitter as Fig 6b
    d = d.iloc[rng.permutation(len(d))].reset_index(drop=True)      # random draw order so no cluster paints over another
    colors = d["KMeans_State"].map(lambda s: ps.STATE_COLORS[DISPLAY_V3.get(s, s)] if DISPLAY_V3.get(s, s) in ps.STATE_COLORS else "#dddddd")

    def _draw(d, colors):
        fig, (axL, axR) = plt.subplots(1, 2, figsize=(12, 5.9))
        for ax, ycol, ylab in ((axL, "PC2_j", f"PC2 ({explained[1] * 100:.1f}% variance)"),
                               (axR, "PC3_j", f"PC3 ({explained[2] * 100:.1f}% variance)")):
            ax.axhline(0, color=ps.LIGHT_GREY, linestyle="--", linewidth=1, zorder=1)
            ax.axvline(0, color=ps.LIGHT_GREY, linestyle="--", linewidth=1, zorder=1)
            ax.scatter(d["PC1_j"], d[ycol], c=colors, s=11, alpha=0.55, linewidths=0, zorder=2)
            ax.set_xlabel(f"PC1 ({explained[0] * 100:.1f}% variance)")
            ax.set_ylabel(ylab)
        handles = [Line2D([], [], marker="o", linestyle="none", markersize=11,
                          color=ps.STATE_COLORS[DISPLAY_V3[c]], label=DISPLAY_V3[c]) for c in CLASSES_V3]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=4, columnspacing=1.6,
                   handletextpad=0.3)
        fig.suptitle(f"K-means clusters recover the states  (ARI train {summary['ari_train']:.2f}, "
                     f"test {summary['ari_test']:.2f})", y=1.0, fontsize=ps.FS_TITLE, fontweight="bold")
        fig.subplots_adjust(top=0.78, bottom=0.2, wspace=0.3)
        fig.text(0.99, 0.0, f"n = {len(d):,} held-out trials, {summary['n_test_sessions']} sessions",
                 ha="right", va="top", fontsize=ps.FS_TICK, color=ps.GREY)
        return fig

    fig = _draw(d, colors)
    finish(fig, out)
    subsampled = None
    if out.stat().st_size / 1e6 > subsample_threshold_mb:
        n_keep = int(len(d) * subsample_threshold_mb / (out.stat().st_size / 1e6) * 0.9)
        keep = rng.choice(len(d), size=n_keep, replace=False)
        fig = _draw(d.iloc[keep], colors.iloc[keep])
        finish(fig, out)
        subsampled = n_keep
    return {"n_points_plotted": int(subsampled or len(d)), "n_test_trials": int(len(d)),
            "subsampled_for_rendering": subsampled is not None,
            "kmeans_vs_rule_agreement": float((d["KMeans_State"] == d["Behavioral_State_v3"]).mean())}


# -----------------------------------------------------------------------------
# S1_06 -- stacked occupancy per animal (Fig 7h)
# -----------------------------------------------------------------------------
def fig_s1_06(occupancy_h, n_by_animal, out):
    fig, ax = plt.subplots(figsize=(9.5, 6.8))
    animals = list(occupancy_h.index)
    x = np.arange(len(animals))
    bottoms = np.zeros(len(animals))
    for state in STATES_7_INTERNAL:
        vals = occupancy_h[state].values
        ax.bar(x, vals, bottom=bottoms, color=color_of(state), width=0.66, edgecolor="white", linewidth=1.5,
               label=DISPLAY[state])
        for xi, (v, b) in enumerate(zip(vals, bottoms)):
            if v >= 9:
                ax.text(xi, b + v / 2, f"{v:.0f}", ha="center", va="center", fontsize=ps.FS_ANNOT, color="white",
                        fontweight="bold")
        bottoms += vals
    for xi, a in enumerate(animals):
        ax.text(xi, 101.5, f"n = {n_by_animal[a]:,}", ha="center", va="bottom", fontsize=ps.FS_TICK, color=ps.GREY)
    ax.set_xticks(x)
    ax.set_xticklabels(animals)
    ax.set_ylabel("% of trials")
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlim(-0.6, len(animals) - 0.4)
    ax.tick_params(axis="x", length=0)
    ax.set_title("State occupancy per animal", loc="left", pad=28)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc="upper left", bbox_to_anchor=(1.01, 1.0), handlelength=1.3,
              handletextpad=0.5, labelspacing=0.6)
    finish(fig, out)


# -----------------------------------------------------------------------------
# S1_07a -- win-stay / lose-switch by state (Fig 7e)
# -----------------------------------------------------------------------------
def fig_s1_07a(wsls, out):
    win = wsls["win_summary"].set_index("Behavioral_State")
    lose = wsls["lose_summary"].set_index("Behavioral_State")
    win_an, lose_an = wsls["win_animal"], wsls["lose_animal"]
    states = STATES_7_INTERNAL
    x = np.arange(len(states))
    w = 0.36
    fig, ax = plt.subplots(figsize=(11.5, 6.4))
    ax.axhline(0.5, color=ps.GREY, linestyle="--", linewidth=ps.LW_THIN, zorder=1)
    ax.bar(x - w / 2, [win.loc[s, "mean"] for s in states], w, yerr=[win.loc[s, "sem"] for s in states],
           color=ps.DARK, edgecolor="white", linewidth=1.5, capsize=4, error_kw={"elinewidth": 1.5, "ecolor": ps.DARK},
           label="Win-stay", zorder=2)
    ax.bar(x + w / 2, [lose.loc[s, "mean"] for s in states], w, yerr=[lose.loc[s, "sem"] for s in states],
           color=ps.LIGHT_GREY, edgecolor="white", linewidth=1.5, capsize=4,
           error_kw={"elinewidth": 1.5, "ecolor": ps.DARK}, label="Lose-switch", zorder=2)
    offsets = {a: o for a, o in zip(ANIMAL_ORDER, np.linspace(-0.09, 0.09, len(ANIMAL_ORDER)))}
    for i, s in enumerate(states):
        wa = win_an[win_an["Behavioral_State"] == s]
        la = lose_an[lose_an["Behavioral_State"] == s]
        ax.scatter([i - w / 2 + offsets[a] for a in wa["Animal_Name"]], wa["win_stay"], s=42, facecolor="white",
                   edgecolor="black", linewidth=1.2, zorder=4)
        ax.scatter([i + w / 2 + offsets[a] for a in la["Animal_Name"]], la["lose_switch"], s=42, facecolor="white",
                   edgecolor="black", linewidth=1.2, zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels([short_of(s) for s in states])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Probability")
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_title("Win-stay and lose-switch by state", loc="left", pad=14)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], marker="o", linestyle="none", markersize=8, markerfacecolor="white",
                          markeredgecolor="black", markeredgewidth=1.2, label="Animal (n = 5)"))
    ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.0, 1.02), ncol=3, columnspacing=1.4,
              handletextpad=0.5)
    finish(fig, out)


# -----------------------------------------------------------------------------
# S1_07b -- violation rate by state (Fig 7f)
# -----------------------------------------------------------------------------
def fig_s1_07b(session_viol, animal_viol, summary_viol, out, seed=42):
    states = STATES_7_INTERNAL
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(figsize=(11.5, 6.4))
    ax.axhline(0.5, color=ps.GREY, linestyle="--", linewidth=ps.LW_THIN, zorder=1)
    summ = summary_viol.set_index("Behavioral_State")
    for i, s in enumerate(states):
        sdf = session_viol[session_viol["Behavioral_State"] == s]
        jitter = rng.uniform(-0.24, 0.24, size=len(sdf))
        ax.scatter(i + jitter, sdf["violation_rate"], s=28, color=color_of(s), alpha=0.35, linewidths=0, zorder=2)
        ax.hlines(summ.loc[s, "mean"], i - 0.3, i + 0.3, color="black", linewidth=2.5, zorder=3)
        adf = animal_viol[animal_viol["Behavioral_State"] == s]
        ax.scatter(np.full(len(adf), i), adf["violation_rate"], s=95, facecolor="black", edgecolor="white",
                   linewidth=1.5, zorder=4)
    ax.set_xticks(range(len(states)))
    ax.set_xticklabels([short_of(s) for s in states])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Q-value violation rate")
    ax.set_ylim(-0.03, 1.03)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlim(-0.6, len(states) - 0.4)
    ax.set_title("Choices against the Q-value, by state", loc="left", pad=56)
    n_sessions = session_viol["Session_ID"].nunique()
    handles = [
        Line2D([], [], marker="o", linestyle="none", markersize=8, color=ps.GREY, alpha=0.6,
               label=f"Session (n = {n_sessions})"),
        Line2D([], [], marker="o", linestyle="none", markersize=11, markerfacecolor="black", markeredgecolor="white",
               label="Animal mean (n = 5)"),
        Line2D([], [], color="black", linewidth=2.5, label="Mean of animals"),
    ]
    # legend in its own row between title and axes (session dots reach 1.0, so nothing may sit inside the axes)
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, columnspacing=1.4,
              handletextpad=0.5, borderaxespad=0.2)
    finish(fig, out)


# -----------------------------------------------------------------------------
# S1_07c -- lose-switch x Q-alignment state space (Fig 7b)
# -----------------------------------------------------------------------------
def fig_s1_07c(summary_align, summary_ls, out):
    align = summary_align.set_index("Behavioral_State")
    ls = summary_ls.set_index("Behavioral_State")
    fig, ax = plt.subplots(figsize=(10, 6.8))
    for s in STATES_7_INTERNAL:
        ax.errorbar(ls.loc[s, "mean"], align.loc[s, "mean"], xerr=ls.loc[s, "sem"], yerr=align.loc[s, "sem"],
                    fmt="o", color=color_of(s), markersize=16, markeredgecolor="black", markeredgewidth=1.2,
                    capsize=5, elinewidth=2, ecolor=color_of(s), label=DISPLAY[s], zorder=3)
    xs = ls.loc[STATES_7_INTERNAL]
    ys = align.loc[STATES_7_INTERNAL]
    ax.set_xlim((xs["mean"] - xs["sem"]).min() - 0.04, (xs["mean"] + xs["sem"]).max() + 0.04)
    ax.set_ylim(min(0, (ys["mean"] - ys["sem"]).min() - 0.04), (ys["mean"] + ys["sem"]).max() + 0.06)
    ax.set_xlabel("Lose-switch probability")
    ax.set_ylabel("Q-value alignment")
    ax.set_title("States in lose-switch × Q-alignment space", loc="left", pad=14)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), title="Mean ± SEM\nn = 5 animals", alignment="left",
              handletextpad=0.4, labelspacing=0.7)
    finish(fig, out)


# -----------------------------------------------------------------------------
# S1_08 -- 5x5 transition matrix (Fig 7d)
# -----------------------------------------------------------------------------
def fig_s1_08(probs, counts, states, out):
    n = len(states)
    # single-hue sequential ramp; starts just off-white so 0.00 cells still read as cells against the page
    cmap = LinearSegmentedColormap.from_list("poster_seq", ["#eef0f2", ps.DARK])
    fig, ax = plt.subplots(figsize=(9.5, 7.6))
    im = ax.imshow(probs, cmap=cmap, vmin=0, vmax=1, aspect="equal")
    for i in range(n):
        for j in range(n):
            v = probs[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=ps.FS_LABEL,
                    color="white" if (v > 0.45 or i == j) else ps.DARK, fontweight="bold" if i == j else "normal")
    for k in range(n + 1):
        ax.axhline(k - 0.5, color="white", linewidth=2)
        ax.axvline(k - 0.5, color="white", linewidth=2)
    labels = [short_of(s) for s in states]
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.tick_params(length=0)
    ax.set_xlabel("To state (next trial)")
    ax.set_ylabel("From state")
    for s in ax.spines.values():
        s.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("P(transition)")
    cbar.outline.set_visible(False)
    ax.set_title("Trial-to-trial state transitions", loc="left", pad=14)
    ax.text(1.0, -0.185, f"n = {int(counts.sum()):,} trial pairs, pooled", transform=ax.transAxes, ha="right",
            va="top", fontsize=ps.FS_TICK, color=ps.GREY)
    finish(fig, out)


# =============================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    ap.add_argument("--rebuild", action="store_true", help="ignore cached intermediates")
    args = ap.parse_args()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    config = load_config()
    st_cfg, f7_cfg = config["state_taxonomy"], config["fig7"]
    seed = st_cfg["train_test_split"]["seed"]

    # ---- data path -----------------------------------------------------------
    df = build_classified_df(args.snapshot, config, args.rebuild)
    test_df, km_summary = run_kmeans(df, config, args.rebuild)
    params, df_valid = run_sticky_q(df, config, args.rebuild)

    animal_df = df[df["Animal_Name"] == f7_cfg["representative_animal"]]
    example_id = reversal_alignment.pick_representative_session(animal_df, min_trials=150)
    n_example = int((animal_df["Session_ID"] == example_id).sum())
    log(f"example session: {example_id} ({n_example} trials)")

    S7 = state_classifier.STATES_V7_ALL
    _, _, summary_align = sx7.q_value_alignment_by_state(df_valid, S7, min_valid_trials=f7_cfg["q_alignment_min_valid_trials"])
    _, _, summary_ls = sx7.lose_switch_probability_by_state(df, S7, min_trials=f7_cfg["lose_switch_min_trials_per_state_session"])
    probs_d, counts_d = sx7.pooled_transition_matrix(df, f7_cfg["states_transition_matrix"])
    wsls = sx7.win_stay_lose_switch_by_state(df, S7, min_trials=f7_cfg["win_stay_lose_switch_min_trials_per_state_session"])
    session_viol, animal_viol, summary_viol = sx7.violation_rate_by_state(df_valid, S7)
    occupancy_h = sx7.state_occupancy_by_animal(df, S7, animal_order=ANIMAL_ORDER)
    n_by_animal = df[df["Behavioral_State"].isin(S7)].groupby("Animal_Name").size().to_dict()

    mismatches = compare_to_manifests(df, km_summary, example_id, n_example, probs_d, wsls, summary_viol,
                                      summary_align, summary_ls, occupancy_h)
    if mismatches:
        log("MISMATCHES vs values manifests:\n  " + "\n  ".join(mismatches))
    else:
        log("all recomputed numbers match Fig6.json / Fig7.json")

    # ---- figures ---------------------------------------------------------------
    info_03 = fig_s1_03(df, example_id, FIG_DIR / "S1_03_example_session.svg")
    info_05 = fig_s1_05(test_df, km_summary, seed, FIG_DIR / "S1_05_kmeans_pca.svg")
    fig_s1_06(occupancy_h, n_by_animal, FIG_DIR / "S1_06_occupancy_per_animal.svg")
    fig_s1_07a(wsls, FIG_DIR / "S1_07a_win_stay_lose_switch.svg")
    fig_s1_07b(session_viol, animal_viol, summary_viol, FIG_DIR / "S1_07b_violation_rate.svg")
    fig_s1_07c(summary_align, summary_ls, FIG_DIR / "S1_07c_state_space.svg")
    fig_s1_08(probs_d, counts_d, f7_cfg["states_transition_matrix"], FIG_DIR / "S1_08_transition_matrix.svg")

    # ---- manifest ---------------------------------------------------------------
    dist = df["Behavioral_State"].value_counts().to_dict()
    n_states_trials = int(sum(dist.get(s, 0) for s in S7))
    snapshot_src = str(args.snapshot)
    fig6_src, fig7_src = str(MANIFEST_FIG6), str(MANIFEST_FIG7)
    pipeline_src = str(FPP_DIR / "src")
    common_caveats = ([f"Recomputed value differs from the pipeline manifest: {m}" for m in mismatches]
                      if mismatches else ["All recomputed numbers match Fig6.json / Fig7.json to 1e-4."])
    win = wsls["win_summary"].set_index("Behavioral_State")
    lose = wsls["lose_summary"].set_index("Behavioral_State")
    viol = summary_viol.set_index("Behavioral_State")
    al = summary_align.set_index("Behavioral_State")
    lsb = summary_ls.set_index("Behavioral_State")

    figures = [
        {
            "file": str(FIG_DIR / "S1_03_example_session.svg"), "id": "S1_03",
            "title": "Representative 2-ABT session colored by the 7 states",
            "description": (f"One Knuckles 80-20 session ({info_03['n_trials']} trials, {info_03['n_blocks']} blocks; the session "
                            "Fig 7a uses, chosen by the pipeline's rule 'first Knuckles session with > 150 trials'). Rows: which "
                            "side carried the 80 % option per block; the 5-trial rolling accuracy the classifier consumes, with "
                            "every choice marked (filled = rewarded, hollow = unrewarded; Right/Left rows); and the trial-by-trial "
                            "classify_state_v7 state strip. Dashed lines mark block reversals."),
            "data_sources": [snapshot_src, pipeline_src, fig7_src],
            "key_numbers": [f"session {example_id}, {n_example} trials (Fig7.json panel_a_example_session)",
                            f"states present: {', '.join(DISPLAY[s] for s in STATES_7_INTERNAL if s in info_03['states_present'])}"],
            "caveats": common_caveats + [
                "'Rolling accuracy' is the pipeline's reward-based Rolling_Accuracy (5-trial mean of Outcome_Binary, "
                "min 3 trials), i.e. the exact feature classify_state_v7 uses; the manuscript's Fig 7a legend calls it "
                "rolling accuracy.",
                "Choice/outcome markers are an addition to the manuscript's 3-row Fig 7a (they follow Fig 6a's marker convention)."],
            "size_in": SIZES["S1_03_example_session"],
        },
        {
            "file": str(FIG_DIR / "S1_05_kmeans_pca.svg"), "id": "S1_05",
            "title": "K-means recovers the states (PCA of the held-out test set)",
            "description": (f"PC1 vs PC2 and PC1 vs PC3 of the 4 standardized classifier features (Signed_Deviation, "
                            f"Choice_Deviation, Rolling_Accuracy, Rolling_Switch_Rate), PCA and K-means (K = 4) fit on the "
                            f"{km_summary['n_train_sessions']}-session training split and projected onto the "
                            f"{km_summary['n_test_sessions']}-session held-out test split (n = {info_05['n_test_trials']:,} trials). "
                            "Points are colored by K-means cluster, Hungarian-matched to the 4 rule-based states "
                            "(Exploitation = internal 'Engaged', merged Exploration, Left Bias, Right Bias). Gaussian jitter sigma = 0.03 "
                            "as in Fig 6b."),
            "data_sources": [snapshot_src, pipeline_src, fig6_src],
            "key_numbers": [f"ARI train {km_summary['ari_train']:.3f}, test {km_summary['ari_test']:.3f} (Fig6.json kmeans)",
                            "PCA variance PC1/PC2/PC3 = " + "/".join(f"{v * 100:.1f}%" for v in km_summary["pca_explained_variance"]) + " (Fig6.json)",
                            f"n train / test trials = {km_summary['n_train_trials']:,} / {km_summary['n_test_trials']:,}",
                            f"trial-level agreement K-means cluster vs rule-based v3 label = {info_05['kmeans_vs_rule_agreement']:.3f}"],
            "caveats": common_caveats + [
                f"All {info_05['n_test_trials']:,} held-out trials are plotted (Fig 6b itself draws a 30-trial-per-session "
                f"subsample of the same test set); SVG stayed under 8 MB so no rendering subsample was needed"
                + ("" if not info_05["subsampled_for_rendering"] else f" -- CORRECTION: subsampled to {info_05['n_points_plotted']:,} points for rendering") + ".",
                "Colored by K-means cluster identity (as the manuscript's Fig 6b legend states); the pipeline's own "
                "plot_kmeans_pca_scatter colors the same points by the rule-based Behavioral_State_v3 label instead.",
                "Fig 6's merged 'Exploration' state uses the Directed Exploration color (#f39c12) per poster_style."],
            "size_in": SIZES["S1_05_kmeans_pca"],
        },
        {
            "file": str(FIG_DIR / "S1_06_occupancy_per_animal.svg"), "id": "S1_06",
            "title": "State occupancy per animal (7 states, stacked)",
            "description": ("Percent of each animal's classified trials in each of the 7 states (Unknown trials excluded from the "
                            "denominator), pooled over that animal's sessions; segments >= 9 % are labeled. Animals ordered "
                            "Fiona, Knuckles, Sonic, Sunflower, Zazu; n trials per animal above each bar."),
            "data_sources": [snapshot_src, pipeline_src, fig7_src],
            "key_numbers": [f"{a}: " + ", ".join(f"{DISPLAY[s]} {occupancy_h.loc[a, s]:.1f}%" for s in STATES_7_INTERNAL)
                            for a in ANIMAL_ORDER] + [f"n classified trials = {n_states_trials:,} (Unknown = {dist.get('Unknown', 0)})"],
            "caveats": common_caveats + ["Stacking order follows poster_style.STATES_7 (Exploitation at the bottom, Adaptation "
                                         "states on top), not Fig 7h's internal order."],
            "size_in": SIZES["S1_06_occupancy_per_animal"],
        },
        {
            "file": str(FIG_DIR / "S1_07a_win_stay_lose_switch.svg"), "id": "S1_07a",
            "title": "Win-stay and lose-switch probability by state",
            "description": ("Per state: P(stay | previous same-state trial rewarded) and P(switch | previous same-state trial "
                            "unrewarded), computed per animal on that animal's state-filtered trial sequence (pipeline "
                            "win_stay_lose_switch_by_state, min 3 trials per animal/bucket). Bars = mean +/- SEM across 5 animals; "
                            "open circles = individual animals; dashed line = 0.5."),
            "data_sources": [snapshot_src, pipeline_src, fig7_src],
            "key_numbers": [f"win-stay {DISPLAY[s]} {win.loc[s, 'mean']:.3f} +/- {win.loc[s, 'sem']:.3f}" for s in STATES_7_INTERNAL]
                           + [f"lose-switch {DISPLAY[s]} {lose.loc[s, 'mean']:.3f} +/- {lose.loc[s, 'sem']:.3f}" for s in STATES_7_INTERNAL],
            "caveats": common_caveats + ["Lose-switch here (Fig 7e definition: previous trial within the state-filtered sequence) "
                                         "differs from S1_07c's x-axis (Fig 7b definition: next chronological trial after a loss)."],
            "size_in": SIZES["S1_07a_win_stay_lose_switch"],
        },
        {
            "file": str(FIG_DIR / "S1_07b_violation_rate.svg"), "id": "S1_07b",
            "title": "Q-value violation rate by state",
            "description": ("Fraction of trials on which the animal chose the option with the lower fitted sticky-Q value "
                            "(ties excluded), per state. Light dots = sessions (jittered), black circles = animal means, black bar = "
                            "mean of the 5 animal means; dashed line = 0.5. Q-values from the per-animal sticky Q-learning fit "
                            "(alpha, beta, kappa) run forward within session."),
            "data_sources": [snapshot_src, pipeline_src, fig7_src],
            "key_numbers": [f"{DISPLAY[s]} {viol.loc[s, 'mean']:.3f} +/- {viol.loc[s, 'sem']:.3f}" for s in STATES_7_INTERNAL]
                           + [f"sticky-Q params {r.animal}: alpha {r.alpha:.3f}, beta {r.beta:.3f}, kappa {r.kappa:.3f}" for r in params.itertuples()],
            "caveats": common_caveats,
            "size_in": SIZES["S1_07b_violation_rate"],
        },
        {
            "file": str(FIG_DIR / "S1_07c_state_space.svg"), "id": "S1_07c",
            "title": "States in lose-switch x Q-alignment space",
            "description": ("Each state placed by its lose-switch probability (x: P(next trial switches | this trial unrewarded), "
                            "per session then per animal) and its Q-value alignment (y: P(right | Q_right > Q_left) - P(right | "
                            "Q_left > Q_right), per session then per animal). Error bars = SEM across 5 animals in both directions."),
            "data_sources": [snapshot_src, pipeline_src, fig7_src],
            "key_numbers": [f"{DISPLAY[s]}: lose-switch {lsb.loc[s, 'mean']:.3f} +/- {lsb.loc[s, 'sem']:.3f}, alignment "
                            f"{al.loc[s, 'mean']:.3f} +/- {al.loc[s, 'sem']:.3f}" for s in STATES_7_INTERNAL],
            "caveats": common_caveats + ["Random Exploration's alignment SEM is wide (+/- 0.056 around 0.069); Left and Right Bias "
                                         "overlap near (0.45, 0.12) -- identified by color + legend."],
            "size_in": SIZES["S1_07c_state_space"],
        },
        {
            "file": str(FIG_DIR / "S1_08_transition_matrix.svg"), "id": "S1_08",
            "title": "Trial-to-trial transition matrix (5 non-adapting states)",
            "description": ("Row-normalized P(state on trial t+1 | state on trial t) over all consecutive trial pairs within a "
                            "session in which both trials are one of the 5 non-adapting states, pooled across animals and "
                            f"sessions (n = {int(counts_d.sum()):,} pairs). Single-hue sequential colormap; cells annotated to 2 decimals, "
                            "diagonal in bold."),
            "data_sources": [snapshot_src, pipeline_src, fig7_src],
            "key_numbers": [f"self-transition {DISPLAY[s]} {probs_d[i, i]:.3f}" for i, s in enumerate(STATES_5_INTERNAL)]
                           + [f"Random -> Directed {probs_d[2, 1]:.3f}; Directed -> Exploit {probs_d[1, 0]:.3f}; Left <-> Right Bias direct = {probs_d[3, 4]:.3f} / {probs_d[4, 3]:.3f}"],
            "caveats": common_caveats + ["Pooled across animals (as the manuscript's Fig 7d legend specifies), not per-animal averaged.",
                                         "Fig 7d uses a diverging RdBu_r colormap; replaced here with a white -> dark sequential ramp "
                                         "because the quantity is a probability."],
            "size_in": SIZES["S1_08_transition_matrix"],
        },
    ]
    manifest = {
        "figures": figures,
        "scripts": [str(SECTION_DIR / "build_section1_core.py")],
        "not_built": [],
        "notes": (f"Data path = Fig6.ipynb / Fig7.ipynb via Final_Paper_Pipeline/src on the 80-20 snapshot "
                  f"({len(df):,} trials, {df['Session_ID'].nunique()} sessions, 5 animals). "
                  f"State distribution: " + ", ".join(f"{k} {v:,}" for k, v in sorted(dist.items(), key=lambda kv: -kv[1])) + ". "
                  + ("Mismatches vs manifests: " + "; ".join(mismatches) if mismatches else "All checked numbers reproduce Fig6.json/Fig7.json.")
                  + f" Intermediates cached in {CACHE_DIR}."),
    }
    (SECTION_DIR / "manifest_core.json").write_text(json.dumps(manifest, indent=2))
    log(f"wrote {SECTION_DIR / 'manifest_core.json'}")


if __name__ == "__main__":
    main()
