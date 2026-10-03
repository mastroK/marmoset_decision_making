"""Section 1 (marmoset) -- reward-predictability figures S1_09, S1_10, S1_11.

S1_09  Fig 8 panel c at poster scale: per-state proportion of non-Adaptation
       trials, 80-20 vs 100-0, paired per animal (n = 5), paired t-test stars.
S1_10  State occupancy across 100-0 -> 90-10 -> 80-20 (5-state classifier, uncued
       sessions) from analyses/RA6_9010_vs_8020/occupancy_marmoset.csv.
S1_11  Fig 8 panel e at poster scale: P(switch) vs consecutive losses within
       Exploitation, 80-20 vs 100-0.

S1_09 / S1_11 follow Final_Paper_Pipeline/notebooks/Fig8.ipynb's data path
exactly (load_snapshot -> state_features.build_state_features_df ->
classify_state_v7 for 80-20; cross_condition.build_100_0_features_df ->
classify_state_v7 for 100-0; cross_condition.compare_state_proportions and
cross_condition.switch_vs_consecutive_losses), importing the pipeline's own
code, and are checked against outputs/values_manifests/Fig8.json.

Run:  python build_section1_predictability.py [--fpp DIR] [--ra6-dir DIR] [--only S1_09 ...]
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

POSTER_DIR = "/Users/kevinmastro/Documents/Github/marmoset_decision_making/analyses/poster_2026_states_lifespan"
sys.path.insert(0, POSTER_DIR)
import poster_style as ps  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures")
REPO = "/Users/kevinmastro/Documents/Github/marmoset_decision_making"
DEFAULT_FPP = os.path.join(REPO, "Final_Paper_Pipeline")
DEFAULT_RA6 = os.path.join(REPO, "analyses", "RA6_9010_vs_8020")

STATE_DISPLAY = {
    "Exploit": "Exploitation",
    "Directed Exploration": "Directed\nexploration",
    "Random Exploration": "Random\nexploration",
    "Left Bias": "Left bias",
    "Right Bias": "Right bias",
    "Exploitation": "Exploitation",
}
COL_80 = ps.COND_COLORS["80-20"]
COL_100 = ps.COND_COLORS["100-0"]
MK_80, MK_100 = "o", "s"


def sig_label(p):
    if p is None or np.isnan(p):
        return "n.d."
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


# =============================================================================
# Fig 8 data path (Fig8.ipynb cells 3 and 5, verbatim logic)
# =============================================================================
def build_fig8_frames(fpp):
    sys.path.insert(0, fpp)
    from src.io.load_snapshots import load_config, load_snapshot
    from src.features import state_features
    from src.behavior_metrics import state_classifier, cross_condition

    config = load_config(os.path.join(fpp, "config.yaml"))
    cfg = config["fig8"]
    st_cfg = config["state_taxonomy"]
    animals = cfg["overlapping_animals"]

    # ---- 80-20 side
    df_80_raw = load_snapshot(config, cfg["input_files"]["reversal_80_20_2abt"])
    df_80_full = state_features.build_state_features_df(
        df_80_raw, st_cfg["task_type"], st_cfg["prob_condition"], cfg["rolling_window"]
    )
    df_80 = df_80_full[df_80_full["Animal_Name"].isin(animals)].copy()
    block_labels_80 = state_classifier.label_block_adaptation_speed(
        df_80, st_cfg["adaptation_window"], st_cfg["adaptation_fast_accuracy_threshold"]
    )
    adaptation_labels_80 = state_classifier.compute_adaptation_labels(
        df_80, st_cfg["adaptation_window"], st_cfg["adaptation_fast_accuracy_threshold"],
        block_labels=block_labels_80,
    )
    classify_v7 = functools.partial(
        state_classifier.classify_state_v7, adaptation_labels=adaptation_labels_80,
        config=st_cfg["classify_updated"],
    )
    df_80["Behavioral_State"] = df_80.apply(classify_v7, axis=1)

    # ---- 100-0 side
    df_100_raw = load_snapshot(config, cfg["input_files"]["reversal_100_0_raw"])
    df_100 = cross_condition.build_100_0_features_df(
        df_100_raw, animals, set(cfg["reversal_locations"]), cfg["rolling_window"]
    )
    block_labels_100 = state_classifier.label_block_adaptation_speed(
        df_100, st_cfg["adaptation_window"], st_cfg["adaptation_fast_accuracy_threshold"]
    )
    adaptation_labels_100 = state_classifier.compute_adaptation_labels(
        df_100, st_cfg["adaptation_window"], st_cfg["adaptation_fast_accuracy_threshold"],
        block_labels=block_labels_100,
    )
    classify_v7_100 = functools.partial(
        state_classifier.classify_state_v7, adaptation_labels=adaptation_labels_100,
        config=st_cfg["classify_updated"],
    )
    df_100["Behavioral_State"] = df_100.apply(classify_v7_100, axis=1)

    info = {
        "n_trials_80_20": int(len(df_80)), "n_sessions_80_20": int(df_80["Session_ID"].nunique()),
        "n_trials_100_0": int(len(df_100)), "n_pseudo_sessions_100_0": int(df_100["Session_ID"].nunique()),
        "animals": list(animals),
    }
    return df_80, df_100, cfg, animals, info, cross_condition


# =============================================================================
# S1_09 -- Fig 8c at poster scale
# =============================================================================
def build_s1_09(proportions, states, out_path, n_animals):
    fig, axes = plt.subplots(1, len(states), figsize=(12.0, 5.6))
    fig.subplots_adjust(left=0.09, right=0.99, top=0.76, bottom=0.30, wspace=0.55)
    x = np.array([0, 1])
    for ax, state in zip(axes, states):
        r = proportions[state]
        v80, v100 = np.asarray(r["values_80_20"]), np.asarray(r["values_100_0"])
        for i in range(len(v80)):
            ax.plot(x, [v80[i], v100[i]], color=ps.LIGHT_GREY, lw=2.0, zorder=1)
        ax.scatter(np.full(len(v80), 0), v80, marker=MK_80, s=130, color=COL_80, edgecolors="white",
                   linewidths=1.0, zorder=3)
        ax.scatter(np.full(len(v100), 1), v100, marker=MK_100, s=130, color=COL_100, edgecolors="white",
                   linewidths=1.0, zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels(["80-20", "100-0"])
        for lab, c in zip(ax.get_xticklabels(), (COL_80, COL_100)):
            lab.set_color(c)
            lab.set_fontweight("bold")
        ax.set_xlim(-0.5, 1.5)
        ymax = max(v80.max(), v100.max())
        ax.set_ylim(0, ymax * 1.18)
        ax.set_title(STATE_DISPLAY[state], pad=34, fontsize=ps.FS_LABEL, linespacing=1.0)
        ax.text(0.5, 1.02, sig_label(r["p"]), transform=ax.transAxes, ha="center", va="bottom",
                fontsize=ps.FS_LABEL, fontweight="bold" if r["p"] < 0.05 else "normal",
                color=ps.DARK if r["p"] < 0.05 else ps.GREY)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4, steps=[1, 2, 5, 10]))
        ps.despine(ax)
    axes[0].set_ylabel("Proportion of trials")
    fig.suptitle("State occupancy, 80-20 vs 100-0 (excluding Adaptation trials)", fontsize=ps.FS_TITLE,
                 fontweight="bold", y=0.985)
    handles = [
        Line2D([0], [0], marker=MK_80, ms=12, color="none", markerfacecolor=COL_80, label="80-20 (probabilistic)"),
        Line2D([0], [0], marker=MK_100, ms=12, color="none", markerfacecolor=COL_100, label="100-0 (deterministic)"),
        Line2D([0], [0], color=ps.LIGHT_GREY, lw=2, label=f"one line per animal (n = {n_animals})"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.065), ncol=3, frameon=False,
               fontsize=ps.FS_LEGEND, columnspacing=1.6, handletextpad=0.4)
    fig.text(0.5, 0.01, "paired t-test across animals: * p < 0.05, ** p < 0.01, *** p < 0.001", ha="center",
             va="bottom", fontsize=ps.FS_ANNOT, color=ps.GREY)
    ps.save(fig, out_path)
    plt.close(fig)
    ps.assert_text_is_text(out_path)


# =============================================================================
# S1_10 -- occupancy across reward probability (RA6 CSV)
# =============================================================================
def build_s1_10(occ_csv, out_path):
    occ = pd.read_csv(occ_csv)
    conds = ps.COND_ORDER_MARMOSET
    states = ps.STATES_5
    animals = [a for a in ps.MARMOSET_COHORT if a in set(occ["Animal_Name"])]
    assert set(occ["Animal_Name"]) == set(animals), set(occ["Animal_Name"])

    fig, axes = plt.subplots(1, len(states), figsize=(12.0, 6.4))
    fig.subplots_adjust(left=0.09, right=0.99, top=0.76, bottom=0.28, wspace=0.55)
    x = np.arange(len(conds))
    means = {}
    for ax, state in zip(axes, states):
        mat = np.full((len(animals), len(conds)), np.nan)
        for i, a in enumerate(animals):
            for j, c in enumerate(conds):
                sel = occ[(occ["Animal_Name"] == a) & (occ["prob_Condition"] == c)]
                if len(sel):
                    mat[i, j] = float(sel[state].iloc[0])
            ax.plot(x, mat[i], marker="o", ms=8, lw=1.8, color=ps.MARMOSET_COLORS[a], alpha=0.85, zorder=2)
        m = np.nanmean(mat, axis=0)
        sem = np.nanstd(mat, axis=0, ddof=1) / np.sqrt(np.sum(~np.isnan(mat), axis=0))
        ax.errorbar(x, m, yerr=sem, color="black", lw=3.0, marker="o", ms=10, capsize=6, capthick=2.5,
                    elinewidth=2.5, zorder=4)
        means[state] = {c: {"mean": float(m[j]), "sem": float(sem[j])} for j, c in enumerate(conds)}
        ax.set_xticks(x)
        ax.set_xticklabels(conds, rotation=40, ha="right", rotation_mode="anchor")
        for lab, c in zip(ax.get_xticklabels(), conds):
            lab.set_color(ps.COND_COLORS[c])
            lab.set_fontweight("bold")
        ax.set_xlim(-0.4, len(conds) - 0.6)
        ax.set_ylim(0, np.nanmax(mat) * 1.15)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4, steps=[1, 2, 5, 10]))
        ax.set_title(STATE_DISPLAY[state], pad=12, fontsize=ps.FS_LABEL, linespacing=1.0)
        ps.despine(ax)
    axes[0].set_ylabel("Proportion of trials")
    fig.suptitle("Uncued sessions, 5-state classifier\n(same classifier as the mouse comparison)",
                 fontsize=ps.FS_TITLE, fontweight="bold", y=0.995, linespacing=1.1)
    handles = [Line2D([0], [0], color=ps.MARMOSET_COLORS[a], lw=2.5, marker="o", ms=8, label=a) for a in animals]
    handles.append(Line2D([0], [0], color="black", lw=3, marker="o", ms=9, label="mean ± SEM"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=6, frameon=False,
               fontsize=ps.FS_LEGEND, columnspacing=1.4, handletextpad=0.4,
               title=f"n = {len(animals)} marmosets", title_fontsize=ps.FS_LEGEND)
    ps.save(fig, out_path)
    plt.close(fig)
    ps.assert_text_is_text(out_path)
    return means, animals


# =============================================================================
# S1_11 -- Fig 8e at poster scale
# =============================================================================
def build_s1_11(summary_80, summary_100, out_path, n_animals, min_full_n=5):
    fig, ax = plt.subplots(figsize=(7.5, 6.4))
    fig.subplots_adjust(left=0.16, right=0.97, top=0.88, bottom=0.36)
    for summ, color, marker, label, ls in (
        (summary_80, COL_80, MK_80, "80-20 (probabilistic)", (0, (5, 3))),
        (summary_100, COL_100, MK_100, "100-0 (deterministic)", "-"),
    ):
        xs = summ["Loss_Streak"].values
        ys = summ["mean"].values
        es = np.nan_to_num(summ["sem"].values, nan=0.0)
        ns = summ["n"].values
        ax.plot(xs, ys, ls=ls, color=color, lw=ps.LW_LINE, zorder=2)
        ax.errorbar(xs, ys, yerr=es, fmt="none", ecolor=color, elinewidth=2.2, capsize=6, capthick=2.2, zorder=2)
        full = ns >= min_full_n
        ax.scatter(xs[full], ys[full], marker=marker, s=150, color=color, edgecolors="white", linewidths=1.2,
                   zorder=3, clip_on=False)
        ax.scatter(xs[~full], ys[~full], marker=marker, s=150, facecolors="white", edgecolors=color,
                   linewidths=2.5, zorder=3, clip_on=False)
    ax.set_xlabel("Consecutive losses in Exploitation")
    ax.set_ylabel("P(switch)")
    ax.set_xticks(np.arange(0, max(summary_80["Loss_Streak"].max(), summary_100["Loss_Streak"].max()) + 1))
    ax.set_ylim(0, 0.5)
    ax.set_title("Switching after losses in Exploitation", pad=14)
    ps.despine(ax)
    handles = [
        Line2D([0], [0], marker=MK_80, ms=12, color=COL_80, lw=ps.LW_LINE, ls=(0, (5, 3)),
               markerfacecolor=COL_80, label="80-20 (probabilistic)"),
        Line2D([0], [0], marker=MK_100, ms=12, color=COL_100, lw=ps.LW_LINE, markerfacecolor=COL_100,
               label="100-0 (deterministic)"),
        Line2D([0], [0], marker="o", ms=12, color="none", markerfacecolor="white", markeredgecolor=ps.DARK,
               markeredgewidth=2.2, label=f"open: < {min_full_n} animals"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False,
               fontsize=ps.FS_LEGEND, columnspacing=1.6, handletextpad=0.5,
               title=f"mean ± SEM across n = {n_animals} marmosets", title_fontsize=ps.FS_LEGEND)
    ps.save(fig, out_path)
    plt.close(fig)
    ps.assert_text_is_text(out_path)


# =============================================================================
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fpp", default=DEFAULT_FPP, help="Final_Paper_Pipeline root")
    p.add_argument("--ra6-dir", default=DEFAULT_RA6, help="analyses/RA6_9010_vs_8020 directory")
    p.add_argument("--only", nargs="*", default=None, help="subset of {S1_09,S1_10,S1_11}")
    args = p.parse_args()
    ps.apply()
    os.makedirs(FIG_DIR, exist_ok=True)
    only = set(args.only) if args.only else {"S1_09", "S1_10", "S1_11"}

    manifest = {"figures": [], "scripts": [os.path.abspath(__file__)], "not_built": [], "notes": ""}
    fig8_manifest_path = os.path.join(args.fpp, "outputs", "values_manifests", "Fig8.json")
    fig8_manifest = json.load(open(fig8_manifest_path))

    if only & {"S1_09", "S1_11"}:
        df_80, df_100, cfg, animals, info, cross_condition = build_fig8_frames(args.fpp)
        print(f"80-20: {info['n_trials_80_20']:,} trials, {info['n_sessions_80_20']} sessions; "
              f"100-0: {info['n_trials_100_0']:,} trials, {info['n_pseudo_sessions_100_0']} pseudo-sessions")
        mismatches = []
        for k in ("n_trials_80_20", "n_sessions_80_20", "n_trials_100_0", "n_pseudo_sessions_100_0"):
            if info[k] != fig8_manifest[k]:
                mismatches.append(f"{k}: recomputed {info[k]} vs Fig8.json {fig8_manifest[k]}")

    if "S1_09" in only:
        states = cfg["states_full"]
        proportions = cross_condition.compare_state_proportions(df_80, df_100, states, animals)
        key, caveats = [], []
        for s in states:
            r = proportions[s]
            m = fig8_manifest["panel_c_state_proportions"][s]
            m80, m100 = float(np.nanmean(r["values_80_20"])), float(np.nanmean(r["values_100_0"]))
            key.append(f"{s}: mean proportion 80-20 = {m80:.3f} -> 100-0 = {m100:.3f}; paired t = {r['t']:.2f}, "
                       f"p = {r['p']:.2g} ({sig_label(r['p'])}) [recomputed via cross_condition.compare_state_proportions; "
                       f"Fig8.json panel_c: {np.mean(m['values_80_20']):.3f} -> {np.mean(m['values_100_0']):.3f}, p = {m['p']:.2g}]")
            if not (np.allclose(r["values_80_20"], m["values_80_20"]) and np.allclose(r["values_100_0"], m["values_100_0"])):
                caveats.append(f"{s}: recomputed per-animal values differ from Fig8.json panel_c")
        out = os.path.join(FIG_DIR, "S1_09_occupancy_8020_vs_1000.svg")
        build_s1_09(proportions, states, out, n_animals=len(animals))
        manifest["figures"].append({
            "id": "S1_09",
            "file": out,
            "title": "State occupancy, 80-20 vs 100-0 (excluding Adaptation trials)",
            "description": ("Fig 8 panel c rebuilt at poster scale: one panel per non-Adaptation state; the proportion of "
                            "non-Adaptation trials each animal spent in that state under 80-20 (blue circles) and 100-0 "
                            "(red squares), paired by grey lines (n = 5 marmosets). Denominator = trials in the 5 "
                            "non-Adaptation states only. Stars from paired t-tests across animals."),
            "data_sources": [
                os.path.join(args.fpp, "notebooks/Fig8.ipynb") + " (cells 3, 5, 13: data path reproduced)",
                os.path.join(args.fpp, "_source_archive/data_snapshots/filtered_df_Reversal_80-20_2-ABT_100.csv"),
                os.path.join(args.fpp, "_source_archive/data_snapshots/100_reversal_data_only.csv"),
                fig8_manifest_path + " (panel_c_state_proportions)",
            ],
            "key_numbers": key + [
                f"80-20: {info['n_trials_80_20']:,} trials / {info['n_sessions_80_20']} sessions; 100-0: "
                f"{info['n_trials_100_0']:,} trials / {info['n_pseudo_sessions_100_0']} pseudo-sessions (Fig8.json)",
            ],
            "caveats": caveats + mismatches + [
                "100-0 data are the Fig 8 reconstruction: raw 100-0 reversal sessions split into pseudo-sessions at cued transitions (cross_condition.build_100_0_features_df); rolling features are computed within pseudo-sessions.",
                "Denominator excludes Fast/Slow Adaptation trials (and 'Unknown' trials with undefined rolling features), per the Fig 8c legend.",
                "Random/Directed Exploration branch order (Random checked first) is the pipeline's documented, still-open methodological choice (state_classifier.py docstring).",
                "Per-panel y-axes have different scales (each starts at 0).",
            ],
            "size_in": "12.0 x 5.6",
        })

    if "S1_10" in only:
        occ_csv = os.path.join(args.ra6_dir, "occupancy_marmoset.csv")
        out = os.path.join(FIG_DIR, "S1_10_occupancy_by_reward_probability.svg")
        means, animals10 = build_s1_10(occ_csv, out)
        ra6_manifest_path = os.path.join(args.ra6_dir, "manifest.json")
        ra6 = json.load(open(ra6_manifest_path))
        occ_csv_df = pd.read_csv(occ_csv)
        occ_man = pd.DataFrame(ra6["occupancy_marmoset"])
        merged = occ_csv_df.merge(occ_man, on=["Animal_Name", "prob_Condition"], suffixes=("_csv", "_man"))
        csv_vs_manifest_ok = all(
            np.allclose(merged[f"{s}_csv"], merged[f"{s}_man"]) for s in ps.STATES_5 + ["Bias_Total"]
        )
        key = []
        for s in ps.STATES_5:
            key.append(f"{s}: " + ", ".join(f"{c} = {means[s][c]['mean']:.3f} ± {means[s][c]['sem']:.3f}"
                                              for c in ps.COND_ORDER_MARMOSET) + " (mean ± SEM across 5 animals, occupancy_marmoset.csv)")
        for tkey, lab in (("marmoset_test_1000_to_9010", "100-0 -> 90-10"), ("marmoset_test_9010_to_8020", "90-10 -> 80-20")):
            for rec in ra6[tkey]:
                if rec["state"] in ps.STATES_5:
                    key.append(f"RA6 manifest {lab} {rec['state']}: mean delta = {rec['mean_delta']:+.3f}, "
                               f"paired t p = {rec['p_ttest']:.2g} (manifest.json {tkey})")
        sess = pd.DataFrame(ra6["session_trial_counts_marmoset"]).groupby("prob_Condition")[["n_sessions", "n_trials"]].sum()
        key.append("Sessions / trials per condition (manifest session_trial_counts_marmoset): " +
                   "; ".join(f"{c}: {int(sess.loc[c, 'n_sessions'])} sessions, {int(sess.loc[c, 'n_trials']):,} trials"
                             for c in ps.COND_ORDER_MARMOSET))
        manifest["figures"].append({
            "id": "S1_10",
            "file": out,
            "title": "State occupancy across reward probability (100-0, 90-10, 80-20)",
            "description": ("One panel per state (5-state classifier, no Adaptation state): per-animal occupancy "
                            "(coloured lines, 5 marmosets) at 100-0, 90-10 and 80-20 with the across-animal "
                            "mean ± SEM in black. Values read from the RA6_9010_vs_8020 occupancy table "
                            "(classify_state_updated_noAdapting with marmoset thresholds, the same classifier used "
                            "for the mouse comparison), uncued sessions."),
            "data_sources": [occ_csv, ra6_manifest_path + " (occupancy_marmoset, marmoset_test_*, session_trial_counts_marmoset)"],
            "key_numbers": key,
            "caveats": [
                "Values are read from the RA6 analysis CSV, not recomputed here; the CSV matches manifest.json's occupancy_marmoset records"
                + (" exactly." if csv_vs_manifest_ok else " -- MISMATCH, see values."),
                "This 5-state classifier has no Adaptation state (all trials classified), so occupancies are not directly comparable with S1_09's non-Adaptation denominator from the 7-state classifier.",
                "The 100-0 condition here is the mixed 100-0 snapshot used by RA6 (filtered_df_Reversal_100-0_mixed_100), not the Fig 8 pseudo-session reconstruction.",
                "Per-panel y-axes have different scales (each starts at 0).",
            ],
            "size_in": "12.0 x 6.4",
        })

    if "S1_11" in only:
        _, summary_80 = cross_condition.switch_vs_consecutive_losses(df_80, "Exploit", cfg["max_consecutive_losses"])
        _, summary_100 = cross_condition.switch_vs_consecutive_losses(df_100, "Exploit", cfg["max_consecutive_losses"])
        out = os.path.join(FIG_DIR, "S1_11_switch_vs_losses_exploitation.svg")
        build_s1_11(summary_80, summary_100, out, n_animals=len(animals))
        key, caveats = [], []
        for lab, summ, mkey in (("80-20", summary_80, "80_20"), ("100-0", summary_100, "100_0")):
            man = pd.DataFrame(fig8_manifest["panel_e_switch_vs_streak"][mkey])
            for _, row in summ.iterrows():
                mrow = man[man["Loss_Streak"] == row["Loss_Streak"]]
                mv = float(mrow["mean"].iloc[0]) if len(mrow) else np.nan
                key.append(f"{lab}, {int(row['Loss_Streak'])} consecutive losses: P(switch) = {row['mean']:.3f} "
                           f"± {row['sem']:.3f} SEM, n = {int(row['n'])} animals (recomputed; Fig8.json panel_e {mv:.3f})")
                if len(mrow) and not np.isclose(row["mean"], mv):
                    caveats.append(f"{lab} streak {int(row['Loss_Streak'])}: recomputed {row['mean']:.4f} vs Fig8.json {mv:.4f}")
        manifest["figures"].append({
            "id": "S1_11",
            "file": out,
            "title": "Switching after consecutive losses in Exploitation",
            "description": ("Fig 8 panel e at poster scale: probability of switching on an Exploitation trial as a "
                            "function of the number of consecutive losses immediately preceding it (within the "
                            "Exploitation-filtered trial sequence), 80-20 (blue dashed, circles) vs 100-0 (red solid, "
                            "squares). Points = mean across animals, error bars = SEM (n = 5); open markers are "
                            "streak lengths reached by fewer than 5 animals."),
            "data_sources": [
                os.path.join(args.fpp, "notebooks/Fig8.ipynb") + " (cell 17)",
                os.path.join(args.fpp, "src/behavior_metrics/cross_condition.py") + " (switch_vs_consecutive_losses)",
                fig8_manifest_path + " (panel_e_switch_vs_streak)",
            ],
            "key_numbers": key,
            "caveats": caveats + mismatches + [
                "Algorithm (as in Fig8.ipynb / cross_condition.switch_vs_consecutive_losses, corrected 2026-09-17): trials are filtered to Exploitation FIRST, the loss streak is counted within that filtered subsequence per (animal, session) -- gaps from other-state trials are closed, not streak-resetting -- and the filtered trial's own PhysicalSwitch is the outcome. The Fig8_3cond notebook's markdown caveat describes the pre-correction behaviour of this function; the current function reproduces Fig8.json exactly.",
                "Streak lengths with few animals are unstable: 80-20 at 4 losses has n = 1 animal (SEM undefined, drawn without error bar); 100-0 at 2 losses has n = 2 (both 0). 100-0 streaks beyond 2 do not occur in Exploitation because a loss in 100-0 means the animal chose the unrewarded option.",
                "Streaks are capped at max_consecutive_losses = 4 (config.yaml fig8).",
            ],
            "size_in": "7.5 x 6.4",
        })

    manifest["notes"] = ("S1_09 and S1_11 re-run the Fig 8 pipeline (classify_state_v7 on the 80-20 snapshot and the "
                         "100-0 pseudo-session reconstruction) and reproduce Fig8.json; S1_10 plots the RA6 occupancy CSV.")
    manifest_path = os.path.join(HERE, "manifest_predictability.json")
    if os.path.exists(manifest_path):  # --only: keep entries for figures not rebuilt in this run
        prev = json.load(open(manifest_path))
        built = {f["id"] for f in manifest["figures"]}
        manifest["figures"] += [f for f in prev.get("figures", []) if f["id"] not in built]
        manifest["figures"].sort(key=lambda f: f["id"])
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
