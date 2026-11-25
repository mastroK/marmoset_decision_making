"""RA17 figures (added 2026-11-24): ITI by K-means state and per-animal transition matrices.

plot_iti: a, mean ITI preceding a trial by that trial's K-means state (bars = mean +/- SEM across animals, dots =
animals); b, within each state, ITI after an unrewarded vs a rewarded previous trial (lines = animals); c, ITI
preceding the first trial of a new state vs within-state trials (lines = animals).
plot_transition_matrices: rows = sequences (HMM model parameters, HMM Viterbi-decoded sequence, K-means sequence),
columns = pooled matrix + each animal; probability in each cell (rows = from).
House style of the RA figures (src/plotting/ra15_window_sensitivity.py): 8 pt Arial, animal dots in animal colours.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .style import clean_axes, jitter
from ..io.source_data import record


def _p_text(p):
    return "P < 0.001" if p is not None and p < 0.001 else (f"P = {p:.3f}" if p is not None else "")


def plot_iti(iti_state, iti_prev, iti_trans, tests, states4, states3, animals, config, out_path):
    """iti_state: long frame (animal, state, mean_iti) for states4; iti_prev: long frame (animal, state,
    prev_rewarded, mean_iti) for states3; iti_trans: wide frame animal x [within, transition] (mean ITI);
    tests: {'explore_vs_exploit': paired_tests dict, 'prev_outcome': {state: dict}, 'transition': dict}."""
    p = config["plotting"]; fs = p["fontsize"]; lw = p["line_width"]
    ac = p["animal_colors"]; sc = p["state_colors_kmeans"]
    rng = np.random.default_rng(config["random_seed"])
    W, H = 7.2, 2.2
    fig = plt.figure(figsize=(W, H))
    axa = fig.add_axes([0.5 / W, 0.55 / H, 2.0 / W, 1.35 / H])
    axb = fig.add_axes([3.05 / W, 0.55 / H, 2.2 / W, 1.35 / H])
    axc = fig.add_axes([5.8 / W, 0.55 / H, 1.2 / W, 1.35 / H])

    wide = iti_state.pivot(index="animal", columns="state", values="mean_iti").reindex(index=animals, columns=states4)
    for x, s in enumerate(states4):
        v = wide[s].dropna()
        axa.bar(x, v.mean(), 0.6, color=sc[s], alpha=0.35, edgecolor="black", linewidth=lw, zorder=2)
        axa.errorbar(x, v.mean(), yerr=v.sem(), fmt="none", color="black", lw=lw, capsize=1.5, zorder=4)
        axa.scatter(x + jitter(rng, len(v), 0.12), v.values, s=6, color=[ac[a] for a in v.index],
                    edgecolor="white", linewidth=0.25, zorder=3)
    axa.set_xticks(range(len(states4))); axa.set_xticklabels(states4, rotation=20, ha="right", fontsize=fs)
    axa.set_ylabel("ITI before trial (s)", fontsize=fs)
    t = tests["explore_vs_exploit"]
    axa.set_title(f"Exploration vs Exploitation: {_p_text(t['p_paired_t'])}", fontsize=fs - 1)
    clean_axes(axa)

    for k, s in enumerate(states3):
        w = iti_prev[iti_prev["state"] == s].pivot(index="animal", columns="prev_rewarded", values="mean_iti").reindex(animals)
        xs = [3 * k, 3 * k + 1]
        for a, r in w.iterrows():
            axb.plot(xs, [r.get(0), r.get(1)], color=ac[a], lw=0.8, marker="o", ms=2.5, zorder=3)
        axb.plot(xs, [w[0].mean(), w[1].mean()], color="black", lw=1.4, zorder=4)
        axb.text(3 * k + 0.5, 1.0, _p_text(tests["prev_outcome"][s]["p_paired_t"]), transform=axb.get_xaxis_transform(),
                 ha="center", va="bottom", fontsize=fs - 2)
    axb.set_xticks([x for k in range(len(states3)) for x in (3 * k, 3 * k + 1)])
    axb.set_xticklabels(["unrew.", "rew."] * len(states3), fontsize=fs - 1)
    for k, s in enumerate(states3):
        axb.text(3 * k + 0.5, -0.22, s, transform=axb.get_xaxis_transform(), ha="center", va="top", fontsize=fs - 1,
                 color=sc[s])
    axb.set_ylabel("ITI before trial (s)", fontsize=fs)
    axb.set_xlabel("previous trial", fontsize=fs, labelpad=12)
    clean_axes(axb)

    for a, r in iti_trans.reindex(animals).iterrows():
        axc.plot([0, 1], [r["within"], r["transition"]], color=ac[a], lw=0.8, marker="o", ms=2.5)
    axc.plot([0, 1], [iti_trans["within"].mean(), iti_trans["transition"].mean()], color="black", lw=1.4)
    axc.set_xticks([0, 1]); axc.set_xticklabels(["within\nstate", "first trial\nof new state"], fontsize=fs - 1)
    axc.set_xlim(-0.4, 1.4)
    axc.set_ylabel("ITI before trial (s)", fontsize=fs)
    axc.set_title(_p_text(tests["transition"]["p_paired_t"]), fontsize=fs - 1)
    clean_axes(axc)

    for ax, letter in ((axa, "a"), (axb, "b"), (axc, "c")):
        ax.text(-0.3, 1.12, letter, transform=ax.transAxes, fontsize=fs + 1, fontweight="bold")
        ax.tick_params(labelsize=fs - 1)
    record(out_path, iti_state, suffix="a_iti_by_state",
           note="One row per (animal, K-means state of the trial): mean / median ITI (s) preceding the trial, ITI <= 1000 s")
    record(out_path, iti_prev, suffix="b_iti_by_prev_outcome",
           note="One row per (animal, state, previous-trial outcome): mean / median ITI (s) preceding the trial")
    record(out_path, iti_trans.reset_index(), suffix="c_iti_transition_vs_within",
           note="One row per animal: mean ITI (s) preceding the first trial of a new 3-state K-means state vs within-state trials")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_transition_matrices(rows, states, animals, config, out_path):
    """rows: list of (row_label, pooled 3x3 array, {animal: 3x3 array}, pooled column title)."""
    p = config["plotting"]; fs = p["fontsize"]
    n_r, n_c = len(rows), 1 + len(animals)
    cw, chh = 1.05, 1.05
    W, H = 0.9 + n_c * (cw + 0.12), 0.5 + n_r * (chh + 0.35)
    fig = plt.figure(figsize=(W, H))
    frames = []
    for r, (label, pooled, per, ptitle) in enumerate(rows):
        mats = [(ptitle, pooled)] + [(a, per[a]) for a in animals]
        for c, (title, M) in enumerate(mats):
            ax = fig.add_axes([(0.9 + c * (cw + 0.12)) / W, (H - 0.35 - (r + 1) * (chh + 0.35)) / H, cw / W, chh / H])
            ax.imshow(M, cmap="Blues", vmin=0, vmax=1)
            for i in range(len(states)):
                for j in range(len(states)):
                    ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=fs - 2.5,
                            color="white" if M[i, j] > 0.55 else "black")
                    frames.append({"sequence": label, "matrix": title, "from_state": states[i], "to_state": states[j],
                                   "probability": float(M[i, j])})
            ax.set_xticks(range(len(states))); ax.set_yticks(range(len(states)))
            short = [s[:6] + "." if len(s) > 7 else s for s in states]
            ax.set_xticklabels(short if r == n_r - 1 else [], fontsize=fs - 2, rotation=30, ha="right")
            ax.set_yticklabels(short if c == 0 else [], fontsize=fs - 2)
            ax.tick_params(length=1.5)
            if r == 0 or c == 0:
                ax.set_title(title, fontsize=fs - 1)
            if c == 0:
                ax.text(-0.95, 0.5, label, transform=ax.transAxes, rotation=90, ha="center", va="center", fontsize=fs - 1)
    record(out_path, pd.DataFrame(frames),
           note="One row per heat-map cell: transition probability (rows = from state) per sequence and animal / pooled")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_kmeans_transitions_s4(pooled, per, states, animals, config, out_path):
    """Supplementary Figure S4 panel (2026-11-24): transition probabilities of the K-means state sequence, pooled
    and for each animal (two-letter names), one row of heat maps sized to the page (about 7 in wide)."""
    from .style import abbrev
    p = config["plotting"]; fs = p["fontsize"]
    names = abbrev(animals, config)
    mats = [("pooled", pooled)] + [(n, per[a]) for n, a in zip(names, animals)]
    cw, gap, left, top, bottom = 0.92, 0.1, 0.75, 0.3, 0.55
    W, H = left + len(mats) * (cw + gap), bottom + cw + top
    fig = plt.figure(figsize=(W, H))
    short = {"Exploitation": "Exploit.", "Exploration": "Explor.", "Bias": "Bias"}
    frames = []
    for c, (title, M) in enumerate(mats):
        ax = fig.add_axes([(left + c * (cw + gap)) / W, bottom / H, cw / W, cw / H])
        ax.imshow(M, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(states)):
            for j in range(len(states)):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=fs - 2,
                        color="white" if M[i, j] > 0.55 else "black")
                frames.append({"matrix": title, "from_state": states[i], "to_state": states[j], "probability": float(M[i, j])})
        ax.set_xticks(range(len(states))); ax.set_yticks(range(len(states)))
        ax.set_xticklabels([short.get(s, s) for s in states], fontsize=fs - 2, rotation=35, ha="right")
        ax.set_yticklabels([short.get(s, s) for s in states] if c == 0 else [], fontsize=fs - 2)
        ax.tick_params(length=1.5)
        ax.set_title(title, fontsize=fs - 1)
        if c == 0:
            ax.set_ylabel("from state", fontsize=fs - 1)
    fig.text((left + len(mats) * (cw + gap) / 2) / W, 0.02, "to state", ha="center", fontsize=fs - 1)
    record(out_path, pd.DataFrame(frames),
           note="K-means state sequence: transition probability (rows = from state), pooled over animals and per animal")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
