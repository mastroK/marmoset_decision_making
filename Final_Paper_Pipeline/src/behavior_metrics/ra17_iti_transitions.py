"""RA17 (added 2026-11-24): inter-trial intervals and state-transition structure on the K-means / HMM states.

Replaces RA3 (`RA3_iti_and_transitions.ipynb`, 17 Oct), whose numbers were computed on the withdrawn seven-state
rule-based labels (`classify_state_v7`). Reviewer 1, computational comment 3 (Part A) and Reviewer 2, minor
comment 4 (Part B).

State labels are NOT made here. The notebook labels trials with the paper's own code
(`kmeans_states.fit_kmeans_states` / `assign_states`, config `kmeans_states`) and fits / decodes the paper's
categorical HMM (`fig6_kmeans.fit_categorical_hmm` / `decode_hmm`, config `state_taxonomy.hmm`); this module only
takes those label columns and computes ITIs, outcome histories and transition matrices from them.

ITI definition (realigned 26 Nov 2026, as Fig 1e-i and Supplementary Figure 1d-e):
`iti_analysis.pause_before_choice` -- the ITI of trial t is the pause before the choice on trial t, from the
outcome of trial t - 1 to the outcome of trial t (start(t + 1) - start(t), since the next stimuli appear a fixed ~2 s
after each outcome and there is no start cue). The first and last trial of each session have none. Until 26 Nov this
module used `compute_iti` (start(t) - start(t - 1)), which holds the pause inside trial t - 1 and so paired each
pause with the state and previous outcome of the following trial. ITIs above `fig1.max_iti` (1000 s) are excluded
as implausible (`<=` kept).

One difference from RA3, made on purpose: every neighbour quantity (previous / next state, previous outcomes) is
computed on the full, unfiltered trial sequence and only then are trials without a valid ITI dropped. RA3 shifted
after dropping, so a trial after an excluded >1000 s gap was paired with a non-adjacent trial.

Unit of analysis: the animal (n = 5). Each statistic is first averaged over all of an animal's qualifying trials
(pooled over its sessions), then summarised as mean +/- SEM across animals; paired tests across animals.
"""

import numpy as np
import pandas as pd
from scipy import stats

from . import iti_analysis

KEYS = ["Animal_Name", "Session_ID", "Trial"]


# ------------------------------------------------------------------ trial table
def add_trial_context(df, state_cols, max_iti, n_hist=3, outcome_col="Outcome_Binary", session_col="Session_ID"):
    """Sorted copy of `df` with:
      ITI, ITI_valid (ITI present and <= max_iti, as `iti_analysis.filter_iti`),
      Prev_Outcome (outcome of trial t - 1), Hist_Reward_Rate / Hist_Reward_Seq (outcomes of trials
      t - n_hist .. t - 1, oldest first, '1' = rewarded; NaN unless all n_hist exist in the session -- the
      convention of `history_encoding.add_history_cols_marmoset`'s reward_seq, which RA3 used),
      and for every column c in `state_cols`: c__prev (trial t - 1) and c__next (trial t + 1), within session.
    """
    d = df.sort_values(KEYS).reset_index(drop=True)
    it = iti_analysis.pause_before_choice(d)[[session_col, "Trial", "ITI"]]
    d = d.merge(it, on=[session_col, "Trial"], how="left")
    d["ITI_valid"] = d["ITI"].notna() & (d["ITI"] <= max_iti)
    g = d.groupby(session_col, sort=False)
    d["Prev_Outcome"] = g[outcome_col].shift(1)
    lags = []
    for k in range(n_hist, 0, -1):                      # oldest first
        c = f"_out_lag{k}"
        d[c] = g[outcome_col].shift(k)
        lags.append(c)
    ok = d[lags].notna().all(axis=1)
    d["Hist_Reward_Rate"] = d[lags].mean(axis=1).where(ok)
    d["Hist_Reward_Seq"] = pd.Series(np.nan, index=d.index, dtype=object)
    d.loc[ok, "Hist_Reward_Seq"] = d.loc[ok, lags].astype(int).astype(str).agg("".join, axis=1)
    d = d.drop(columns=lags)
    for c in state_cols:
        d[f"{c}__prev"] = g[c].shift(1)
        d[f"{c}__next"] = g[c].shift(-1)
    return d


# ------------------------------------------------------------------ statistics helpers
def paired_tests(a, b, label_a="a", label_b="b"):
    """Paired comparison across animals of two per-animal Series (index = animal). Paired t-test and exact
    two-sided Wilcoxon signed-rank (with n = 5 its smallest attainable p is 0.0625)."""
    w = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    n = len(w)
    diff = w["a"] - w["b"]
    out = {"n_animals": int(n), "label_a": label_a, "label_b": label_b,
           "mean_a": float(w["a"].mean()) if n else None, "sem_a": float(w["a"].sem()) if n > 1 else None,
           "mean_b": float(w["b"].mean()) if n else None, "sem_b": float(w["b"].sem()) if n > 1 else None,
           "mean_diff_a_minus_b": float(diff.mean()) if n else None, "sem_diff": float(diff.sem()) if n > 1 else None,
           "n_animals_a_greater": int((diff > 0).sum()), "n_animals_a_smaller": int((diff < 0).sum()),
           "per_animal_a": {k: float(v) for k, v in w["a"].items()},
           "per_animal_b": {k: float(v) for k, v in w["b"].items()}}
    if n >= 2:
        t = stats.ttest_rel(w["a"], w["b"])
        out.update({"paired_t": float(t.statistic), "df": int(n - 1), "p_paired_t": float(t.pvalue)})
    else:
        out.update({"paired_t": None, "df": None, "p_paired_t": None})
    if n >= 2 and (diff != 0).any():
        wl = stats.wilcoxon(w["a"], w["b"], method="exact")
        out.update({"wilcoxon_W": float(wl.statistic), "p_wilcoxon_exact": float(wl.pvalue)})
    else:
        out.update({"wilcoxon_W": None, "p_wilcoxon_exact": None})
    return out


def holm(pvals):
    """Holm-adjusted p values for a dict {name: p} (None kept as None)."""
    items = [(k, p) for k, p in pvals.items() if p is not None]
    items.sort(key=lambda kv: kv[1])
    m, out, running = len(items), {k: None for k in pvals}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def summarise(wide):
    """animal x column frame -> {column: {mean, sem, n, min, max}} across animals."""
    return {c: {"mean": float(wide[c].mean()), "sem": float(wide[c].sem()), "n_animals": int(wide[c].notna().sum()),
                "min": float(wide[c].min()), "max": float(wide[c].max())} for c in wide.columns}


# ------------------------------------------------------------------ Part A1: ITI by state
def iti_by_state(d, state_col, states, long_break_s, animal_col="Animal_Name"):
    """Per animal and state (label in `state_col` of the trial the ITI precedes): mean ITI, median ITI, mean ITI
    excluding long breaks (> long_break_s), fraction of ITIs that are long breaks, n trials. Long format."""
    v = d[d["ITI_valid"] & d[state_col].isin(states)]
    rows = []
    for (a, s), g in v.groupby([animal_col, state_col]):
        x = g["ITI"]
        rows.append({"animal": a, "state": s, "n_trials": int(len(x)), "mean_iti": float(x.mean()),
                     "median_iti": float(x.median()), "mean_iti_excl_long": float(x[x <= long_break_s].mean()),
                     "frac_long_break": float((x > long_break_s).mean())})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ Part A2: ITI by previous outcome within state
def iti_by_prev_outcome(d, state_col, states, animal_col="Animal_Name"):
    """Per animal, state (of trial t) and outcome of trial t - 1: mean and median ITI preceding trial t."""
    v = d[d["ITI_valid"] & d[state_col].isin(states) & d["Prev_Outcome"].notna()]
    rows = []
    for (a, s, o), g in v.groupby([animal_col, state_col, "Prev_Outcome"]):
        rows.append({"animal": a, "state": s, "prev_rewarded": int(o), "n_trials": int(len(g)),
                     "mean_iti": float(g["ITI"].mean()), "median_iti": float(g["ITI"].median())})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ Part A3: ITI before a transition
def iti_transition_vs_within(d, state_col, states, animal_col="Animal_Name"):
    """ITI preceding trial t, split by whether trial t starts a new state.

    entry (primary, = RA3's definition): trial t's state differs from trial t - 1's (both labelled, same session);
        the ITI is the gap between the last trial of the old state and the first trial of the new one.
    exit (sensitivity): trial t is the last trial of its state (trial t + 1 has a different state); the ITI is the
        one preceding that last trial.
    Within-state = the complement among trials with both neighbours labelled for the definition used.

    Returns (per-animal long frame with columns animal, definition, kind, source_state, n_trials, mean_iti,
    median_iti; per-animal x transition-type frame for the entry definition).
    """
    prev, nxt = f"{state_col}__prev", f"{state_col}__next"
    base = d[d["ITI_valid"] & d[state_col].isin(states)]
    rows = []
    for defn, other in (("entry", prev), ("exit", nxt)):
        v = base[base[other].isin(states)].copy()
        v["_trans"] = v[state_col] != v[other]
        # source state = the state being left: trial t - 1's state (entry) or trial t's own state (exit)
        v["_src"] = v[prev] if defn == "entry" else v[state_col]
        for (a, tr), g in v.groupby([animal_col, "_trans"]):
            rows.append({"animal": a, "definition": defn, "kind": "transition" if tr else "within",
                         "source_state": "all", "n_trials": int(len(g)), "mean_iti": float(g["ITI"].mean()),
                         "median_iti": float(g["ITI"].median())})
        for (a, src, tr), g in v[v["_src"].isin(states)].groupby([animal_col, "_src", "_trans"]):
            rows.append({"animal": a, "definition": defn, "kind": "transition" if tr else "within",
                         "source_state": src, "n_trials": int(len(g)), "mean_iti": float(g["ITI"].mean()),
                         "median_iti": float(g["ITI"].median())})
    v = base[base[prev].isin(states) & (base[state_col] != base[prev])]
    by_type = (v.assign(transition=v[prev] + " -> " + v[state_col])
                .groupby([animal_col, "transition"])["ITI"].agg(n_trials="size", mean_iti="mean", median_iti="median")
                .reset_index().rename(columns={animal_col: "animal"}))
    return pd.DataFrame(rows), by_type


def state_matched_difference(long, definition, stat="mean_iti"):
    """Per animal: mean over source states of (transition - within) `stat`, using only source states where the
    animal has both kinds. Removes differences in state composition between transition and within-state trials."""
    v = long[(long["definition"] == definition) & (long["source_state"] != "all")]
    w = v.pivot_table(index=["animal", "source_state"], columns="kind", values=stat).dropna()
    return (w["transition"] - w["within"]).groupby(level="animal").mean()


# ------------------------------------------------------------------ Part A4: outcome history before transitions
def history_before_transitions(d, state_col, states, min_n, top_k=3, animal_col="Animal_Name"):
    """For each transition type A -> B (trial t - 1 in A, trial t in B, B != A): over the three trials preceding
    trial t (t - 3 .. t - 1, `Hist_Reward_Rate` / `Hist_Reward_Seq`), the reward rate and the outcome sequence; the
    same for non-transition trials of the source state (t - 1 and t both in A). Also P(trial t rewarded), the
    outcome that completes the window defining trial t's label.

    Returns (per-animal frame: animal, source, target, kind ['transition' | 'stay'], n, reward_rate_prev3,
    p_reward_trial_t, modal_seq; dict of results per transition type with pooled sequence counts and the paired
    test transition vs stay across animals with >= min_n transitions of that type)."""
    prev = f"{state_col}__prev"
    v = d[d[state_col].isin(states) & d[prev].isin(states) & d["Hist_Reward_Rate"].notna()]
    rows, res = [], {}
    for A in states:
        stay = v[(v[prev] == A) & (v[state_col] == A)]
        for B in states:
            if B == A:
                continue
            tr = v[(v[prev] == A) & (v[state_col] == B)]
            key = f"{A} -> {B}"
            per = []
            for kind, sub in (("transition", tr), ("stay", stay)):
                for a, g in sub.groupby(animal_col):
                    per.append({"animal": a, "source": A, "target": B, "kind": kind, "n": int(len(g)),
                                "reward_rate_prev3": float(g["Hist_Reward_Rate"].mean()),
                                "p_reward_trial_t": float(g["Outcome_Binary"].mean()),
                                "modal_seq": g["Hist_Reward_Seq"].value_counts().index[0]})
            per = pd.DataFrame(per)
            rows.append(per)
            pt = per[per["kind"] == "transition"].set_index("animal")
            ps = per[per["kind"] == "stay"].set_index("animal")
            keep = pt.index[pt["n"] >= min_n]

            def seqs(sub):
                vc = sub["Hist_Reward_Seq"].value_counts()
                return {"n": int(len(sub)), "top": [{"seq": s, "count": int(c), "share": float(c / len(sub))}
                                                     for s, c in vc.head(top_k).items()],
                        "all_counts": {s: int(c) for s, c in vc.items()}}

            res[key] = {
                "n_transitions_pooled": int(len(tr)),
                "n_transitions_per_animal": pt["n"].astype(int).to_dict(),
                "n_animals_with_min_n": int(len(keep)),
                "pooled_sequences_transition": seqs(tr), "pooled_sequences_stay": seqs(stay),
                "modal_seq_per_animal_transition": pt["modal_seq"].to_dict(),
                "reward_rate_prev3_transition_vs_stay": paired_tests(pt.loc[keep, "reward_rate_prev3"],
                                                                     ps.loc[ps.index.intersection(keep), "reward_rate_prev3"],
                                                                     "transition", "stay"),
                "p_reward_trial_t_transition_vs_stay": paired_tests(pt.loc[keep, "p_reward_trial_t"],
                                                                    ps.loc[ps.index.intersection(keep), "p_reward_trial_t"],
                                                                    "transition", "stay"),
            }
    return pd.concat(rows, ignore_index=True), res


# ------------------------------------------------------------------ Part B: transition matrices
def transition_counts(d, state_col, states, animal_col="Animal_Name", session_col="Session_ID"):
    """{animal: counts (n_states x n_states, rows = from)} of consecutive-trial pairs (t, t + 1) within a session,
    both labelled with one of `states`. `d` must be sorted by session and trial."""
    nxt = d.groupby(session_col, sort=False)[state_col].shift(-1)
    v = d.assign(_next=nxt)
    v = v[v[state_col].isin(states) & v["_next"].isin(states)]
    out = {}
    for a, g in v.groupby(animal_col):
        ct = pd.crosstab(g[state_col], g["_next"]).reindex(index=states, columns=states).fillna(0)
        out[a] = ct.to_numpy(float)
    return out


def row_normalise(counts):
    rs = counts.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(rs > 0, counts / rs, np.nan)


def _r(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return {"r": None, "p": None, "n_entries": int(ok.sum())}
    r, p = stats.pearsonr(x[ok], y[ok])
    return {"r": float(r), "p": float(p), "n_entries": int(ok.sum())}


def matrix_consistency(per_animal_counts, states, reference=None):
    """Per animal: Pearson r of its probability matrix with (i) the pooled matrix of all animals (summed counts),
    (ii) the pooled matrix of the other four animals (leave-one-out, so the animal is not correlated with itself),
    and (iii) `reference` (e.g. the fitted HMM's transition matrix) if given; each on all 9 entries and on the 6
    off-diagonal entries (the diagonal dominates the full-matrix r)."""
    off = ~np.eye(len(states), dtype=bool)
    pooled = row_normalise(sum(per_animal_counts.values()))
    out = {}
    for a, c in per_animal_counts.items():
        P = row_normalise(c)
        loo = row_normalise(sum(v for k, v in per_animal_counts.items() if k != a))
        rec = {"n_transitions_total": int(c.sum()), "n_state_changes": int(c[off].sum()),
               "vs_pooled_all": _r(P.ravel(), pooled.ravel()), "vs_pooled_all_offdiag": _r(P[off], pooled[off]),
               "vs_pooled_others": _r(P.ravel(), loo.ravel()), "vs_pooled_others_offdiag": _r(P[off], loo[off])}
        if reference is not None:
            rec["vs_reference"] = _r(P.ravel(), reference.ravel())
            rec["vs_reference_offdiag"] = _r(P[off], reference[off])
        out[a] = rec
    return out


def bootstrap_pooled(per_animal_counts, n_boot, seed):
    """Animal-level bootstrap of the pooled matrix: resample animals with replacement, sum their counts, row-
    normalise. Returns (array n_boot x S x S, lo95, hi95). With 5 animals there are only 126 distinct resamples."""
    animals = sorted(per_animal_counts)
    C = np.stack([per_animal_counts[a] for a in animals])
    rng = np.random.default_rng(seed)
    boot = np.stack([row_normalise(C[rng.integers(0, len(animals), len(animals))].sum(0)) for _ in range(n_boot)])
    return boot, np.nanpercentile(boot, 2.5, axis=0), np.nanpercentile(boot, 97.5, axis=0)


def pathway_checks(P, states, near_zero):
    """The transition claims of the Fig 6 legend (panel e, 2026-11-04 draft), checked on one 3 x 3 matrix P
    (rows = from; states in Exploitation, Exploration, Bias order):
      L1 'Bias almost never led directly to Exploitation': P(Bias->Exploitation) is the smallest off-diagonal
         entry of the matrix (L1a) and below `near_zero` (L1b);
      L2 'it left mainly through Exploration': P(Bias->Exploration) > P(Bias->Exploitation);
      L3 dwell ordering stated in the legend (Exploitation 6.8 > Exploration 6.0 > Bias 5.1 trials),
         dwell = 1 / (1 - p_ii).
    Not in the legend, reported for completeness: X1 Exploitation exits mainly to Exploration; X2 Exploration exits
    mainly to Exploitation."""
    i = {s: k for k, s in enumerate(states)}
    XT, XR, B = i["Exploitation"], i["Exploration"], i["Bias"]
    off = ~np.eye(len(states), dtype=bool)
    dwell = {s: float(1.0 / max(1.0 - P[k, k], 1e-9)) for s, k in i.items()}
    exits_b = P[B, XT] + P[B, XR]
    return {
        "p_bias_to_exploitation": float(P[B, XT]), "p_bias_to_exploration": float(P[B, XR]),
        "share_of_bias_exits_to_exploration": float(P[B, XR] / exits_b) if exits_b > 0 else None,
        "L1a_bias_to_exploitation_smallest_offdiag": bool(P[B, XT] <= np.nanmin(P[off])),
        "L1b_bias_to_exploitation_below_near_zero": bool(P[B, XT] < near_zero),
        "L2_bias_exits_mainly_via_exploration": bool(P[B, XR] > P[B, XT]),
        "dwell_trials": dwell,
        "L3_dwell_exploitation_gt_exploration_gt_bias": bool(dwell["Exploitation"] > dwell["Exploration"] > dwell["Bias"]),
        "X1_exploitation_exits_mainly_to_exploration": bool(P[XT, XR] > P[XT, B]),
        "X2_exploration_exits_mainly_to_exploitation": bool(P[XR, XT] > P[XR, B]),
    }


PATHWAY_KEYS = ["L1a_bias_to_exploitation_smallest_offdiag", "L1b_bias_to_exploitation_below_near_zero",
                "L2_bias_exits_mainly_via_exploration", "L3_dwell_exploitation_gt_exploration_gt_bias",
                "X1_exploitation_exits_mainly_to_exploration", "X2_exploration_exits_mainly_to_exploitation"]


def matrix_frame(P, states):
    return {a: {b: float(P[i, j]) for j, b in enumerate(states)} for i, a in enumerate(states)}
