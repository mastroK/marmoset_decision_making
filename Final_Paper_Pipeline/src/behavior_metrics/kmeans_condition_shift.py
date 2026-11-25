"""Reviewer-response addition (RA7_100_0_vs_80_20_validity.ipynb, Section 7, added 2026-10-23):
the 80-20 vs. 100-0 comparison re-run with Fig 6's FIXED K-Means clusters instead of the
rule-based `classify_state_v7`, plus two further questions the occupancy shift alone cannot answer:

1. how behaviour INSIDE each cluster changes between conditions (bout length, win-stay and
   lose-switch conditioned on the cluster the previous trial was in), and
2. which whole-session behaviours change BEYOND what a frozen (fixed-parameter) policy would
   produce on the 100-0 schedule.

The K-Means model is refit with exactly the steps of `state_clustering.run_kmeans_validation`
(StandardScaler + KMeans on Fig 6's training sessions, Hungarian-matched to `classify_state_v3`)
and then only used to PREDICT: on the RA7 sessions and on frozen-policy simulations. The caller
checks the refit against Fig 6's published cluster profiles (Fig6.json).

The frozen-policy simulations reuse `null_occupancy.build_null_condition_df` unchanged, so the
agent is the same one as Section 3's null (`parameter_recovery.simulate_agent_on_schedule`; note
that it carries Q-values across sessions, while `fit_sticky_qlearning` resets them per session --
a pre-existing property of the RA7 null, kept as is for comparability).
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from . import null_occupancy, state_clustering

CLASSES = ["Engaged", "Exploration", "Left Bias", "Right Bias"]

WHOLE_SESSION_METRICS = ["P(chose better side)", "win-stay", "lose-switch", "switch after 2 losses",
                         "switch rate", "run length"]


def fit_fig6_kmeans(df_fig6, target_col, features, k, seed, test_size):
    """Refit Fig 6's K-Means exactly as `run_kmeans_validation` does, returning the fitted pieces."""
    train_sessions, _ = state_clustering.train_test_split_sessions(df_fig6, test_size, seed)
    d = (df_fig6.loc[df_fig6["Session_ID"].isin(train_sessions)]
         .loc[df_fig6[target_col] != "Unknown"].dropna(subset=features + [target_col])
         .reset_index(drop=True))
    scaler = StandardScaler().fit(d[features])
    km = KMeans(n_clusters=k, random_state=seed, n_init=20).fit(scaler.transform(d[features]))
    mapping = state_clustering.hungarian_match(d[target_col], km.predict(scaler.transform(d[features])), CLASSES, k)
    profiles = pd.DataFrame(scaler.inverse_transform(km.cluster_centers_), columns=features,
                            index=[mapping[i] for i in range(k)]).reindex(CLASSES)
    return {"scaler": scaler, "km": km, "mapping": mapping, "features": list(features), "profiles": profiles}


def label_with_fixed_kmeans(df, model, col="KMeans_State"):
    """Predict the fixed K-Means cluster for every trial whose four features are defined (the first
    two trials of each session have no rolling features and stay unlabelled)."""
    d = df.copy()
    if "Signed_Deviation" not in d.columns:
        d["Signed_Deviation"] = d["Rolling_PRight"] - d["Expected_PRight"]
    ok = d[model["features"]].notna().all(axis=1).to_numpy()
    labels = np.full(len(d), None, dtype=object)
    if ok.any():
        pred = model["km"].predict(model["scaler"].transform(d.loc[ok, model["features"]]))
        labels[ok] = [model["mapping"][int(p)] for p in pred]
    d[col] = labels
    return d


def _runs(values, valid):
    """Lengths of runs of identical consecutive values, restricted to valid positions (a run breaks
    at an invalid position). Returns a list of (value, length)."""
    out, cur, n = [], None, 0
    for v, ok in zip(values, valid):
        if not ok:
            if n:
                out.append((cur, n))
            cur, n = None, 0
            continue
        if n and v == cur:
            n += 1
        else:
            if n:
                out.append((cur, n))
            cur, n = v, 1
    if n:
        out.append((cur, n))
    return out


def behaviour_metrics(df_animal, state_col="KMeans_State", states=CLASSES):
    """Whole-session and within-cluster behaviour for ONE animal's trials (any number of sessions).
    Uses Choice_Binary, Outcome_Binary, High_Prob_Is_Right (the schedule) and `state_col`, so it
    applies identically to real data and to `build_null_condition_df` simulations."""
    d = df_animal.sort_values(["Session_ID", "Trial"])
    m = {}
    sums = {k: [0.0, 0] for k in ["better", "ws", "ls", "ls2", "sw"]}
    run_lengths = []
    st_ws = {s: [0, 0] for s in states}; st_ls = {s: [0, 0] for s in states}; bouts = {s: [] for s in states}
    occ = {s: 0 for s in states}; n_lab = 0
    for _, g in d.groupby("Session_ID", sort=False):
        c = g["Choice_Binary"].to_numpy(int); r = g["Outcome_Binary"].to_numpy(int); hi = g["High_Prob_Is_Right"].to_numpy(bool)
        st = g[state_col].to_numpy(object); lab = np.array([x is not None and x == x for x in st])
        sums["better"][0] += float(np.sum(c == hi.astype(int))); sums["better"][1] += len(c)
        if len(c) > 1:
            stay = c[1:] == c[:-1]; pr = r[:-1]
            sums["ws"][0] += float(np.sum(stay[pr == 1])); sums["ws"][1] += int(np.sum(pr == 1))
            sums["ls"][0] += float(np.sum(~stay[pr == 0])); sums["ls"][1] += int(np.sum(pr == 0))
            sums["sw"][0] += float(np.sum(~stay)); sums["sw"][1] += len(stay)
            prev_st = st[:-1]; prev_lab = lab[:-1]
            for s in states:
                in_s = prev_lab & (prev_st == s)
                st_ws[s][0] += int(np.sum(stay[in_s & (pr == 1)])); st_ws[s][1] += int(np.sum(in_s & (pr == 1)))
                st_ls[s][0] += int(np.sum(~stay[in_s & (pr == 0)])); st_ls[s][1] += int(np.sum(in_s & (pr == 0)))
        if len(c) > 2:
            two_loss = (r[1:-1] == 0) & (r[:-2] == 0) & (c[1:-1] == c[:-2]); sw2 = c[2:] != c[1:-1]
            sums["ls2"][0] += float(np.sum(sw2[two_loss])); sums["ls2"][1] += int(np.sum(two_loss))
        run_lengths += [n for _, n in _runs(c, np.ones(len(c), bool))]
        for v, n in _runs(st, lab):
            if v in bouts:
                bouts[v].append(n)
        for s in states:
            occ[s] += int(np.sum(lab & (st == s)))
        n_lab += int(lab.sum())
    ratio = lambda a: a[0] / a[1] if a[1] else np.nan
    m["P(chose better side)"] = ratio(sums["better"]); m["win-stay"] = ratio(sums["ws"]); m["lose-switch"] = ratio(sums["ls"])
    m["switch after 2 losses"] = ratio(sums["ls2"]); m["switch rate"] = ratio(sums["sw"]); m["run length"] = float(np.mean(run_lengths)) if run_lengths else np.nan
    for s in states:
        m[f"occupancy | {s}"] = occ[s] / n_lab if n_lab else np.nan
        m[f"bout length | {s}"] = float(np.mean(bouts[s])) if bouts[s] else np.nan
        m[f"win-stay | {s}"] = ratio(st_ws[s]); m[f"lose-switch | {s}"] = ratio(st_ls[s])
    return m


def real_metrics_by_animal(df, animals, state_col="KMeans_State"):
    rows = []
    for a in animals:
        g = df[df["Animal_Name"] == a]
        if len(g):
            rows.append({"animal": a, **behaviour_metrics(g, state_col)})
    return pd.DataFrame(rows).set_index("animal")


def simulate_null_behaviour(df_cond_by_label, params_by_animal, model, rolling_window, n_sims, seed):
    """Frozen-policy null: for each animal and each condition dataframe in `df_cond_by_label`
    (e.g. {"80-20": df, "90-10": df, "100-0": df}), replay that animal's real schedule `n_sims` times through its
    fixed (alpha, beta, kappa), label with the fixed K-Means and compute `behaviour_metrics`.
    Seeds match Section 3's null (`seed + sim`). Returns long rows (animal, condition, sim, metric, value)."""
    rows = []
    for animal, p in params_by_animal.items():
        for label, df_cond in df_cond_by_label.items():
            d_animal = df_cond[df_cond["Animal_Name"] == animal].sort_values(["Session_ID", "Trial"])
            if d_animal.empty:
                continue
            for sim in range(n_sims):
                d_sim = null_occupancy.build_null_condition_df(d_animal, p["alpha"], p["beta"], p["kappa"], rolling_window, seed=seed + sim)
                met = behaviour_metrics(label_with_fixed_kmeans(d_sim, model))
                rows += [{"animal": animal, "condition": label, "sim": sim, "metric": k, "value": v} for k, v in met.items()]
    return pd.DataFrame(rows)


def decompose(real_base, real_100, null_df, metrics, target="100-0", base="80-20"):
    """Per metric: the real change (`target` condition minus the 80-20 baseline, per animal, then
    mean), the change a frozen policy produces (per simulation, mean across animals), and what the
    animals add (real minus frozen, per animal). p_two_sided = 2 * min(P(null <= real),
    P(null >= real)) over simulations: a test of whether the real change DIFFERS from the
    frozen-policy change, in either direction. (`real_100` is the target condition's real metrics.)"""
    piv = null_df.pivot_table(index=["metric", "animal", "sim"], columns="condition", values="value").reset_index()
    piv["shift"] = piv[target] - piv[base]
    rows = []
    for met in metrics:
        animals = [a for a in real_base.index if a in real_100.index]
        real = (real_100.loc[animals, met] - real_base.loc[animals, met]).astype(float)
        nm = piv[piv["metric"] == met]
        null_per_animal = nm.groupby("animal")["shift"].mean().reindex(animals)
        null_per_sim = nm.groupby("sim")["shift"].mean().to_numpy()
        added = real - null_per_animal
        obs = float(real.mean())
        p = float(min(1.0, 2 * min(np.mean(null_per_sim <= obs), np.mean(null_per_sim >= obs)))) if len(null_per_sim) else np.nan
        rows.append({"metric": met, "baseline_mean": float(real_base.loc[animals, met].mean()), "real_100_0_mean": float(real_100.loc[animals, met].mean()),
                     "real_change": obs, "frozen_policy_change": float(np.mean(null_per_sim)), "frozen_policy_change_sd": float(np.std(null_per_sim)),
                     "animals_added": float(added.mean()), "n_animals_added_positive": int((added > 0).sum()), "n_animals": len(animals),
                     "p_two_sided": p})
    return pd.DataFrame(rows)


def frozen_prediction(real_base, null_df, target, base="80-20"):
    """Per animal, what the frozen 80-20 policy predicts for the `target` condition: the animal's
    real 80-20 value plus the mean (over simulations) of the policy's own target-minus-80-20 change.
    Anchoring at the real 80-20 value keeps the model's small misfit at 80-20 out of the change."""
    piv = null_df.pivot_table(index=["metric", "animal", "sim"], columns="condition", values="value").reset_index()
    piv["shift"] = piv[target] - piv[base]
    shift = piv.groupby(["animal", "metric"])["shift"].mean().unstack().reindex(index=real_base.index, columns=real_base.columns)
    return real_base + shift
