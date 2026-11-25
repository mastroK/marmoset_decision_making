"""RA15 (added 2026-11-24): sensitivity of the K-means behavioural states to the rolling-window length.

Reviewer 2, minor comment 1: "how sensitive are the states to the window size?" The three state features
(Choice_Deviation, Rolling_Accuracy, Rolling_Switch_Rate) are rebuilt with each window length
(`state_features.build_state_features_df`, unchanged), and at each window:

  1. choice of k with the paper's two criteria (`kmeans_states.silhouette_by_k`, `kmeans_states.stability_by_k`;
     same k range, seed, n_init and number of resamples as Fig 6c);
  2. K-means (k = 3) refitted and named from its centroids with the paper's rule (`kmeans_states.fit_kmeans_states`,
     `assign_states`), then compared trial by trial with the reference window's labels (fraction with the same
     state name, 4-state and 3-state, and adjusted Rand index) on trials labelled at both windows;
  3. per animal and state: occupancy, mean dwell (run length of consecutive same-state trials within a session),
     win-stay and lose-switch (own-window labels and the previous-window control used in Fig 6g);
  4. raw centroid profiles.

Nothing here simulates agents. Every function reuses the Fig 6 code path; only the window changes.

Labelling note: `build_state_features_df` uses `min_periods=3` for every rolling feature, so at any window >= 3
trials 1-2 of a session are unlabelled and trials 3..(window - 1) are labelled from a partial window. All windows
therefore label the same trials; `agreement_full_window_only` repeats the comparison on trials whose window is
complete at every window compared (position in session >= the largest window).
"""

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from ..features import state_features
from . import kmeans_states as ks, fig6_kmeans as f6

STATES_3 = ks.STATES_3
STATES_4 = ks.STATES_4
KEY_COLS = ["Animal_Name", "Session_ID", "Trial"]


# ---------------------------------------------------------------- one window
def states_at_window(df_raw, cfg, kc, window):
    """Features rebuilt at `window` (data selection of `state_taxonomy`), K-means (config `kmeans_states`) refitted
    and applied. Returns (labelled trial frame, model dict)."""
    d = state_features.build_state_features_df(df_raw, cfg["task_type"], cfg["prob_condition"], int(window))
    km = ks.fit_kmeans_states(d, list(kc["features"]), kc["k"], kc["seed"], kc["n_init"])
    d = ks.assign_states(d, km, kc["signed_col"])
    d["Pos_In_Session"] = d.groupby("Session_ID").cumcount() + 1
    return d, km


def model_selection(df, kc):
    """Fig 6c criteria at this window: silhouette and resampling stability for k in `k_range`."""
    feats = list(kc["features"])
    sil = ks.silhouette_by_k(df, feats, kc["k_range"], kc["seed"], kc["n_init"])
    stab = ks.stability_by_k(df, feats, kc["k_range"], kc["stability_n_boot"], kc["seed"])
    return {"silhouette_by_k": sil, "stability_by_k": stab,
            "best_k_silhouette": int(max(sil, key=sil.get)),
            "best_k_stability": int(max(stab, key=lambda k: stab[k]["mean_ari"]))}


# ---------------------------------------------------------------- agreement with the reference window
def _check_aligned(a, b):
    assert len(a) == len(b) and (a[KEY_COLS].to_numpy() == b[KEY_COLS].to_numpy()).all(), \
        "trial frames at the two windows are not row-aligned"


def agreement(df_w, df_ref, min_pos=None):
    """Trials labelled at both windows (optionally only position-in-session >= min_pos): pooled and per-animal
    fraction with the same state name (4-state: Left/Right Bias split; 3-state: merged), the fraction expected by
    chance from the two marginals, and the ARI. Also the 4-state contingency table (rows = reference window)."""
    _check_aligned(df_w, df_ref)
    j = pd.DataFrame({"Animal_Name": df_ref["Animal_Name"].to_numpy(),
                      "ref4": df_ref["KMeans_State"].to_numpy(), "w4": df_w["KMeans_State"].to_numpy(),
                      "ref3": df_ref["KMeans_State3"].to_numpy(), "w3": df_w["KMeans_State3"].to_numpy(),
                      "pos": df_ref["Pos_In_Session"].to_numpy()})
    j = j.dropna(subset=["ref4", "w4"])
    if min_pos is not None:
        j = j[j["pos"] >= min_pos]
    pooled = {"n_trials": int(len(j))}
    for tag, a, b in [("4state", "ref4", "w4"), ("3state", "ref3", "w3")]:
        pa, pb = j[a].value_counts(normalize=True), j[b].value_counts(normalize=True)
        pooled[f"frac_same_{tag}"] = float((j[a] == j[b]).mean())
        pooled[f"frac_same_chance_{tag}"] = float(sum(pa.get(s, 0) * pb.get(s, 0) for s in set(pa.index) | set(pb.index)))
        pooled[f"ari_{tag}"] = float(adjusted_rand_score(j[a], j[b]))
    a4 = f6.agreement_by_animal(j, "ref4", "w4").rename(columns={"ari": "ari_4state", "frac_matched": "frac_same_4state",
                                                               "frac_matched_chance": "frac_same_chance_4state"})
    a3 = f6.agreement_by_animal(j, "ref3", "w3").rename(columns={"ari": "ari_3state", "frac_matched": "frac_same_3state",
                                                               "frac_matched_chance": "frac_same_chance_3state"})
    per_animal = a4.merge(a3.drop(columns="n_trials"), on="animal")
    ct = pd.crosstab(j["ref4"], j["w4"]).reindex(index=STATES_4, columns=STATES_4).fillna(0).astype(int)
    return pooled, per_animal, ct


# ---------------------------------------------------------------- per animal and state
def dwell_by_animal(df, state_col="KMeans_State", states=STATES_4, animal_col="Animal_Name", session_col="Session_ID"):
    """Per (animal, state): mean run length of consecutive trials with the same state within a session (an
    unlabelled trial ends a run; runs cut by the session start or end are kept as they are), and the number of
    runs."""
    d = df.sort_values([session_col, "Trial"])
    lab = d[state_col]
    new_run = (lab != lab.groupby(d[session_col]).shift(1)) | lab.isna()
    run_id = new_run.cumsum()
    runs = pd.DataFrame({"animal": d[animal_col], "state": lab, "run": run_id}).dropna(subset=["state"])
    runs = runs.groupby(["animal", "run"]).agg(state=("state", "first"), length=("state", "size")).reset_index()
    rows = []
    for a, g in runs.groupby("animal"):
        for s in states:
            gs = g[g["state"] == s]
            rows.append({"animal": a, "state": s, "dwell_mean": float(gs["length"].mean()) if len(gs) else np.nan,
                         "n_runs": int(len(gs))})
    return pd.DataFrame(rows)


def per_animal_metrics(df, df_prev, states=STATES_4, state_col="KMeans_State", prev_col="KMeans_State_prev"):
    """Long frame, one row per (animal, state): occupancy (fraction), dwell_mean, win_stay, lose_switch (own-window
    labels) and win_stay_prev, lose_switch_prev (previous-window control labels, as Fig 6g)."""
    occ = f6.occupancy_by_animal(df, state_col, states)[["animal", "state", "fraction", "n_trials_state"]]
    dw = dwell_by_animal(df, state_col, states)
    ws = f6.wsls_by_state_animal(df, state_col, states)[["animal", "state", "win_stay", "lose_switch"]]
    wp = f6.wsls_by_state_animal(df_prev, prev_col, states)[["animal", "state", "win_stay", "lose_switch"]] \
        .rename(columns={"win_stay": "win_stay_prev", "lose_switch": "lose_switch_prev"})
    return occ.merge(dw, on=["animal", "state"], how="left").merge(ws, on=["animal", "state"], how="left") \
              .merge(wp, on=["animal", "state"], how="left")


# ---------------------------------------------------------------- statistics (n = animals)
def holm(pvals):
    """Holm-Bonferroni adjusted p-values (same order as given; NaN kept)."""
    p = np.asarray(pvals, float); ok = np.isfinite(p); out = np.full_like(p, np.nan)
    idx = np.where(ok)[0]; order = idx[np.argsort(p[idx])]; m = len(order); running = 0.0
    for r, i in enumerate(order):
        running = max(running, min(1.0, (m - r) * p[i])); out[i] = running
    return out


def window_tests(long, windows, ref, metrics, states):
    """For each metric, state and window != ref: paired t-test across animals, window vs ref
    (`fig6_kmeans.paired_t`), with Holm adjustment over the state x window tests of each metric."""
    out = {}
    for m in metrics:
        res = {}
        for s in states:
            wide = long[long["state"] == s].pivot(index="animal", columns="window", values=m)
            for w in windows:
                if w == ref:
                    continue
                r = f6.paired_t(wide.rename(columns=str), str(w), str(ref))
                res[f"{s}|{w}_vs_{ref}"] = r
        adj = holm([r["p"] for r in res.values()])
        for (k, r), pa in zip(res.items(), adj):
            r["p_holm_within_metric"] = float(pa)
        out[m] = res
    return out


def summary_by_window(long, windows, metrics, states):
    """Mean and SEM across animals per metric, state and window."""
    out = {}
    for m in metrics:
        out[m] = {}
        for s in states:
            g = long[long["state"] == s].groupby("window")[m]
            out[m][s] = {str(w): {"mean": float(g.mean().get(w, np.nan)), "sem": float(g.sem().get(w, np.nan)),
                                  "n_animals": int(g.count().get(w, 0))} for w in windows}
    return out


def exploit_vs_explore_wsls(long, windows):
    """Fig 6g contrast at every window: paired t-test across animals, Exploitation vs Exploration, for win-stay and
    lose-switch with own-window and previous-window labels."""
    out = {}
    for w in windows:
        d = long[long["window"] == w]
        out[str(w)] = {m: f6.paired_t(d.pivot(index="animal", columns="state", values=m), "Exploitation", "Exploration")
                       for m in ("win_stay", "lose_switch", "win_stay_prev", "lose_switch_prev")}
    return out


def agreement_by_boundary_distance(df_w, df_ref, max_dist=5, session_col="Session_ID"):
    """Where do the two windows disagree? For every trial labelled at both windows, the distance (trials) to the
    nearest change of the reference window's 4-state label within the session (0 = the trial on which the label
    changes, or the trial before it); fraction with the same 4-state name per distance (distances >= max_dist
    pooled). Returns a frame: distance, n_trials, frac_same, share_of_all_disagreements."""
    _check_aligned(df_w, df_ref)
    ref = df_ref["KMeans_State"]
    sess = df_ref[session_col]
    change = (ref != ref.groupby(sess).shift(1)) & ref.groupby(sess).shift(1).notna() & ref.notna()
    pos = df_ref.groupby(sess).cumcount().to_numpy()
    dist = np.full(len(df_ref), np.inf)
    for s, idx in df_ref.groupby(sess).indices.items():
        ch = pos[idx][change.to_numpy()[idx]]          # positions where the label changes (trial t vs t-1)
        if len(ch) == 0:
            continue
        p = pos[idx]
        # a change at position c sits between trials c-1 and c: both are at distance 0
        d_after = np.min(np.abs(p[:, None] - ch[None, :]), axis=1)
        d_before = np.min(np.abs(p[:, None] - (ch[None, :] - 1)), axis=1)
        dist[idx] = np.minimum(d_after, d_before)
    ok = ref.notna().to_numpy() & df_w["KMeans_State"].notna().to_numpy()
    same = (ref.to_numpy() == df_w["KMeans_State"].to_numpy())[ok]
    db = np.minimum(dist[ok], max_dist)
    n_dis = int((~same).sum())
    rows = []
    for k in range(max_dist + 1):
        m = db == k
        rows.append({"distance": f">={k}" if k == max_dist else str(k), "n_trials": int(m.sum()),
                     "frac_same": float(same[m].mean()) if m.any() else np.nan,
                     "share_of_all_disagreements": float((~same[m]).sum() / n_dis) if n_dis else np.nan})
    return pd.DataFrame(rows)
