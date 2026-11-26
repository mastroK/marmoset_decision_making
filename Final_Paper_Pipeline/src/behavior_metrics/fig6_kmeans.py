"""Analyses for Figure 6 and Supplementary Figure 4 with K-means states
(rebuilt 2026-11-04; the rule-based classifier is no longer used).

States come from `kmeans_states.fit_kmeans_states` (one model on every 80-20
trial, config `kmeans_states`) and `kmeans_states.assign_states`
(`KMeans_State3` = Exploitation / Exploration / Bias, `KMeans_State` = Bias
split into Left / Right Bias by the sign of `Signed_Deviation`). Nothing here
refers to a rule-based label: every validation compares the K-means partition
with a label-free alternative (a refit on held-out sessions, a categorical HMM
named by its own emission profile, a Random Forest trained on lagged
behaviour) and every per-animal statistic uses n = animals.

Contents
  - descriptive: per-animal feature profiles, occupancy, example session
  - model selection: inertia / silhouette / Davies-Bouldin / Calinski-Harabasz
    per k (resampling stability and silhouette come from `kmeans_states`)
  - categorical HMM (`fit_categorical_hmm`, `decode_hmm`, `hmm_cv_decode`):
    the published categorical-joint model of `state_clustering.
    run_categorical_hmm_validation` (same lattice symbols, warm-up drop,
    restarts, Dirichlet emission prior, K-means-initialised emissions), but
    fitted without any rule-based target: states are named from their
    emission profile with the K-means rule (highest expected deviation =
    Bias; of the rest, higher expected reward rate = Exploitation)
  - Random Forest recovery of the K-means labels from lagged predictors,
    held out by session (`rf_cv_predict`)
  - win-stay / lose-switch by state per animal
  - the previous 4-feature K-means (Supp Fig 4b)
  - per-animal t-tests returning plain dicts for the manifests
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (adjusted_rand_score, balanced_accuracy_score, accuracy_score,
                             confusion_matrix, davies_bouldin_score, calinski_harabasz_score)
from hmmlearn import hmm as hmmlearn

from . import kmeans_states as ks

STATES_3 = ks.STATES_3
STATES_4 = ks.STATES_4


# ---------------------------------------------------------------- session folds
def session_folds(df, n_folds, seed, session_col="Session_ID"):
    """The five session folds used by every held-out analysis here: sorted
    session IDs permuted with `default_rng(seed)` and split into `n_folds`
    near-equal parts -- the same folds `kmeans_states.heldout_reproducibility`
    builds, so panel f's three held-out checks share one partition."""
    sessions = np.array(sorted(df[session_col].unique()))
    perm = np.random.default_rng(seed).permutation(sessions)
    return [list(f) for f in np.array_split(perm, n_folds)]


def heldout_assignment_vs_full(df, features, model_full, k, n_folds, seed, n_init, session_col="Session_ID"):
    """Complement to `heldout_reproducibility`: for each fold, label the
    held-out sessions with the model fitted on the other folds and with the
    model fitted on everything, and compare (ARI). Asks whether leaving the
    sessions out of the fit changes their labels at all."""
    d = df.dropna(subset=features)
    out = []
    for i, test in enumerate(session_folds(d, n_folds, seed, session_col)):
        te = d[session_col].isin(test)
        m = ks.fit_kmeans_states(d[~te], features, k=k, seed=seed + i, n_init=n_init)
        a = ks._nearest(m, d.loc[te, features].to_numpy(float))
        b = ks._nearest(model_full, d.loc[te, features].to_numpy(float))
        out.append({"fold": i, "ari": float(adjusted_rand_score(a, b))})
    return out


# ---------------------------------------------------------------- descriptive
def feature_profiles_by_animal(df, features, state_col="KMeans_State", states=STATES_4, animal_col="Animal_Name"):
    """One row per (animal, state, feature): the mean feature value over that
    animal's trials in the state, plus the trial count."""
    d = df.dropna(subset=[state_col])
    rows = []
    for (a, s), g in d.groupby([animal_col, state_col]):
        if s not in states:
            continue
        for f in features:
            rows.append({"animal": a, "state": s, "feature": f, "value": float(g[f].mean()), "n_trials": int(len(g))})
    return pd.DataFrame(rows)


def occupancy_by_animal(df, state_col="KMeans_State", states=STATES_4, animal_col="Animal_Name"):
    """One row per (animal, state): fraction of the animal's labelled trials in
    the state (trials with missing features, i.e. the first two of each
    session, are excluded from the denominator)."""
    d = df.dropna(subset=[state_col])
    rows = []
    for a, g in d.groupby(animal_col):
        frac = g[state_col].value_counts(normalize=True)
        for s in states:
            rows.append({"animal": a, "state": s, "fraction": float(frac.get(s, 0.0)),
                         "n_trials_state": int((g[state_col] == s).sum()), "n_trials_animal": int(len(g))})
    return pd.DataFrame(rows)


def select_example_session(df, state_col="KMeans_State", states=STATES_4, min_blocks=3, session_col="Session_ID",
                           animal_col="Animal_Name"):
    """Representative example session, by a stated rule: among sessions whose
    length lies within the inter-quartile range of session lengths, that have
    at least `min_blocks` blocks and contain all four states, the session
    whose state occupancy is closest (total-variation distance) to the
    occupancy pooled over all trials. Returns (session_id, info dict)."""
    d = df.dropna(subset=[state_col])
    pooled = d[state_col].value_counts(normalize=True).reindex(states).fillna(0)
    lengths = d.groupby(session_col).size()
    q1, q3 = lengths.quantile([0.25, 0.75])
    cand = []
    for sid, g in d.groupby(session_col):
        occ = g[state_col].value_counts(normalize=True).reindex(states).fillna(0)
        if not (q1 <= len(g) <= q3) or g["BlockCount"].nunique() < min_blocks or (occ == 0).any():
            continue
        cand.append((0.5 * float(np.abs(occ - pooled).sum()), sid, g))
    tv, sid, g = min(cand, key=lambda c: c[0])
    occ = g[state_col].value_counts(normalize=True).reindex(states).fillna(0)
    return sid, {"session_id": str(sid), "animal": str(g[animal_col].iloc[0]), "n_trials": int(len(g)),
                 "n_blocks": int(g["BlockCount"].nunique()), "tv_distance_to_pooled_occupancy": tv,
                 "occupancy": {s: float(occ[s]) for s in states}, "n_candidate_sessions": len(cand),
                 "selection_rule": (f"length within IQR of session lengths ({int(q1)}-{int(q3)} trials), "
                                    f">= {min_blocks} blocks, all four states present; minimum total-variation "
                                    "distance between the session's state occupancy and the pooled occupancy")}


def select_example_window(df, session_id, window, state_col="KMeans_State", states=STATES_4,
                          session_col="Session_ID"):
    """Trial window of `window` trials of the example session to display, by
    the same rule: among windows that start on a block's first trial and
    contain all four states, the one whose occupancy is closest
    (total-variation distance) to the pooled occupancy. Returns
    (window trials, info dict)."""
    pooled = df[state_col].dropna().value_counts(normalize=True).reindex(states).fillna(0)
    s = df[df[session_col] == session_id].sort_values("Trial").reset_index(drop=True)
    starts = s.index[s["BlockCount"].ne(s["BlockCount"].shift())].tolist()
    best = None
    for st in starts:
        w = s.iloc[st:st + window]
        if len(w) < window:
            break
        occ = w[state_col].value_counts(normalize=True).reindex(states).fillna(0)
        if (occ == 0).any():
            continue
        tv = 0.5 * float(np.abs(occ - pooled).sum())
        if best is None or tv < best[0]:
            best = (tv, st, w)
    tv, st, w = best
    return w, {"window_trials": int(window), "first_trial_index_in_session": int(st + 1),
               "last_trial_index_in_session": int(st + len(w)), "first_trial": int(w["Trial"].iloc[0]),
               "last_trial": int(w["Trial"].iloc[-1]), "tv_distance_to_pooled_occupancy": tv,
               "selection_rule": "window starting on a block's first trial, all four states present, minimum "
                                 "total-variation distance to the pooled occupancy"}


# ---------------------------------------------------------------- model selection
def kmeans_criteria_by_k(df, features, k_range, seed=42, n_init=20):
    """Inertia (within-cluster sum of squares), Davies-Bouldin and
    Calinski-Harabasz per k, on standardised features of every trial (same
    scaler / seed / n_init as `kmeans_states.silhouette_by_k`, so the
    partitions are the ones whose silhouette is reported)."""
    d = df.dropna(subset=features)
    X = StandardScaler().fit_transform(d[features].to_numpy(float))
    out = {}
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(X)
        out[int(k)] = {"inertia": float(km.inertia_), "davies_bouldin": float(davies_bouldin_score(X, km.labels_)),
                       "calinski_harabasz": float(calinski_harabasz_score(X, km.labels_))}
    return out


# ---------------------------------------------------------------- previous 4-feature K-means (Supp Fig 4b)
def fit_previous_kmeans4(df, features4, k=4, seed=42, n_init=20, deviation_col="Choice_Deviation",
                         signed_col="Signed_Deviation", reward_col="Rolling_Accuracy", out="KMeans4_prev"):
    """The K-means used before 2026-11-04: four features including the signed
    deviation, k = 4, standardised, one fit on every trial. Clusters are named
    from their profiles: the two with the largest mean absolute deviation are
    the bias clusters (negative mean signed deviation = Left Bias); of the
    other two, the higher reward rate is Exploitation. Returns (labelled df,
    raw profiles)."""
    d = df.copy()
    ok = d[features4].notna().all(axis=1)
    X = StandardScaler().fit_transform(d.loc[ok, features4].to_numpy(float))
    km = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(X)
    prof = d.loc[ok, features4].assign(_c=km.labels_).groupby("_c").mean()
    bias = prof[deviation_col].nlargest(2).index
    rest = prof.drop(bias)
    exploit = rest[reward_col].idxmax()
    names = {exploit: "Exploitation", rest.drop(exploit).index[0]: "Exploration"}
    for c in bias:
        names[c] = "Left Bias" if prof.loc[c, signed_col] < 0 else "Right Bias"
    d[out] = pd.Series(np.nan, index=d.index, dtype=object)
    d.loc[ok, out] = [names[c] for c in km.labels_]
    return d, {names[c]: {f: float(prof.loc[c, f]) for f in features4} for c in prof.index}


def contingency(df, col_rows, col_cols, rows=STATES_4, cols=STATES_4):
    d = df.dropna(subset=[col_rows, col_cols])
    ct = pd.crosstab(d[col_rows], d[col_cols]).reindex(index=rows, columns=cols).fillna(0).astype(int)
    return ct, float(adjusted_rand_score(d[col_rows], d[col_cols])), float((d[col_rows] == d[col_cols]).mean())


# ---------------------------------------------------------------- categorical HMM
def _prepare_hmm_trials(df, features, n_trials_drop, session_col="Session_ID"):
    """Session-sorted trials with every feature present, after dropping the
    first `n_trials_drop` trials of each session (warm-up of the 5-trial
    rolling window, where the features are not yet on the 0.2 lattice)."""
    d = df.dropna(subset=features).sort_values([session_col, "Trial"]).copy()
    d = d[d.groupby(session_col).cumcount() >= n_trials_drop]
    return d


def _lengths(d, session_col="Session_ID"):
    return d.groupby(session_col, sort=False).size().values


def _lattice(d, features, max_levels=6):
    levels = {f: np.unique(np.round(d[f].values, 6)) for f in features}
    for f, lv in levels.items():
        if len(lv) > max_levels:
            raise ValueError(f"{f} has {len(lv)} distinct values; expected at most {max_levels} lattice levels")
    return levels


def _joint_symbols(d, features, levels):
    n_levels = [len(levels[f]) for f in features]
    codes = np.column_stack([np.searchsorted(levels[f], np.round(d[f].values, 6)) for f in features]).astype(np.int64)
    sym = np.zeros(len(d), dtype=np.int64)
    for j in range(len(features)):
        sym = sym * n_levels[j] + codes[:, j]
    return sym[:, None]


def _joint_level_values(features, levels):
    n_levels = [len(levels[f]) for f in features]
    n_joint = int(np.prod(n_levels))
    return np.array([[levels[f][(s // int(np.prod(n_levels[j + 1:]))) % n_levels[j]] for j, f in enumerate(features)]
                     for s in range(n_joint)])


def _name_hmm_states(expected, features, deviation_col="Choice_Deviation", reward_col="Rolling_Accuracy"):
    """Name HMM states from their emission profile with the K-means rule."""
    ev = pd.DataFrame(expected, columns=features)
    bias = int(ev[deviation_col].idxmax())
    rest = ev.drop(bias)
    exploit = int(rest[reward_col].idxmax())
    explore = int(rest.drop(exploit).index[0])
    return {bias: "Bias", exploit: "Exploitation", explore: "Exploration"}


def fit_categorical_hmm(df, features, n_states, n_trials_drop, n_restarts, seed, emission_prior=2.0,
                        init_label_col=None, levels=None, n_iter=200, session_col="Session_ID"):
    """Categorical-emission HMM on the joint lattice symbol of `features`
    (procedure of `state_clustering.run_categorical_hmm_validation`, without
    any target labels).

    Emission initialisation: if `init_label_col` is given (a 3-state label
    column, e.g. K-means `KMeans_State3`), each state's initial emission table
    is the symbol frequency within one label (+1 pseudo-count) and start /
    transition probabilities are drawn per restart; otherwise all three are
    random per restart (`init_params="ste"`). The restart with the highest
    training log-likelihood is kept. States are named from their expected
    feature values (`_name_hmm_states`). Returns a dict holding the hmmlearn
    model plus everything a manifest needs, all in Exploitation /
    Exploration / Bias order."""
    d = _prepare_hmm_trials(df, features, n_trials_drop, session_col)
    levels = levels or _lattice(d, features)
    J, lengths = _joint_symbols(d, features, levels), _lengths(d, session_col)
    jl = _joint_level_values(features, levels)
    n_joint = len(jl)

    init_em = None
    if init_label_col is not None:
        labs = d[init_label_col].values
        init_em = np.vstack([np.bincount(J[labs == s, 0], minlength=n_joint) + 1.0 for s in STATES_3])
        init_em /= init_em.sum(axis=1, keepdims=True)

    best, best_ll, diags = None, -np.inf, []
    for r in range(n_restarts):
        m = hmmlearn.CategoricalHMM(n_components=n_states, n_features=n_joint, n_iter=n_iter, random_state=seed + r,
                                    init_params="st" if init_em is not None else "ste", params="ste",
                                    emissionprob_prior=emission_prior)
        if init_em is not None:
            m.emissionprob_ = init_em.copy()
        try:
            m.fit(J, lengths=lengths)
        except ValueError:
            diags.append({"restart": r, "fit_failed": True})
            continue
        ll = float(m.score(J, lengths=lengths))
        diags.append({"restart": r, "train_loglik": ll, "converged": bool(m.monitor_.converged)})
        if ll > best_ll:
            best, best_ll = m, ll

    expected = best.emissionprob_ @ jl
    names = _name_hmm_states(expected, features)
    order = [k for s in STATES_3 for k, v in names.items() if v == s]
    trans = best.transmat_[np.ix_(order, order)]
    marg = {}
    for j, f in enumerate(features):
        lv = levels[f]
        mm = np.zeros((n_states, len(lv)))
        for i, k in enumerate(order):
            for li, v in enumerate(lv):
                mm[i, li] = best.emissionprob_[k, jl[:, j] == v].sum()
        marg[f] = {STATES_3[i]: {str(round(float(v), 4)): float(mm[i, li]) for li, v in enumerate(lv)}
                   for i in range(n_states)}
    return {
        "model": best, "names": names, "order": order, "levels": levels, "features": list(features),
        "n_trials_drop": int(n_trials_drop), "emission_prior": float(emission_prior),
        "init": "kmeans_labels" if init_em is not None else "random",
        "n_trials_fit": int(len(d)), "n_sessions_fit": int(len(lengths)), "n_joint_symbols": int(n_joint),
        "train_loglik": float(best_ll), "converged": bool(best.monitor_.converged),
        "selected_restart": int(max((x for x in diags if "train_loglik" in x), key=lambda x: x["train_loglik"])["restart"]),
        "restart_diagnostics": diags,
        "transition_matrix": {STATES_3[i]: {STATES_3[j]: float(trans[i, j]) for j in range(n_states)} for i in range(n_states)},
        "start_prob": {STATES_3[i]: float(best.startprob_[k]) for i, k in enumerate(order)},
        "expected_dwell_trials": {STATES_3[i]: float(1.0 / max(1.0 - trans[i, i], 1e-9)) for i in range(n_states)},
        "emission_expected_values": {STATES_3[i]: {f: float(expected[k, j]) for j, f in enumerate(features)}
                                     for i, k in enumerate(order)},
        "emission_marginals": marg,
        "lattice_levels": {f: [float(v) for v in lv] for f, lv in levels.items()},
    }


def decode_hmm(fit, df, signed_col="Signed_Deviation", session_col="Session_ID", out3="HMM_State3", out4="HMM_State"):
    """Viterbi-decode every session of `df` with a fitted HMM. Returns the
    decoded trials (warm-up dropped) with `out3` (Exploitation / Exploration /
    Bias) and `out4` (Bias split by the sign of `signed_col`, the same side
    rule as K-means)."""
    d = _prepare_hmm_trials(df, fit["features"], fit["n_trials_drop"], session_col)
    raw = fit["model"].predict(_joint_symbols(d, fit["features"], fit["levels"]), lengths=_lengths(d, session_col))
    d[out3] = [fit["names"][int(c)] for c in raw]
    d[out4] = np.where(d[out3] == "Bias", np.where(d[signed_col] < 0, "Left Bias", "Right Bias"), d[out3])
    return d


def hmm_cv_decode(df, features, folds, n_states, n_trials_drop, n_restarts, seed, emission_prior, kmeans_cfg,
                  session_col="Session_ID"):
    """Held-out HMM labels: for each session fold, refit K-means on the other
    folds (for the emission initialisation), fit the HMM on the other folds,
    and decode the held-out sessions. Lattice levels are taken from all trials
    so every fold uses the same symbol alphabet. Returns the decoded held-out
    trials of every fold concatenated, plus per-fold fit summaries."""
    levels = _lattice(_prepare_hmm_trials(df, features, n_trials_drop, session_col), features)
    parts, summ = [], []
    for i, test in enumerate(folds):
        te = df[session_col].isin(test)
        km = ks.fit_kmeans_states(df[~te], kmeans_cfg["features"], kmeans_cfg["k"], kmeans_cfg["seed"] + i,
                                  kmeans_cfg["n_init"])
        train = ks.assign_states(df[~te], km, kmeans_cfg["signed_col"], out3="_init3", out4="_init4")
        fit = fit_categorical_hmm(train, features, n_states, n_trials_drop, n_restarts, seed, emission_prior,
                                  init_label_col="_init3", levels=levels, session_col=session_col)
        dec = decode_hmm(fit, df[te], session_col=session_col)
        dec["fold"] = i
        parts.append(dec)
        summ.append({"fold": i, "n_test_sessions": len(test), "n_test_trials": int(len(dec)),
                     "train_loglik": fit["train_loglik"], "expected_dwell_trials": fit["expected_dwell_trials"]})
    return pd.concat(parts), summ


def hmm_random_init_sensitivity(df, features, n_states, n_trials_drop, n_restarts, seed, emission_prior,
                                reference_col="KMeans_State3", reference_fit=None, session_col="Session_ID"):
    """Initialisation check: fit the HMM `n_restarts` times from fully random
    start / transition / emission parameters (one restart per fit, random
    state seed + r) and, for each, report the training log-likelihood, the
    expected feature values of its emission-named states and the ARI of its
    decoding with `reference_col` (K-means) and with `reference_fit`'s
    decoding (the K-means-initialised HMM). Shows whether the
    K-means-initialised solution is also what random initialisations find."""
    ref_dec = decode_hmm(reference_fit, df, session_col=session_col) if reference_fit is not None else None
    rows = []
    for r in range(n_restarts):
        fit = fit_categorical_hmm(df, features, n_states, n_trials_drop, 1, seed + r, emission_prior,
                                  init_label_col=None, session_col=session_col)
        dec = decode_hmm(fit, df, session_col=session_col)
        row = {"restart": r, "train_loglik": fit["train_loglik"], "converged": fit["converged"],
               "ari_vs_kmeans_3state": float(adjusted_rand_score(dec[reference_col], dec["HMM_State3"])),
               "expected_values": fit["emission_expected_values"], "expected_dwell_trials": fit["expected_dwell_trials"]}
        if ref_dec is not None:
            row["ari_vs_kmeans_init_hmm_3state"] = float(adjusted_rand_score(ref_dec["HMM_State3"], dec["HMM_State3"]))
        rows.append(row)
    return rows


def empirical_dwell_by_animal(df, state_col, states=STATES_3, animal_col="Animal_Name", session_col="Session_ID"):
    """Per animal and state: self-transition probability of a decoded state
    sequence (transitions counted within sessions only) and the implied
    expected dwell 1 / (1 - p_ii), the same formula as the model's."""
    d = df.sort_values([session_col, "Trial"])
    nxt = d.groupby(session_col)[state_col].shift(-1)
    d = d.assign(_next=nxt).dropna(subset=["_next", state_col])
    rows = []
    for a, g in d.groupby(animal_col):
        for s in states:
            gs = g[g[state_col] == s]
            p = float((gs["_next"] == s).mean()) if len(gs) else np.nan
            rows.append({"animal": a, "state": s, "p_self": p, "dwell_trials": 1.0 / max(1.0 - p, 1e-9),
                         "n_transitions_from_state": int(len(gs))})
    return pd.DataFrame(rows)


def agreement_by_animal(df, col_a, col_b, animal_col="Animal_Name"):
    """Per animal: ARI between two partitions, fraction of trials with the
    same state name, and the agreement expected by chance from the two
    marginals (sum over states of p_a * p_b)."""
    d = df.dropna(subset=[col_a, col_b])
    rows = []
    for a, g in d.groupby(animal_col):
        pa = g[col_a].value_counts(normalize=True)
        pb = g[col_b].value_counts(normalize=True)
        rows.append({"animal": a, "ari": float(adjusted_rand_score(g[col_a], g[col_b])),
                     "frac_matched": float((g[col_a] == g[col_b]).mean()),
                     "frac_matched_chance": float(sum(pa.get(s, 0) * pb.get(s, 0) for s in set(pa.index) | set(pb.index))),
                     "n_trials": int(len(g))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- Random Forest
def rf_cv_predict(df, target_col, predictors, folds, seed, n_estimators=300, max_depth=8, session_col="Session_ID"):
    """Random Forest (class_weight balanced) predicting `target_col` from
    `predictors`, held out by session: one forest per fold, trained on the
    other folds' sessions and applied to the held-out sessions. Returns every
    held-out trial with its prediction (`RF_pred`, `fold`) and the per-fold
    impurity-based feature importances."""
    from sklearn.ensemble import RandomForestClassifier
    d = df.dropna(subset=list(predictors) + [target_col])
    parts, imps = [], []
    for i, test in enumerate(folds):
        te = d[session_col].isin(test)
        rf = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, class_weight="balanced",
                                    random_state=seed, n_jobs=-1)
        rf.fit(d.loc[~te, predictors], d.loc[~te, target_col])
        p = d.loc[te].copy()
        p["RF_pred"] = rf.predict(p[predictors])
        p["fold"] = i
        parts.append(p)
        imps.append({"fold": i, **dict(zip(predictors, [float(v) for v in rf.feature_importances_]))})
    return pd.concat(parts), pd.DataFrame(imps)


def rf_scores_by_animal(pred, target_col, classes=STATES_4, animal_col="Animal_Name"):
    """Per animal: balanced accuracy (chance = 1 / n_classes), accuracy and the
    majority-class baseline accuracy on that animal's held-out trials."""
    rows = []
    for a, g in pred.groupby(animal_col):
        rows.append({"animal": a, "balanced_accuracy": float(balanced_accuracy_score(g[target_col], g["RF_pred"])),
                     "accuracy": float(accuracy_score(g[target_col], g["RF_pred"])),
                     "majority_baseline": float(g[target_col].value_counts(normalize=True).max()),
                     "chance_balanced": 1.0 / len(classes), "n_trials": int(len(g))})
    return pd.DataFrame(rows)


def rf_confusion(pred, target_col, classes=STATES_4):
    cm = pd.DataFrame(confusion_matrix(pred[target_col], pred["RF_pred"], labels=classes), index=classes, columns=classes)
    return cm, cm.div(cm.sum(axis=1), axis=0)


# ---------------------------------------------------------------- win-stay / lose-switch by state
def wsls_by_state_animal(df, state_col, states=STATES_4, animal_col="Animal_Name", session_col="Session_ID",
                         unit="session", min_per_session=None):
    """Per (animal, state): win-stay = P(stay on trial t | trial t-1 rewarded)
    and lose-switch = P(switch on trial t | trial t-1 unrewarded), over the
    animal's trials t labelled `state` (t-1 from the same session; the first
    trial of a session has no predecessor and is excluded).

    unit="session" (default since 26 Nov 2026): computed per session and then
    averaged over the animal's sessions, as the Methods state and as Figures
    2-3 do; a (session, state) cell needs wsls.MIN_TRIALS_PER_SESSION_STATE
    trials after a win (after a loss) to contribute. unit="pooled" is the
    previous computation (all the animal's trials in the state pooled)."""
    from .wsls import session_averaged_wsls, MIN_TRIALS_PER_SESSION_STATE
    d = df.sort_values([session_col, "Trial"]).copy()
    d["_prev_out"] = d.groupby(session_col)["Outcome_Binary"].shift(1)
    d = d.dropna(subset=["_prev_out", state_col])
    d = d[d[state_col].isin(states)]
    if unit == "session":
        out = session_averaged_wsls(d, [animal_col, state_col], session_col, "_prev_out", "PhysicalSwitch",
                                    MIN_TRIALS_PER_SESSION_STATE if min_per_session is None else min_per_session)
        return out.rename(columns={animal_col: "animal", state_col: "state"})
    rows = []
    for (a, s), g in d.groupby([animal_col, state_col]):
        w, l = g[g["_prev_out"] == 1], g[g["_prev_out"] == 0]
        rows.append({"animal": a, "state": s,
                     "win_stay": float((w["PhysicalSwitch"] == 0).mean()) if len(w) else np.nan,
                     "lose_switch": float((l["PhysicalSwitch"] == 1).mean()) if len(l) else np.nan,
                     "n_win": int(len(w)), "n_lose": int(len(l))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- statistics (n = animals)
def paired_t(wide, a, b):
    """Paired t-test across animals of column `a` vs column `b` of a wide
    (animal x condition) frame. Returns a plain dict."""
    w = wide[[a, b]].dropna()
    t, p = stats.ttest_rel(w[a], w[b])
    diff = w[a] - w[b]
    return {"contrast": f"{a} vs {b}", "test": "paired t-test across animals", "n_animals": int(len(w)),
            "df": int(len(w) - 1), "t": float(t), "p": float(p),
            "mean_a": float(w[a].mean()), "sem_a": float(w[a].sem()), "mean_b": float(w[b].mean()),
            "sem_b": float(w[b].sem()), "mean_diff": float(diff.mean()), "sem_diff": float(diff.sem()),
            "n_animals_a_gt_b": int((diff > 0).sum())}


def one_sample_t(values, mu, label=""):
    """One-sample t-test of per-animal values against `mu`. Returns a plain dict."""
    v = pd.Series(values).dropna()
    t, p = stats.ttest_1samp(v, mu)
    return {"contrast": label, "test": "one-sample t-test across animals", "null_value": float(mu),
            "n_animals": int(len(v)), "df": int(len(v) - 1), "t": float(t), "p": float(p),
            "mean": float(v.mean()), "sem": float(v.sem()), "min": float(v.min()), "max": float(v.max())}


def mean_sem_by(long, group_col, value_col, order):
    g = long.groupby(group_col)[value_col]
    return pd.DataFrame({group_col: order, "mean": g.mean().reindex(order).values, "sem": g.sem().reindex(order).values,
                         "n_animals": g.count().reindex(order).values})
