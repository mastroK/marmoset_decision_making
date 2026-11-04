"""Behavioural states from unsupervised clustering (adopted 2026-11-04).

The paper no longer uses the rule-based classifier. States are defined by
K-means on the three direction-free trial features -- absolute deviation of
the rolling right-choice probability from its block-defined expectation
(Choice_Deviation), rolling reward rate (Rolling_Accuracy) and rolling switch
rate (Rolling_Switch_Rate) -- with k = 3. The cluster with the largest mean
deviation is Bias, which is split into Left and Right Bias by the sign of the
signed deviation; of the other two, the one with the higher reward rate is
Exploitation and the other Exploration. These are the same features, the same
number of states and the same side assignment as the categorical HMM.

Why this feature set (state_taxonomy.kmeans_states in config.yaml): the
previous K-means used the signed and the absolute deviation together, so the
deviation axis counted twice in the Euclidean distance. The direction-free
set has no redundant feature, reproduces the previous four states (ARI 0.985),
and its silhouette and resampling stability both peak at k = 3.

One model is fitted once (on every trial of the 80-20 data set, standardised
with that data) and applied unchanged to any other data set, so a state means
the same thing in every figure and every reward schedule.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score, silhouette_score

STATES_3 = ["Exploitation", "Exploration", "Bias"]
STATES_4 = ["Exploitation", "Exploration", "Left Bias", "Right Bias"]


def fit_kmeans_states(df, features, k=3, seed=42, n_init=20, deviation_col="Choice_Deviation",
                      reward_col="Rolling_Accuracy"):
    """Fit the scaler and K-means on `df` (rows with any missing feature are
    dropped) and name the clusters from their profiles. Returns a model dict
    that `assign_states` applies to any data set."""
    d = df.dropna(subset=features)
    scaler = StandardScaler().fit(d[features].to_numpy(float))
    km = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(scaler.transform(d[features].to_numpy(float)))
    prof = d[features].assign(_c=km.labels_).groupby("_c")[features].mean()
    if k != 3:
        names = {c: f"Cluster {c}" for c in prof.index}
    else:
        bias = prof[deviation_col].idxmax(); rest = prof.drop(bias)
        exploit = rest[reward_col].idxmax(); explore = rest.drop(exploit).index[0]
        names = {bias: "Bias", exploit: "Exploitation", explore: "Exploration"}
    return {"features": list(features), "k": k, "seed": seed, "scaler_mean": scaler.mean_.tolist(),
            "scaler_scale": scaler.scale_.tolist(), "centroids_standardised": km.cluster_centers_.tolist(),
            "cluster_names": {int(c): n for c, n in names.items()},
            "profiles_raw": {names[c]: {f: float(prof.loc[c, f]) for f in features} for c in prof.index},
            "n_trials_fit": int(len(d))}


def _nearest(model, X):
    Z = (X - np.asarray(model["scaler_mean"])) / np.asarray(model["scaler_scale"])
    C = np.asarray(model["centroids_standardised"])
    return np.argmin(((Z[:, None, :] - C[None, :, :]) ** 2).sum(-1), axis=1)


def assign_states(df, model, signed_col="Signed_Deviation", out3="KMeans_State3", out4="KMeans_State"):
    """Label every trial of `df` with the fitted model: `out3` holds
    Exploitation / Exploration / Bias, `out4` splits Bias by the sign of
    `signed_col` (negative = Left Bias). Trials with missing features get NaN."""
    d = df.copy()
    feats = model["features"]
    ok = d[feats].notna().all(axis=1).to_numpy()
    lab3 = pd.Series(np.nan, index=d.index, dtype=object)
    idx = _nearest(model, d.loc[ok, feats].to_numpy(float))
    lab3.loc[ok] = [model["cluster_names"][int(c)] for c in idx]
    d[out3] = lab3
    side = np.where(d[signed_col] < 0, "Left Bias", "Right Bias")
    d[out4] = np.where(d[out3] == "Bias", side, d[out3])
    d.loc[~ok, out4] = np.nan
    return d


def assign_states_prev_window(df, model, rolling_window, out3="KMeans_State3_prev", out4="KMeans_State_prev"):
    """Same labels, but each trial's features are computed from the window
    ending on the PREVIOUS trial, so a trial's own choice and outcome cannot
    shape its own label."""
    from . import state_taxonomy_v7 as sx7
    prev = sx7.rebuild_rolling_features_excluding_current_trial(df, rolling_window)
    lab = assign_states(prev, model, out3=out3, out4=out4)
    d = df.copy(); d[out3] = lab[out3].values; d[out4] = lab[out4].values
    return d


# ---------------------------------------------------------------- label-free validation
def heldout_reproducibility(df, features, k=3, n_folds=5, seed=42, n_init=20, session_col="Session_ID"):
    """For each fold of sessions: assign the held-out sessions with the model
    fitted on the other sessions, cluster the held-out sessions on their own,
    and compare the two partitions (adjusted Rand index)."""
    d = df.dropna(subset=features)
    sessions = np.array(sorted(d[session_col].unique()))
    rng = np.random.default_rng(seed); perm = rng.permutation(sessions)
    folds = np.array_split(perm, n_folds); out = []
    for i, test in enumerate(folds):
        te = d[session_col].isin(test)
        m = fit_kmeans_states(d[~te], features, k=k, seed=seed + i, n_init=n_init)
        a = _nearest(m, d.loc[te, features].to_numpy(float))
        own = KMeans(n_clusters=k, n_init=n_init, random_state=seed + 100 + i).fit(
            StandardScaler().fit_transform(d.loc[te, features].to_numpy(float))).labels_
        out.append({"fold": i, "n_test_sessions": int(len(test)), "ari": float(adjusted_rand_score(a, own))})
    return out


def silhouette_by_k(df, features, k_range, seed=42, n_init=20, sample_size=8000):
    d = df.dropna(subset=features)
    X = StandardScaler().fit_transform(d[features].to_numpy(float))
    return {int(k): float(silhouette_score(X, KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(X).labels_,
                                           sample_size=min(sample_size, len(X)), random_state=seed)) for k in k_range}


def stability_by_k(df, features, k_range, n_boot=30, seed=42, n_init=10, session_col="Session_ID"):
    """Resample sessions with replacement, refit, label the full data set, and
    average the pairwise adjusted Rand index between resamples."""
    d = df.dropna(subset=features)
    sessions = np.array(sorted(d[session_col].unique())); groups = {s: g for s, g in d.groupby(session_col)}
    X_all = d[features].to_numpy(float); rng = np.random.default_rng(seed); out = {}
    for k in k_range:
        labs = []
        for b in range(n_boot):
            db = pd.concat([groups[s] for s in rng.choice(sessions, len(sessions), replace=True)])
            sc = StandardScaler().fit(db[features].to_numpy(float))
            km = KMeans(n_clusters=k, n_init=n_init, random_state=seed + b).fit(sc.transform(db[features].to_numpy(float)))
            labs.append(km.predict(sc.transform(X_all)))
        aris = [adjusted_rand_score(labs[i], labs[j]) for i in range(n_boot) for j in range(i + 1, n_boot)]
        out[int(k)] = {"mean_ari": float(np.mean(aris)), "ci95_low": float(np.percentile(aris, 2.5)),
                       "ci95_high": float(np.percentile(aris, 97.5))}
    return out
