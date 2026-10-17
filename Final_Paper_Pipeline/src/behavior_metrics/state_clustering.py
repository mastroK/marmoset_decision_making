"""K-Means (Fig 6) and Gaussian-HMM (Supp Fig 4) validation of the
`classify_state_v3` state-classifier target, both on a held-out test split.

Ported from _source_archive/by_figure/Fig6/07b_KMEANS_Final.ipynb,
CHUNK 2 (K-Means, lines 4033-4155) and CHUNK 3 (HMM, lines 5964-6175).

Feature sets (every function takes an explicit `features` list; the
callers read it from config.yaml): K-Means uses `state_taxonomy.features`
(['Signed_Deviation','Choice_Deviation','Rolling_Accuracy','Rolling_Switch_Rate']).

HMM (Fig 6 panels d/e, Supp Fig 4c, RA2, RA5). Since 2026-10-16 (evening)
the published model is `run_categorical_hmm_validation`: a categorical-
emission HMM on the native lattice levels of the three direction-free
features `state_taxonomy.hmm.features`
(['Choice_Deviation','Rolling_Accuracy','Rolling_Switch_Rate']), no signed
feature, no weighting, no standardization, no jitter. The previous published
model, `run_hmm_validation` (diagonal Gaussian HMM on
`state_taxonomy.hmm.gaussian.features` =
['Abs_Deviation','Choice_Deviation','Rolling_Accuracy','Rolling_Switch_Rate'],
the source's as-run CHUNK 3 FEATURES_HMM with Abs_Deviation ==
Choice_Deviation, i.e. the absolute deviation at weight 2 after
standardization), is kept for the Fig 6 diagnostics
(`hmm_feature_set_check`, `hmm_principled_alternatives`), which document why
the Gaussian needs that weighting (lattice collapse) and why the joint
categorical model does not. The two feature lists were unified (HMM given
the K-Means list) from 2026-09 until 2026-10-16; that gave the Gaussian HMM a
one-sided Bias state, see Fig6.json `hmm_feature_set_check`.
"""

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score, silhouette_score, silhouette_samples
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from hmmlearn import hmm as hmmlearn


def hungarian_match(true_labels, cluster_labels, label_names, n_clusters):
    """Match cluster IDs to state names via the Hungarian algorithm. (lines 94-110)"""
    n = len(label_names)
    label_to_idx = {l: i for i, l in enumerate(label_names)}
    true_idx = np.array([label_to_idx[l] for l in true_labels])
    cost = np.zeros((n, n_clusters))
    for i in range(n):
        for j in range(n_clusters):
            cost[i, j] = -np.sum((true_idx == i) & (cluster_labels == j))
    row_ind, col_ind = linear_sum_assignment(cost)
    mapping, matched = {}, set()
    for r, c in zip(row_ind, col_ind):
        mapping[c] = label_names[r]
        matched.add(c)
    for j in range(n_clusters):
        if j not in matched:
            mapping[j] = f"Cluster_{j}"
    return mapping


def train_test_split_sessions(df, test_size, seed):
    sessions_all = df["Session_ID"].unique()
    train_sessions, test_sessions = train_test_split(sessions_all, test_size=test_size, random_state=seed)
    return train_sessions, test_sessions


def run_kmeans_validation(df, target_col, classes, features, train_sessions, test_sessions,
                            k_range, k_best, seed, pca_n_components=3, pca_subsample_per_session=30):
    """Model selection (silhouette/BIC/AIC over k_range) + final K-Means fit
    at k_best, ARI on train and (honest) held-out test, plus a PCA
    projection of the test set for the publication figure's scatter panels.
    (lines 4061-4143 for the fit/ARI; lines 5362-5678 -- the source's later,
    final revision of the same "PUBLICATION FIGURE" cell, which resamples
    30 trials/session for the PCA scatter rather than CHUNK 2's original 40
    -- for the PCA projection/subsample.)
    """
    def _prepare(sessions):
        return (
            df.loc[df["Session_ID"].isin(sessions)]
            .loc[df[target_col] != "Unknown"]
            .dropna(subset=features + [target_col])
            .copy().reset_index(drop=True)
        )

    df_train = _prepare(train_sessions)
    df_test = _prepare(test_sessions)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(df_train[features])
    X_test = scaler.transform(df_test[features])

    sil, bic, aic = [], [], []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=seed, n_init=10)
        kml = km.fit_predict(X_train)
        sil.append(float(silhouette_score(X_train, kml, sample_size=5000, random_state=seed)))
        gmm = GaussianMixture(n_components=k, random_state=seed, n_init=5, covariance_type="full")
        gmm.fit(X_train)
        bic.append(float(gmm.bic(X_train)))
        aic.append(float(gmm.aic(X_train)))

    best_k_sil = list(k_range)[int(np.argmax(sil))]
    best_k_bic = list(k_range)[int(np.argmin(bic))]

    km_final = KMeans(n_clusters=k_best, random_state=seed, n_init=20)
    km_final.fit(X_train)

    train_labels = km_final.predict(X_train)
    mapping = hungarian_match(df_train[target_col], train_labels, classes, k_best)
    df_train = df_train.copy()
    df_train["KMeans_State"] = pd.Series(train_labels).map(mapping).values
    ari_train = float(adjusted_rand_score(df_train[target_col], df_train["KMeans_State"]))

    test_labels = km_final.predict(X_test)
    df_test = df_test.copy()
    df_test["KMeans_State"] = pd.Series(test_labels).map(mapping).values
    ari_test = float(adjusted_rand_score(df_test[target_col], df_test["KMeans_State"]))

    profiles = pd.DataFrame(scaler.inverse_transform(km_final.cluster_centers_), columns=features)
    profiles.index = [mapping[i] for i in range(k_best)]
    profiles = profiles.reindex(classes)

    # PCA projection of the test set, for the publication figure's scatter panels
    pca = PCA(n_components=pca_n_components, random_state=seed)
    pca.fit(X_train)
    X_pca_test = pca.transform(X_test)
    df_test["PC1"] = X_pca_test[:, 0]
    df_test["PC2"] = X_pca_test[:, 1]
    df_test["PC3"] = X_pca_test[:, 2]
    df_plot = (
        df_test.groupby("Session_ID", group_keys=False)
        .apply(lambda x: x.sample(min(len(x), pca_subsample_per_session), random_state=seed))
        .reset_index(drop=True).copy()
    )
    rng = np.random.default_rng(seed)
    for col in ("PC1", "PC2", "PC3"):
        df_plot[f"{col}_j"] = df_plot[col] + rng.normal(0, 0.03, len(df_plot))

    return {
        "k_range": list(k_range),
        "silhouette_by_k": sil,
        "bic_by_k": bic,
        "aic_by_k": aic,
        "best_k_silhouette": int(best_k_sil),
        "best_k_bic": int(best_k_bic),
        "k_used": int(k_best),
        "n_train_trials": int(len(df_train)),
        "n_test_trials": int(len(df_test)),
        "ari_train": ari_train,
        "ari_test": ari_test,
        "cluster_profiles": profiles.round(4).to_dict(orient="index"),
        "pca_explained_variance": [float(v) for v in pca.explained_variance_ratio_],
        "pca_df_plot": df_plot[[target_col, "PC1_j", "PC2_j", "PC3_j"]],
        # Full (non-subsampled) per-trial test set with its K-Means cluster
        # assignment attached -- added so callers (e.g. Fig 6 panel a's
        # example-session trace) can pick a single session and show every
        # one of its trials colored by "KMeans_State", rather than only the
        # per-session-subsampled points used for the PCA scatter above.
        "df_test_classified": df_test,
    }


class _CovarianceFlooredGaussianHMM(hmmlearn.GaussianHMM):
    """GaussianHMM whose per-state diagonal variances are floored at
    `covariance_floor` after EVERY M-step. hmmlearn (0.3.x) applies its
    `min_covar` constructor argument only when initialising `covars_`
    (``_init``), never inside ``_do_mstep`` -- so raising `min_covar` does
    not stop EM from shrinking a state's variance onto one quantization
    level of the 0.2-step rolling features. Diagnostic only (Fig 6
    `hmm_feature_set_check`, variant `abs_only_covfloor`); the default
    pipeline fit never uses this class.
    """

    def __init__(self, *args, covariance_floor=0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.covariance_floor = covariance_floor

    def _do_mstep(self, stats):
        super()._do_mstep(stats)
        if self.covariance_floor > 0 and self.covariance_type == "diag":
            self._covars_ = np.maximum(self._covars_, self.covariance_floor)


def run_hmm_validation(df, target_3_col, target_v3_col, features, train_sessions, test_sessions,
                         n_states, n_trials_drop, n_restarts, seed, covariance_floor=None):
    """Gaussian-HMM validation, K-Means-initialized emission means, ARI on a
    held-out test split, plus transition matrix / dwell times.
    (lines 6002-6175)

    `covariance_floor` (optional, default None -- unchanged behaviour): a
    floor on every state's diagonal variance in STANDARDIZED feature units,
    enforced after each EM M-step via `_CovarianceFlooredGaussianHMM` (and
    also passed as hmmlearn's init-only `min_covar`). Added for the Fig 6
    HMM feature-set check only; the pipeline's default fit passes None.
    """
    def _prepare(sessions):
        out = (
            df.loc[df["Session_ID"].isin(sessions)]
            .loc[df[target_v3_col] != "Unknown"]
            .dropna(subset=features + [target_3_col, target_v3_col, "High_Prob_Is_Right"])
            .sort_values(["Session_ID", "Trial"])
            .copy().reset_index(drop=True)
        )
        out["_tis"] = out.groupby("Session_ID").cumcount()
        out = out[out["_tis"] >= n_trials_drop].drop("_tis", axis=1).reset_index(drop=True)
        return out

    df_train = _prepare(train_sessions)
    df_test = _prepare(test_sessions)

    train_lengths = df_train.groupby("Session_ID", sort=False).size().values
    test_lengths = df_test.groupby("Session_ID", sort=False).size().values

    scaler = StandardScaler()
    X_train = scaler.fit_transform(df_train[features])
    X_test = scaler.transform(df_test[features])
    rng = np.random.default_rng(seed)
    X_train_fit = X_train + rng.normal(0, 0.01, X_train.shape)
    X_test_fit = X_test + rng.normal(0, 0.01, X_test.shape)

    classes_3 = sorted(df_train[target_3_col].unique())
    km3 = KMeans(n_clusters=n_states, random_state=seed, n_init=20)
    km3.fit(X_train)
    mapping_km3 = hungarian_match(df_train[target_3_col], km3.predict(X_train), classes_3, n_states)
    order_init = [k for k, v in sorted(mapping_km3.items(), key=lambda x: classes_3.index(x[1]))]
    init_means = km3.cluster_centers_[order_init]

    best_model, best_ll = None, -np.inf
    restart_diagnostics = []
    for restart in range(n_restarts):
        try:
            if covariance_floor is None:
                model = hmmlearn.GaussianHMM(
                    n_components=n_states, covariance_type="diag", n_iter=200,
                    random_state=seed + restart, verbose=False, init_params="stc", params="stmc",
                )
            else:
                model = _CovarianceFlooredGaussianHMM(
                    n_components=n_states, covariance_type="diag", n_iter=200,
                    random_state=seed + restart, verbose=False, init_params="stc", params="stmc",
                    min_covar=covariance_floor, covariance_floor=covariance_floor,
                )
            model.means_ = init_means.copy()
            model.fit(X_train_fit, lengths=train_lengths)
            ll = model.score(X_train_fit, lengths=train_lengths)
            if ll > best_ll:
                best_ll, best_model = ll, model
        except ValueError:
            restart_diagnostics.append({"restart": restart, "fit_failed": True})
            continue
        # Per-restart diagnostics (additive; reported alongside the selected
        # model, never used to select it -- selection stays max train
        # log-likelihood, as above). Added for the Fig 6 HMM feature-set
        # check (notebooks/Fig6.ipynb, manifest key `hmm_feature_set_check`):
        # the rolling features are quantized in 0.2 steps (5-trial windows),
        # so some restarts collapse a state onto one quantization level and
        # win on likelihood without recovering any Bias trials. Recording
        # every restart's held-out ARI and Left/Right-Bias recall into the
        # HMM Bias state makes that visible instead of hidden.
        map_r = hungarian_match(
            df_train[target_3_col], model.predict(X_train_fit, lengths=train_lengths), classes_3, n_states
        )
        pred_r = pd.Series(model.predict(X_test_fit, lengths=test_lengths)).map(map_r).values
        true_v3 = df_test[target_v3_col].values
        # "Bias" for the 3-state target; {"Left Bias", "Right Bias"} when the
        # target itself is the 4-class label (n_states=4 diagnostic variant).
        bias_labels = [c for c in classes_3 if "Bias" in c]
        in_bias = np.isin(pred_r, bias_labels)
        diag = {
            "restart": restart,
            "train_loglik": float(ll),
            "converged": bool(model.monitor_.converged),
            "ari_test_3state": float(adjusted_rand_score(df_test[target_3_col], pred_r)),
            "min_state_variance_standardized": float(min(np.diag(c).min() for c in model.covars_)),
        }
        for side in ("Left Bias", "Right Bias"):
            is_side = true_v3 == side
            key = side.lower().replace(" ", "_")
            diag[f"frac_{key}_in_hmm_bias"] = (
                float((in_bias & is_side).sum() / is_side.sum()) if is_side.sum() else None
            )
            if side in classes_3:   # 4-state target: recall into the SAME-side HMM state
                diag[f"frac_{key}_in_hmm_{key}"] = (
                    float(((pred_r == side) & is_side).sum() / is_side.sum()) if is_side.sum() else None
                )
        restart_diagnostics.append(diag)

    train_raw = best_model.predict(X_train_fit, lengths=train_lengths)
    mapping_train = hungarian_match(df_train[target_3_col], train_raw, classes_3, n_states)
    df_train = df_train.copy()
    df_train["HMM_3State"] = pd.Series(train_raw).map(mapping_train).values

    test_raw = best_model.predict(X_test_fit, lengths=test_lengths)
    df_test = df_test.copy()
    df_test["HMM_3State"] = pd.Series(test_raw).map(mapping_train).values

    for d in (df_train, df_test):
        d["HMM_4State"] = d.apply(
            lambda r: (
                "Left Bias" if r["HMM_3State"] == "Bias" and r["High_Prob_Is_Right"] == 1
                else "Right Bias" if r["HMM_3State"] == "Bias" and r["High_Prob_Is_Right"] == 0
                else r["HMM_3State"]
            ), axis=1,
        )

    ari_train_3 = float(adjusted_rand_score(df_train[target_3_col], df_train["HMM_3State"]))
    ari_test_3 = float(adjusted_rand_score(df_test[target_3_col], df_test["HMM_3State"]))
    ari_test_4 = float(adjusted_rand_score(df_test[target_v3_col], df_test["HMM_4State"]))

    state_order = [k for k, v in sorted(mapping_train.items(), key=lambda x: classes_3.index(x[1]))]
    trans_mat = best_model.transmat_[np.ix_(state_order, state_order)]
    stickiness = np.diag(trans_mat)
    mean_dwells = [1 / max(1 - s, 1e-6) for s in stickiness]
    means_orig = scaler.inverse_transform(best_model.means_[state_order])

    return {
        "classes_3": classes_3,
        "n_train_trials": int(len(df_train)),
        "n_test_trials": int(len(df_test)),
        "converged": bool(best_model.monitor_.converged),
        "train_loglik": float(best_ll),
        "ari_train_3state": ari_train_3,
        "ari_test_3state": ari_test_3,
        "ari_test_4state_posthoc_direction": ari_test_4,
        "transition_matrix": pd.DataFrame(trans_mat, index=classes_3, columns=classes_3).round(4).to_dict(orient="index"),
        "state_stickiness": {classes_3[i]: float(stickiness[i]) for i in range(n_states)},
        "mean_dwell_trials": {classes_3[i]: float(mean_dwells[i]) for i in range(n_states)},
        "emission_means": pd.DataFrame(means_orig, index=classes_3, columns=features).round(4).to_dict(orient="index"),
        "restart_diagnostics": restart_diagnostics,
        "covariance_floor": covariance_floor,
        "selected_min_state_variance_standardized": float(min(np.diag(c).min() for c in best_model.covars_)),
        "df_test_classified": df_test,
    }


def run_categorical_hmm_validation(df, target_3_col, target_v3_col, features, train_sessions, test_sessions,
                                   n_states, n_trials_drop, n_restarts, seed, emission_prior=2.0,
                                   max_levels_per_feature=6):
    """Categorical-emission HMM validation on the NATIVE lattice levels of the
    rolling features (the pipeline's published Fig 6 / Supp Fig 4c model since
    2026-10-16; `state_taxonomy.hmm.model = categorical_joint`).

    Why this model: the three direction-free features are 5-trial rolling
    means, so after the warm-up drop each takes at most six values (0.2 steps).
    A Gaussian HMM on that lattice can shrink a state onto one grid point and
    win the max-likelihood restart selection with a ~1e-4 variance and no
    Bias state (Fig6.json `hmm_feature_set_check`, variant
    abs_only_manuscript_text); the submitted analysis avoided that by entering
    the absolute deviation twice (a x2 weighting, `run_hmm_validation` on
    `state_taxonomy.hmm.gaussian.features`). A categorical likelihood is
    bounded, so the collapse cannot happen, and a JOINT emission table over
    the level triple (hmmlearn `CategoricalHMM` on one symbol per trial, the
    discrete analogue of a full-covariance Gaussian) recovers a two-sided Bias
    state with no weighting, standardization or jitter; a product of
    independent per-feature categoricals (the diagonal analogue) does not
    (Fig6.json `hmm_principled_alternatives`).

    Procedure (identical split / warm-up drop / restarts to
    `run_hmm_validation`): features are binned to their lattice levels (levels
    = sorted unique values over train + test, at most `max_levels_per_feature`
    each) and combined into one joint symbol; emission tables are initialized
    from the level-triple frequencies within the pipeline's K-Means clusters
    (the same `KMeans(n_init=20)` on standardized train features, Hungarian-
    ordered to `target_3_col`, plus one pseudo-count); start and transition
    probabilities are drawn per restart with `random_state = seed + restart`;
    the M-step uses a Dirichlet prior `emission_prior` on every emission cell
    (2.0 = add-one smoothing, so held-out symbols never have zero
    probability); the restart with the highest training log-likelihood is
    selected and Hungarian-matched to `target_3_col` on the training set.
    Returns the same keys as `run_hmm_validation` (with `emission_means` =
    the expected feature value per state, directly comparable to Gaussian
    emission means) plus `model`, `emission_prior`, `lattice_levels`,
    `n_joint_symbols`, `emission_marginals` (per feature, per state, the
    marginal level distribution) and `emission_joint_table`.
    """
    def _prepare(sessions):
        out = (
            df.loc[df["Session_ID"].isin(sessions)]
            .loc[df[target_v3_col] != "Unknown"]
            .dropna(subset=features + [target_3_col, target_v3_col, "High_Prob_Is_Right"])
            .sort_values(["Session_ID", "Trial"])
            .copy().reset_index(drop=True)
        )
        out["_tis"] = out.groupby("Session_ID").cumcount()
        out = out[out["_tis"] >= n_trials_drop].drop("_tis", axis=1).reset_index(drop=True)
        return out

    df_train = _prepare(train_sessions)
    df_test = _prepare(test_sessions)
    train_lengths = df_train.groupby("Session_ID", sort=False).size().values
    test_lengths = df_test.groupby("Session_ID", sort=False).size().values

    # Native lattice (train + test), verified rather than assumed.
    levels = {f: np.unique(np.round(np.concatenate([df_train[f].values, df_test[f].values]), 6)) for f in features}
    for f, lv in levels.items():
        if len(lv) > max_levels_per_feature:
            raise ValueError(f"{f} has {len(lv)} distinct values; the categorical HMM expects at most "
                             f"{max_levels_per_feature} lattice levels per feature")
    n_levels = [len(levels[f]) for f in features]
    level_values = [levels[f] for f in features]
    n_joint = int(np.prod(n_levels))

    def _to_joint_symbol(d):
        codes = np.column_stack([np.searchsorted(levels[f], np.round(d[f].values, 6)) for f in features]).astype(np.int64)
        sym = np.zeros(len(d), dtype=np.int64)
        for j in range(len(n_levels)):
            sym = sym * n_levels[j] + codes[:, j]
        return sym[:, None]

    J_train, J_test = _to_joint_symbol(df_train), _to_joint_symbol(df_test)
    # value of each feature for each joint symbol (for expected values and marginals)
    joint_level_values = np.array([[level_values[j][(s // int(np.prod(n_levels[j + 1:]))) % n_levels[j]]
                                    for j in range(len(n_levels))] for s in range(n_joint)])

    # K-Means initialization: same clustering as run_hmm_validation (standardized train features, n_init=20).
    classes_3 = sorted(df_train[target_3_col].unique())
    scaler = StandardScaler()
    X_train = scaler.fit_transform(df_train[features])
    km3 = KMeans(n_clusters=n_states, random_state=seed, n_init=20)
    km3.fit(X_train)
    km3_labels = km3.predict(X_train)
    mapping_km3 = hungarian_match(df_train[target_3_col], km3_labels, classes_3, n_states)
    order_init = [k for k, v in sorted(mapping_km3.items(), key=lambda x: classes_3.index(x[1]))]
    init_emission = np.zeros((n_states, n_joint))
    for s_idx, cluster in enumerate(order_init):
        init_emission[s_idx] = np.bincount(J_train[km3_labels == cluster, 0], minlength=n_joint) + 1.0
    init_emission /= init_emission.sum(axis=1, keepdims=True)

    best_model, best_ll = None, -np.inf
    restart_diagnostics = []
    true_v3_test = df_test[target_v3_col].values
    for restart in range(n_restarts):
        try:
            model = hmmlearn.CategoricalHMM(
                n_components=n_states, n_features=n_joint, n_iter=200, random_state=seed + restart,
                init_params="st", params="ste", emissionprob_prior=emission_prior,
            )
            model.emissionprob_ = init_emission.copy()
            model.fit(J_train, lengths=train_lengths)
            ll = model.score(J_train, lengths=train_lengths)
            if ll > best_ll:
                best_ll, best_model = ll, model
        except ValueError:
            restart_diagnostics.append({"restart": restart, "fit_failed": True})
            continue
        map_r = hungarian_match(df_train[target_3_col], model.predict(J_train, lengths=train_lengths), classes_3, n_states)
        pred_r = pd.Series(model.predict(J_test, lengths=test_lengths)).map(map_r).values
        in_bias = pred_r == "Bias"
        n_params = int(sum(model._get_n_fit_scalars_per_param().values()))
        diag = {
            "restart": restart,
            "train_loglik": float(ll),
            "test_loglik": float(model.score(J_test, lengths=test_lengths)),
            "bic_train": float(-2 * ll + n_params * np.log(len(J_train))),
            "n_free_params": n_params,
            "converged": bool(model.monitor_.converged),
            "ari_test_3state": float(adjusted_rand_score(df_test[target_3_col], pred_r)),
        }
        for side in ("Left Bias", "Right Bias"):
            is_side = true_v3_test == side
            diag[f"frac_{side.lower().replace(' ', '_')}_in_hmm_bias"] = (
                float((in_bias & is_side).sum() / is_side.sum()) if is_side.sum() else None
            )
        restart_diagnostics.append(diag)

    train_raw = best_model.predict(J_train, lengths=train_lengths)
    mapping_train = hungarian_match(df_train[target_3_col], train_raw, classes_3, n_states)
    df_train = df_train.copy()
    df_train["HMM_3State"] = pd.Series(train_raw).map(mapping_train).values
    test_raw = best_model.predict(J_test, lengths=test_lengths)
    df_test = df_test.copy()
    df_test["HMM_3State"] = pd.Series(test_raw).map(mapping_train).values
    for d in (df_train, df_test):
        d["HMM_4State"] = d.apply(
            lambda r: (
                "Left Bias" if r["HMM_3State"] == "Bias" and r["High_Prob_Is_Right"] == 1
                else "Right Bias" if r["HMM_3State"] == "Bias" and r["High_Prob_Is_Right"] == 0
                else r["HMM_3State"]
            ), axis=1,
        )

    ari_train_3 = float(adjusted_rand_score(df_train[target_3_col], df_train["HMM_3State"]))
    ari_test_3 = float(adjusted_rand_score(df_test[target_3_col], df_test["HMM_3State"]))
    ari_test_4 = float(adjusted_rand_score(df_test[target_v3_col], df_test["HMM_4State"]))

    state_order = [k for k, v in sorted(mapping_train.items(), key=lambda x: classes_3.index(x[1]))]
    trans_mat = best_model.transmat_[np.ix_(state_order, state_order)]
    stickiness = np.diag(trans_mat)
    mean_dwells = [1 / max(1 - s, 1e-6) for s in stickiness]
    emission = best_model.emissionprob_[state_order]                    # (n_states, n_joint), class order
    expected_values = emission @ joint_level_values                      # (n_states, n_features)
    marginals = {}
    for j, f in enumerate(features):
        marg = np.zeros((n_states, n_levels[j]))
        for sym in range(n_joint):
            marg[:, (sym // int(np.prod(n_levels[j + 1:]))) % n_levels[j]] += emission[:, sym]
        marginals[f] = {classes_3[i]: {str(level_values[j][k]): round(float(marg[i, k]), 5) for k in range(n_levels[j])}
                        for i in range(n_states)}
    joint_table = {
        classes_3[i]: {",".join(str(v) for v in joint_level_values[sym]): round(float(emission[i, sym]), 6) for sym in range(n_joint)}
        for i in range(n_states)
    }

    return {
        "model": "categorical_joint",
        "emission_prior": float(emission_prior),
        "classes_3": classes_3,
        "features": list(features),
        "lattice_levels": {f: [float(v) for v in lv] for f, lv in levels.items()},
        "n_joint_symbols": n_joint,
        "n_train_trials": int(len(df_train)),
        "n_test_trials": int(len(df_test)),
        "converged": bool(best_model.monitor_.converged),
        "train_loglik": float(best_ll),
        "selected_restart": int(max(range(len(restart_diagnostics)),
                                    key=lambda i: restart_diagnostics[i].get("train_loglik", -np.inf))),
        "ari_train_3state": ari_train_3,
        "ari_test_3state": ari_test_3,
        "ari_test_4state_posthoc_direction": ari_test_4,
        "transition_matrix": pd.DataFrame(trans_mat, index=classes_3, columns=classes_3).round(4).to_dict(orient="index"),
        "state_stickiness": {classes_3[i]: float(stickiness[i]) for i in range(n_states)},
        "mean_dwell_trials": {classes_3[i]: float(mean_dwells[i]) for i in range(n_states)},
        "emission_means": pd.DataFrame(expected_values, index=classes_3, columns=features).round(4).to_dict(orient="index"),
        "emission_means_note": ("expected value of each feature under the state's emission distribution "
                                "(sum over lattice levels of level x probability); comparable to Gaussian emission means"),
        "emission_marginals": marginals,
        "emission_joint_table": joint_table,
        "restart_diagnostics": restart_diagnostics,
        "df_test_classified": df_test,
    }


def build_example_session(df_test_classified, session_col="Session_ID", animal_col=None, animal_name=None):
    """Pick a representative held-out test session and prepare it for a
    per-trial example-session trace (originally the HMM publication
    figure's Panel A, lines 6228-6347 of the source notebook). No
    selection rule is given in the source (which cell picks a specific
    session by inspection, not a documented criterion) -- the longest test
    session (most trials) is used here instead, a documented judgment
    call, since it best shows block structure and state changes over time.

    `animal_col`/`animal_name` (both optional, default None -- unchanged
    behavior) restrict the candidate sessions to one animal first, e.g.
    Fig 6 panel a's manuscript legend names a specific representative
    animal ("Knuckles"): pass `animal_col="Animal_Name",
    animal_name="Knuckles"` to pick that animal's own longest session
    instead of the longest session across all animals.
    """
    candidates = df_test_classified
    if animal_col is not None and animal_name is not None:
        candidates = candidates[candidates[animal_col] == animal_name]
    session_lengths = candidates.groupby(session_col).size()
    example_session_id = session_lengths.idxmax()
    df_ex = (
        df_test_classified[df_test_classified[session_col] == example_session_id]
        .sort_values("Trial").reset_index(drop=True)
    )
    df_ex["t"] = range(len(df_ex))
    return df_ex, example_session_id


def state_occupancy_by_animal(df_test_classified, classes, animal_col="Animal_Name", state_col="HMM_4State"):
    """Per-animal fraction (%) of TEST-set trials in each of `classes`.
    (lines 6404-6430, Panel E)
    """
    records = []
    for animal, adf in df_test_classified.groupby(animal_col):
        counts = adf[state_col].value_counts(normalize=True)
        for state in classes:
            records.append({"Animal": animal, "State": state, "Occupancy": float(counts.get(state, 0.0) * 100)})
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Reviewer-response additions (RA2_validation_statistics.ipynb, R2-Maj1,
# R2-2, R2-8). All additive -- `run_kmeans_validation`/`run_hmm_validation`
# above are unchanged and already accept an arbitrary `features` list,
# which is how RA2's "control clustering with WSLS/violation-rate features"
# check (R2-2) is done: by calling them again with an extended features
# list, not by modifying them.
# ---------------------------------------------------------------------------

def pca_loadings(df, features, sessions, seed, n_components=None):
    """PCA loadings (component weights per input feature) on `sessions`'
    trials -- answers R2-8 ("what do the principal components actually
    load on"), which `run_kmeans_validation`'s own PCA step does not
    expose (it only returns explained-variance ratios and projected
    scores, not the loading matrix itself).
    """
    d = df.loc[df["Session_ID"].isin(sessions)].dropna(subset=features).copy()
    scaler = StandardScaler()
    X = scaler.fit_transform(d[features])
    pca = PCA(n_components=n_components or len(features), random_state=seed)
    pca.fit(X)
    loadings = pd.DataFrame(
        pca.components_.T, index=features,
        columns=[f"PC{i+1}" for i in range(pca.n_components_)],
    )
    return {
        "loadings": loadings.round(4).to_dict(orient="index"),
        "explained_variance_ratio": [float(v) for v in pca.explained_variance_ratio_],
        "n_trials": int(len(d)),
    }


def build_lagged_predictor_features(df, state_col="Behavioral_State_v3"):
    """Predictors for `run_random_forest_validation`, matching
    REVIEWER_AUDIT.md Audit 3e's `FEATURES_PHASE1` exactly (ported here for
    the first time -- this phase was never in `Final_Paper_Pipeline/src/`
    before RA2): Reward_Lag1-3, Choice_Lag1-3, WinStay_Lag1-2,
    LoseShift_Lag1-2, Block_Transition, TrialWithinBlock. These lags are
    deliberately DISJOINT from the features that define `state_col` itself
    (Rolling_Accuracy/Rolling_Switch_Rate/deviation), so recovering state
    from them is not circular by construction -- same property the audit
    verified of the original.
    """
    d = df.sort_values(["Animal_Name", "Session_ID", "Trial"]).copy()
    g = d.groupby("Session_ID")

    for lag in (1, 2, 3):
        d[f"Reward_Lag{lag}"] = g["Outcome_Binary"].shift(lag)
        d[f"Choice_Lag{lag}"] = g["Choice_Binary"].shift(lag)

    # WinStay/LoseShift are always-defined 0/1 indicators of whether THIS
    # trial's own prev-outcome/prev-switch pair exhibited that specific
    # pattern (0 whenever it didn't, e.g. LoseShift is 0 on a trial
    # following a WIN, not NaN) -- NOT conditioned/NaN'd on which pattern
    # applies, since win-stay and lose-shift are mutually exclusive events
    # by construction (a trial's previous outcome is either a win or a
    # loss, never both) and requiring both non-null on the same row would
    # empty every row on `dropna`. Only undefined at a session's first
    # trial (no previous trial to define Prev_Outcome/PhysicalSwitch).
    prev_outcome = g["Outcome_Binary"].shift(1)
    prev_switch = d["PhysicalSwitch"]  # already "did THIS trial switch vs. the previous one"
    # _WinStay[i] / _LoseShift[i]: whether trial i ITSELF was a win-stay /
    # lose-shift trial relative to trial i-1 -- an attribute of trial i,
    # same convention `wsls.py` uses throughout (PhysicalSwitch is already
    # "trial i's own switch status vs. i-1"). WinStay_Lag1/2 below then
    # shift THIS column by 1/2 more trials, so WinStay_Lag1[t] describes
    # trial t-1 (not trial t itself) -- consistent with Reward_Lag1 =
    # shift(1) of Outcome_Binary directly.
    d["_WinStay"] = ((prev_outcome == 1) & (prev_switch == 0)).astype(float)
    d["_LoseShift"] = ((prev_outcome == 0) & (prev_switch == 1)).astype(float)
    d.loc[prev_outcome.isna(), ["_WinStay", "_LoseShift"]] = np.nan
    for lag in (1, 2):
        d[f"WinStay_Lag{lag}"] = d.groupby("Session_ID")["_WinStay"].shift(lag)
        d[f"LoseShift_Lag{lag}"] = d.groupby("Session_ID")["_LoseShift"].shift(lag)
    d = d.drop(columns=["_WinStay", "_LoseShift"])

    d["TrialWithinBlock"] = d["Trial_in_Block"] if "Trial_in_Block" in d.columns else d.groupby(["Session_ID", "BlockCount"]).cumcount()
    return d


FEATURES_PHASE1 = [
    "Reward_Lag1", "Reward_Lag2", "Reward_Lag3",
    "Choice_Lag1", "Choice_Lag2", "Choice_Lag3",
    "WinStay_Lag1", "LoseShift_Lag1", "WinStay_Lag2", "LoseShift_Lag2",
    "Block_Transition", "TrialWithinBlock",
]


def run_random_forest_validation(df, target_col, predictor_features, train_sessions, test_sessions, seed,
                                   n_estimators=300, max_depth=8):
    """Random Forest recoverability check (REVIEWER_AUDIT.md Audit 3e):
    can `target_col` (the rule-based classifier's own output) be predicted
    from behavior-history features that do NOT define the classifier
    itself? Reports the held-out confusion matrix, per-class
    precision/recall/F1, and a corrected accuracy-gain figure (RF accuracy
    minus the majority-class BASELINE accuracy on the same held-out set,
    not a raw/uncorrected accuracy number on its own -- the same held-out
    set can have a majority-class baseline anywhere from ~30-60% depending
    on how imbalanced `target_col` is there, so the raw accuracy alone
    does not say whether the model learned anything beyond that skew).
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

    def _prepare(sessions):
        return df.loc[df["Session_ID"].isin(sessions)].dropna(subset=predictor_features + [target_col]).copy()

    df_train = _prepare(train_sessions)
    df_test = _prepare(test_sessions)

    rf = RandomForestClassifier(
        n_estimators=n_estimators, max_depth=max_depth,
        class_weight="balanced", random_state=seed, n_jobs=-1,
    )
    rf.fit(df_train[predictor_features], df_train[target_col])
    y_pred = rf.predict(df_test[predictor_features])
    y_true = df_test[target_col]

    classes = sorted(y_true.unique())
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    report = classification_report(y_true, y_pred, labels=classes, output_dict=True, zero_division=0)

    rf_accuracy = float(accuracy_score(y_true, y_pred))
    baseline_accuracy = float(y_true.value_counts(normalize=True).max())

    return {
        "classes": classes,
        "n_train_trials": int(len(df_train)),
        "n_test_trials": int(len(df_test)),
        "confusion_matrix": pd.DataFrame(cm, index=classes, columns=classes).to_dict(orient="index"),
        "per_class_report": report,
        "rf_accuracy": rf_accuracy,
        "majority_class_baseline_accuracy": baseline_accuracy,
        "corrected_accuracy_gain": rf_accuracy - baseline_accuracy,
        "feature_importances": dict(zip(predictor_features, [float(v) for v in rf.feature_importances_])),
    }


# ---------------------------------------------------------------------------
# Reviewer-response addition (RA2_validation_statistics.ipynb, R2-Maj1
# revision): aggregates run_random_forest_validation's per-fold
# `per_class_report` into one per-class summary -- mean +/- 95% CI
# precision/recall/F1 across the 5 folds, plus total n (support summed
# across folds) so class imbalance sits right next to the metrics. The
# per-fold reports already exist in the manifest; this is a
# re-aggregation, not a new model fit.
# ---------------------------------------------------------------------------

def aggregate_rf_per_class_metrics(per_fold_reports, classes):
    """`per_fold_reports` is a list of `run_random_forest_validation`'s own
    `per_class_report` dicts, one per fold. Returns a DataFrame with one
    row per class: precision/recall/f1 mean + 95% CI across folds, and
    n_trials_total (support summed across folds).
    """
    from scipy import stats as scipy_stats

    rows = []
    for cls in classes:
        precisions = [r[cls]["precision"] for r in per_fold_reports]
        recalls = [r[cls]["recall"] for r in per_fold_reports]
        f1s = [r[cls]["f1-score"] for r in per_fold_reports]
        supports = [r[cls]["support"] for r in per_fold_reports]
        n_folds = len(precisions)

        def _mean_ci(vals):
            vals = np.asarray(vals, dtype=float)
            mean = float(vals.mean())
            if n_folds > 1:
                sem = vals.std(ddof=1) / np.sqrt(n_folds)
                tcrit = scipy_stats.t.ppf(0.975, n_folds - 1)
                return mean, float(mean - tcrit * sem), float(mean + tcrit * sem)
            return mean, float("nan"), float("nan")

        p_mean, p_lo, p_hi = _mean_ci(precisions)
        r_mean, r_lo, r_hi = _mean_ci(recalls)
        f_mean, f_lo, f_hi = _mean_ci(f1s)
        rows.append({
            "state": cls,
            "precision_mean": p_mean, "precision_ci95_low": p_lo, "precision_ci95_high": p_hi,
            "recall_mean": r_mean, "recall_ci95_low": r_lo, "recall_ci95_high": r_hi,
            "f1_mean": f_mean, "f1_ci95_low": f_lo, "f1_ci95_high": f_hi,
            "n_trials_total": int(sum(supports)),
            "n_folds": n_folds,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Reviewer-response addition (RA2_validation_statistics.ipynb, R2-Maj1
# revision): bootstrap cluster-stability across k -- a fourth, independent
# line of evidence on k alongside silhouette (K-Means-partition-based),
# cross-validated ARI (recovers the RULE-BASED labels), and RF
# recoverability (supervised, immune to both of the above). Standard
# subsample/bootstrap stability design (e.g. Ben-Hur, Elisseeff & Guyon
# 2002): resample sessions with replacement, refit K-Means on each
# resample, predict the FULL dataset's cluster assignments from each
# resampled fit (so every bootstrap replicate yields a partition over the
# SAME trials, directly comparable), then pairwise ARI between replicates.
# A k whose bootstrap fits agree with each other (high pairwise ARI) is a
# more reproducible clustering solution than a k whose fits disagree.
# ---------------------------------------------------------------------------

def bootstrap_cluster_stability(df, features, k_range, seed, n_bootstrap=50, session_col="Session_ID"):
    """Resamples SESSIONS (not trials, to respect within-session
    dependence -- a session drawn twice contributes its trials twice to
    that resample's training fit) with replacement, `n_bootstrap` times,
    with a fixed seed schedule (`seed + b`) reused identically across
    every k (the resample itself doesn't depend on k, so redrawing per k
    would only add noise, not rigor). For each k and each resample: fits
    a fresh StandardScaler + KMeans on that resample's own trials (fold-
    train-only scaling, matching `run_kmeans_validation`'s convention),
    then predicts cluster labels for the FULL dataset's trials with that
    fit. Pairwise ARI is computed between every pair of the resulting
    `n_bootstrap` full-dataset partitions.

    Per this pipeline's standing pseudoreplication-correction convention,
    the summary is NOT a naive mean over all C(n_bootstrap, 2) pairs
    (which are not independent -- each replicate contributes to
    n_bootstrap-1 of them). Instead, each replicate's own mean similarity
    to every other replicate is computed first, and the mean +/- 95% CI
    is taken ACROSS THOSE `n_bootstrap` (genuinely independent) values.

    Returns (detail_df, summary_df, partitions_by_k, resampled_session_lists):
      - detail_df: one row per (k, bootstrap_i, bootstrap_j, ari) -- full
        pairwise disclosure.
      - summary_df: one row per k with mean_pairwise_ari, ci95_low/high,
        n_bootstrap.
      - partitions_by_k: {k: [full-dataset cluster-label array per
        bootstrap replicate]} -- for inspecting actual resampled
        solutions directly (e.g. cross-tabbing two replicates' partitions
        against each other), not just their summarized ARI.
      - resampled_session_lists: the `n_bootstrap` resampled session-ID
        arrays themselves (same for every k) -- for checking the
        resampling actually produces diverse session sets.
    """
    from itertools import combinations
    from scipy import stats as scipy_stats

    d_valid = df.dropna(subset=features).reset_index(drop=True).copy()
    sessions_all = d_valid[session_col].unique()
    n_sessions = len(sessions_all)

    resampled_session_lists = []
    for b in range(n_bootstrap):
        rng_b = np.random.default_rng(seed + b)
        resampled_session_lists.append(rng_b.choice(sessions_all, size=n_sessions, replace=True))

    detail_rows, summary_rows, partitions_by_k = [], [], {}
    for k in k_range:
        partitions = []
        for b, boot_sessions in enumerate(resampled_session_lists):
            train_df = pd.concat([d_valid[d_valid[session_col] == s] for s in boot_sessions], ignore_index=True)
            scaler = StandardScaler()
            X_train = scaler.fit_transform(train_df[features])
            X_full = scaler.transform(d_valid[features])
            km = KMeans(n_clusters=k, random_state=seed + b, n_init=10)
            km.fit(X_train)
            partitions.append(km.predict(X_full))
        partitions_by_k[k] = partitions

        pair_matrix = np.full((n_bootstrap, n_bootstrap), np.nan)
        for i, j in combinations(range(n_bootstrap), 2):
            ari = float(adjusted_rand_score(partitions[i], partitions[j]))
            pair_matrix[i, j] = pair_matrix[j, i] = ari
            detail_rows.append({"k": k, "bootstrap_i": i, "bootstrap_j": j, "ari": ari})

        per_replicate_mean = np.nanmean(pair_matrix, axis=1)
        mean_ari = float(per_replicate_mean.mean())
        sem = per_replicate_mean.std(ddof=1) / np.sqrt(n_bootstrap)
        tcrit = scipy_stats.t.ppf(0.975, n_bootstrap - 1)
        summary_rows.append({
            "k": k, "mean_pairwise_ari": mean_ari,
            "ci95_low": float(mean_ari - tcrit * sem), "ci95_high": float(mean_ari + tcrit * sem),
            "n_bootstrap": n_bootstrap,
        })

    # partitions_by_k/resampled_session_lists are returned (not just the
    # summary) so a k=4 sanity/diversity check can inspect the actual
    # resampled solutions and session sets directly, rather than trusting
    # the mean pairwise ARI alone (R2-Maj1 closeout, items 1-2).
    return pd.DataFrame(detail_rows), pd.DataFrame(summary_rows), partitions_by_k, resampled_session_lists


# ---------------------------------------------------------------------------
# Reviewer-response addition (RA2_validation_statistics.ipynb, R2-Maj1
# revision): the k=3-vs-k=4 comparison artifact -- a single K-Means fit on
# the FULL canonical dataset (no train/test split; this is a descriptive
# "shown for comparison" figure, not a held-out generalization check),
# cross-tabulated against the rule-based target. VERIFIED result (not the
# originally hypothesized one): at k=3, Left Bias and Right Bias each stay
# perfectly pure in their own cluster; it is Exploration that fails to form
# a distinct cluster, splitting across all three. k=4 is the minimum k at
# which all four rule-based categories are recovered as distinct clusters.
# ---------------------------------------------------------------------------

def fit_kmeans_and_crosstab(df, target_col, features, k, seed):
    """Fits K-Means at a single `k` on the full (non-split) dataset and
    cross-tabulates the resulting cluster assignments against
    `target_col`. Returns (crosstab_df, cluster_labels_series) --
    crosstab_df is target_col (rows) x cluster id (columns), raw counts.
    """
    d = df.loc[df[target_col] != "Unknown"].dropna(subset=features + [target_col]).copy()
    scaler = StandardScaler()
    X = scaler.fit_transform(d[features])
    km = KMeans(n_clusters=k, random_state=seed, n_init=10)
    d["_cluster"] = km.fit_predict(X)
    crosstab = pd.crosstab(d[target_col], d["_cluster"])
    return crosstab, d["_cluster"]


# ---------------------------------------------------------------------------
# Reviewer-response addition (RA2_validation_statistics.ipynb, R2-Maj1
# closeout, item 5): direct quantitative check of which rule-based category
# is least compact/separable in this feature space at k=4 -- substantiates
# the firewall sentence's "Exploration is the least compact state" claim
# with a real per-sample silhouette measurement (grouped by TRUE label, not
# predicted cluster) rather than just inferring it from the k=3 crosstab's
# qualitative pattern (Exploration dispersing at k=3 is suggestive, not the
# same thing as a direct compactness measurement at k=4 itself).
# ---------------------------------------------------------------------------

def per_class_silhouette_at_k(df, target_col, features, k, seed, sample_size=5000):
    """Fits K-Means at `k` on the full (non-split) dataset (same
    convention as `fit_kmeans_and_crosstab`), then computes per-sample
    silhouette (`sklearn.metrics.silhouette_samples`) on a seeded
    `sample_size`-point subsample (same disclosed convention as the
    k-selection silhouette above -- full pairwise silhouette on ~36k
    trials is not what was done anywhere else in this notebook and is
    unnecessarily expensive), averaged by each sample's TRUE
    `target_col` label. Returns a DataFrame sorted ascending by mean
    silhouette -- the state at the top is the least compact/separable in
    this feature space, regardless of which cluster it ends up assigned to.
    """
    d = df.loc[df[target_col] != "Unknown"].dropna(subset=features + [target_col]).reset_index(drop=True).copy()
    scaler = StandardScaler()
    X = scaler.fit_transform(d[features])
    km = KMeans(n_clusters=k, random_state=seed, n_init=10)
    cluster_labels = km.fit_predict(X)

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(d), size=min(sample_size, len(d)), replace=False)
    sample_silhouette = silhouette_samples(X[idx], cluster_labels[idx])

    d_sample = d.iloc[idx].copy()
    d_sample["_silhouette"] = sample_silhouette
    summary = d_sample.groupby(target_col)["_silhouette"].agg(mean="mean", std="std", n="count").reset_index()
    return summary.sort_values("mean").reset_index(drop=True)
