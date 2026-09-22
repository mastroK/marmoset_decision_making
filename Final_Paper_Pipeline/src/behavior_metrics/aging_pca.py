"""RA6 exploratory extension -- PCA "aging axis" across session-level
behavioral features (trial-level metrics through state-level occupancy),
reported both pooled and within-animal-demeaned to separate a genuine
within-animal age axis from the animal-identity confound that otherwise
dominates naive pooling (age is confounded with animal identity at n=5,
flagged throughout RA6).

Mirrors `state_clustering.pca_loadings`'s StandardScaler -> PCA
convention rather than calling it directly -- that function doesn't
return per-row PC scores (needed here to correlate a PC with age) and has
no demeaning option, and it's relied on by already-published Fig 6/RA2/
SuppFig4 output, so it's left unmodified.
"""

import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def build_feature_matrix(session_df, occupancy_df, feature_cols, session_col="Session_ID",
                          animal_col="Animal_Name", age_col="Age_Years"):
    """Merge session-level metrics with per-session state-occupancy
    proportions, restrict to `feature_cols`, and drop any row with a NaN
    feature (e.g. Win_Stay/Lose_Shift undefined for a session with zero
    previously-rewarded/unrewarded trials) -- not silently imputed.
    Returns (X_df, n_dropped); X_df keeps `session_col`/`animal_col`/
    `age_col` alongside the features.
    """
    merged = session_df.merge(occupancy_df, on=session_col, how="left")
    keep_cols = [session_col, animal_col, age_col] + feature_cols
    n_before = len(merged)
    X_df = merged[keep_cols].dropna(subset=feature_cols).reset_index(drop=True)
    n_dropped = n_before - len(X_df)
    return X_df, n_dropped


def run_pca(X_df, feature_cols, seed, demean_by_animal=False, animal_col="Animal_Name",
            age_col="Age_Years", session_col="Session_ID", n_components=None):
    """StandardScaler -> PCA on `X_df[feature_cols]`, optionally
    demeaning each feature by its own animal's mean first (subtracts
    each animal's own per-feature mean, removing between-animal offset
    and isolating within-animal variance -- the candidate for a genuine
    age axis rather than an animal-identity axis).

    Returns a dict: `loadings` (DataFrame, features x PCs), `explained_variance_ratio`
    (list), `scores_df` (`session_col`/`animal_col`/`age_col` + PC1..PCk --
    the per-row piece `state_clustering.pca_loadings` doesn't expose),
    `demeaned` (bool, echoes the input flag).
    """
    d = X_df.copy()
    if demean_by_animal:
        d[feature_cols] = d[feature_cols] - d.groupby(animal_col)[feature_cols].transform("mean")

    scaler = StandardScaler()
    X = scaler.fit_transform(d[feature_cols])
    pca = PCA(n_components=n_components or len(feature_cols), random_state=seed)
    scores = pca.fit_transform(X)

    pc_names = [f"PC{i + 1}" for i in range(pca.n_components_)]
    loadings = pd.DataFrame(pca.components_.T, index=feature_cols, columns=pc_names)
    scores_df = d[[session_col, animal_col, age_col]].copy()
    for i, name in enumerate(pc_names):
        scores_df[name] = scores[:, i]

    return {
        "loadings": loadings,
        "explained_variance_ratio": [float(v) for v in pca.explained_variance_ratio_],
        "scores_df": scores_df,
        "demeaned": bool(demean_by_animal),
    }


def pc_age_correlation(scores_df, n_pcs, age_col="Age_Years", animal_col="Animal_Name"):
    """Per-animal AND pooled Pearson correlation of each of the first
    `n_pcs` PCs against age. The pooled row is only really a legitimate
    age test for a DEMEANED PCA's scores (otherwise it mixes within- and
    between-animal variance, same confound as every other pooled check
    in RA6) -- reported for both PCA variants regardless, so callers can
    see the contrast directly rather than have it hidden.
    """
    rows = []
    for i in range(1, n_pcs + 1):
        pc = f"PC{i}"
        for animal, g in scores_df.groupby(animal_col, observed=True):
            r, p = stats.pearsonr(g[age_col], g[pc])
            rows.append({"PC": pc, animal_col: animal, "r": float(r), "p": float(p), "n": int(len(g))})
        r, p = stats.pearsonr(scores_df[age_col], scores_df[pc])
        rows.append({"PC": pc, animal_col: "POOLED", "r": float(r), "p": float(p), "n": int(len(scores_df))})
    return pd.DataFrame(rows)
