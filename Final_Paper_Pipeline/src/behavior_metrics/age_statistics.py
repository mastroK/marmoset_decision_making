"""RA6 -- inference for the age-effects analysis (the feature construction
lives in age_effects.py; this module only fits models on its outputs).

Three levels, each answering a progressively more honest version of "does
this metric change with age within an animal?":
1. Session-level per-animal OLS, unadjusted AND with prob_Condition as a
   covariate -- the adjustment matters because each animal's mix of
   80-20/90-10/100-0 sessions shifts across its own history, and state
   occupancy/accuracy differ sharply by condition.
2. Cross-animal summary treating the ANIMAL as the unit (n=5): Fisher-z
   mean of the per-animal correlations, one-sample t against 0.
3. Epoch-level: sessions come in 2-5 discrete testing epochs per animal
   separated by months-to-years, so session-level p-values are
   pseudoreplicated (effective n = epochs). Epoch means are regressed on
   epoch mean age (animal-demeaned, pooled over all epochs), with and
   without epoch condition-mix covariates; plus a session-level mixed
   model with an animal random intercept and an epoch variance component,
   so the age effect is judged against between-epoch variance.
"""

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats


def _r_from_fit(fit, term="Age_Years"):
    return float(np.sign(fit.params[term]) * np.sqrt(fit.rsquared))


def _partial_r(fit, term="Age_Years"):
    t = fit.tvalues[term]
    return float(np.sign(t) * np.sqrt(t ** 2 / (t ** 2 + fit.df_resid)))


def _fisher_ci(r, n):
    z = np.arctanh(np.clip(r, -0.999, 0.999))
    se = 1.0 / np.sqrt(max(n - 3, 1))
    return float(np.tanh(z - 1.96 * se)), float(np.tanh(z + 1.96 * se))


def per_animal_age_trends(session_df, metrics, animal_col="Animal_Name", age_col="Age_Years",
                          condition_col="prob_Condition"):
    """One row per (metric, animal): unadjusted OLS slope/CI/r/p of the
    session-level metric on age, plus the same age term after adding
    `C(condition_col)` as a covariate (adj_slope/adj_p/adj_partial_r --
    NaN if the animal has only one condition). `metrics` is a list of
    (column, label) tuples.
    """
    rows = []
    for metric, label in metrics:
        for animal, g in session_df.groupby(animal_col, observed=True):
            g = g.dropna(subset=[metric, age_col])
            if len(g) < 5:
                continue
            m0 = smf.ols(f"Q('{metric}') ~ {age_col}", data=g).fit()
            ci0 = m0.conf_int().loc[age_col]
            r = _r_from_fit(m0, age_col)
            r_lo, r_hi = _fisher_ci(r, len(g))
            row = dict(metric=metric, label=label, animal=animal, n_sessions=int(len(g)),
                       slope=float(m0.params[age_col]), ci_lo=float(ci0[0]), ci_hi=float(ci0[1]),
                       r=r, r_lo=r_lo, r_hi=r_hi, p=float(m0.pvalues[age_col]))
            if g[condition_col].nunique() > 1:
                m1 = smf.ols(f"Q('{metric}') ~ {age_col} + C({condition_col})", data=g).fit()
                ci1 = m1.conf_int().loc[age_col]
                row.update(adj_slope=float(m1.params[age_col]), adj_ci_lo=float(ci1[0]), adj_ci_hi=float(ci1[1]),
                           adj_p=float(m1.pvalues[age_col]), adj_partial_r=_partial_r(m1, age_col))
            else:
                row.update(adj_slope=np.nan, adj_ci_lo=np.nan, adj_ci_hi=np.nan, adj_p=np.nan, adj_partial_r=np.nan)
            rows.append(row)
    return pd.DataFrame(rows)


def cross_animal_summary(stats_df):
    """Animal as the unit: per metric, Fisher-z mean of the per-animal r
    (and of the condition-adjusted partial r), one-sample t vs 0, and
    sign/significance counts."""
    rows = []
    for metric, s in stats_df.groupby("metric", sort=False):
        z = np.arctanh(np.clip(s["r"], -0.999, 0.999))
        t, p = stats.ttest_1samp(z, 0.0) if len(z) > 1 else (np.nan, np.nan)
        za = np.arctanh(np.clip(s["adj_partial_r"].dropna(), -0.999, 0.999))
        ta, pa = stats.ttest_1samp(za, 0.0) if len(za) > 1 else (np.nan, np.nan)
        rows.append(dict(
            metric=metric, label=s["label"].iloc[0], n_animals=int(len(s)),
            mean_r=float(np.tanh(z.mean())), t=float(t), p=float(p),
            n_pos=int((s["r"] > 0).sum()), n_neg=int((s["r"] < 0).sum()),
            n_sig=int((s["p"] < 0.05).sum()), n_sig_pos=int(((s["p"] < 0.05) & (s["r"] > 0)).sum()),
            n_sig_neg=int(((s["p"] < 0.05) & (s["r"] < 0)).sum()),
            mean_adj_partial_r=float(np.tanh(za.mean())) if len(za) else np.nan, t_adj=float(ta), p_adj=float(pa),
            n_sig_adj=int((s["adj_p"] < 0.05).sum()),
        ))
    return pd.DataFrame(rows)


def epoch_means(session_df, metrics, animal_col="Animal_Name", age_col="Age_Years", epoch_col="Epoch",
                condition_col="prob_Condition", conditions=("80-20", "90-10", "100-0")):
    """One row per (animal, epoch): mean age, n_sessions, each metric's
    mean and 95% CI half-width (t-based across that epoch's sessions),
    and the epoch's condition mix as proportions (`p_<condition>`)."""
    rows = []
    for (animal, epoch), g in session_df.groupby([animal_col, epoch_col], observed=True):
        row = {animal_col: animal, epoch_col: int(epoch), "n_sessions": int(len(g)), age_col: float(g[age_col].mean()),
               "age_min": float(g[age_col].min()), "age_max": float(g[age_col].max())}
        for c in conditions:
            row[f"p_{c}"] = float((g[condition_col] == c).mean())
        for metric, _ in metrics:
            v = g[metric].dropna()
            row[metric] = float(v.mean()) if len(v) else np.nan
            row[f"{metric}_ci"] = float(stats.t.ppf(0.975, len(v) - 1) * v.sem()) if len(v) > 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def epoch_level_tests(epoch_df, metrics, animal_col="Animal_Name", age_col="Age_Years",
                      condition_props=("p_90-10", "p_100-0"), min_epochs_per_animal=3, min_sessions_per_epoch=5):
    """Epoch as the unit. Per metric:
    - pooled: epoch means regressed on epoch mean age with ANIMAL FIXED
      EFFECTS in the model (`y ~ age + C(animal)`, so the residual df are
      correct -- pre-demeaning and then fitting plain OLS would overstate
      them), reported unadjusted and with the epoch's condition-mix
      proportions as covariates. Effect size = partial r for age.
      Epochs with fewer than `min_sessions_per_epoch` sessions are
      excluded (a 1-session "epoch" is a stray session and a leverage
      point in covariate space, e.g. a lone 100%%-100-0 session); the
      count dropped is reported.
    - per animal (only those with >= `min_epochs_per_animal` qualifying
      epochs): Pearson r of epoch means vs epoch mean age, descriptive
      (3-4 points cannot reach significance -- reported as direction).
    """
    rows, per_animal_rows = [], []
    keep = epoch_df["n_sessions"] >= min_sessions_per_epoch
    n_dropped = int((~keep).sum())
    for metric, label in metrics:
        d = epoch_df[keep].dropna(subset=[metric, age_col]).copy()
        d = d.rename(columns={metric: "y", age_col: "age", animal_col: "animal"})
        cov_cols = {c: f"c{i}" for i, c in enumerate(condition_props)}
        d = d.rename(columns=cov_cols)
        m0 = smf.ols("y ~ age + C(animal)", data=d).fit()
        cov_terms = " + ".join(cov_cols.values())
        m1 = smf.ols(f"y ~ age + C(animal) + {cov_terms}", data=d).fit() if cov_terms else m0
        rows.append(dict(
            metric=metric, label=label, n_epochs=int(len(d)), n_epochs_dropped=n_dropped,
            n_animals=int(d["animal"].nunique()), df_resid=int(m0.df_resid),
            slope=float(m0.params["age"]), p=float(m0.pvalues["age"]), partial_r=_partial_r(m0, "age"),
            adj_slope=float(m1.params["age"]), adj_p=float(m1.pvalues["age"]), adj_partial_r=_partial_r(m1, "age"),
            adj_df_resid=int(m1.df_resid),
        ))
        d = d.rename(columns={"y": metric, "age": age_col, "animal": animal_col})
        for animal, g in d.groupby(animal_col, observed=True):
            if len(g) >= min_epochs_per_animal:
                r, p = stats.pearsonr(g[age_col], g[metric])
                per_animal_rows.append(dict(metric=metric, animal=animal, n_epochs=int(len(g)), r=float(r), p=float(p)))
            else:
                per_animal_rows.append(dict(metric=metric, animal=animal, n_epochs=int(len(g)), r=np.nan, p=np.nan))
    return pd.DataFrame(rows), pd.DataFrame(per_animal_rows)


def mixed_model_age_effects(session_df, metrics, animal_col="Animal_Name", age_col="Age_Years",
                            epoch_col="Epoch", condition_col="prob_Condition"):
    """Session-level linear mixed model per metric:
    metric ~ age + C(condition) with a random intercept per animal AND a
    variance component for epoch nested in animal -- sessions in the same
    epoch share an intercept, so the age coefficient is estimated against
    between-epoch (not between-session) variability. Reports the age
    coefficient, SE, z, p, and whether the optimizer converged (a
    non-converged fit is reported, flagged, not hidden)."""
    rows = []
    for metric, label in metrics:
        d = session_df.dropna(subset=[metric, age_col]).copy()
        d["_epoch"] = d[epoch_col].astype(str)
        try:
            model = smf.mixedlm(f"Q('{metric}') ~ {age_col} + C({condition_col})", data=d, groups=d[animal_col],
                                re_formula="1", vc_formula={"epoch": "0 + C(_epoch)"})
            fit = model.fit(method=["lbfgs", "powell"], reml=True, maxiter=500)
            rows.append(dict(metric=metric, label=label, n_sessions=int(len(d)), n_animals=int(d[animal_col].nunique()),
                             n_epochs=int(d.groupby([animal_col, epoch_col]).ngroups),
                             age_coef=float(fit.params[age_col]), age_se=float(fit.bse[age_col]),
                             age_z=float(fit.tvalues[age_col]), age_p=float(fit.pvalues[age_col]),
                             # variance components, disclosed: if epoch_var collapses to ~0 the model has
                             # effectively NOT separated epoch from session variance (then the age SE is
                             # anticonservative -- an n.s. result still stands, a significant one would not)
                             animal_var=float(fit.cov_re.iloc[0, 0]), epoch_var=float(fit.vcomp[0]) if len(fit.vcomp) else np.nan,
                             resid_var=float(fit.scale), converged=bool(fit.converged)))
        except Exception as exc:  # report the failure as a row rather than aborting the notebook
            rows.append(dict(metric=metric, label=label, n_sessions=int(len(d)), n_animals=int(d[animal_col].nunique()),
                             n_epochs=int(d.groupby([animal_col, epoch_col]).ngroups),
                             age_coef=np.nan, age_se=np.nan, age_z=np.nan, age_p=np.nan, converged=False,
                             error=str(exc)[:200]))
    return pd.DataFrame(rows)
