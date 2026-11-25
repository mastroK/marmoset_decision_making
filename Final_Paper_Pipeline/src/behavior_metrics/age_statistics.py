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


def per_animal_nonlinear_trends(session_df, metrics, animal_col="Animal_Name", age_col="Age_Years",
                                min_sessions=15, min_age_span_years=1.5):
    """Per (animal, metric): does adding a quadratic age term improve on
    the straight-line fit WITHIN that animal's own tested window? This is
    unconfounded by animal identity (same animal throughout) but is
    necessarily a narrower question than a full-lifespan shape, since
    each animal's own window is only ~3-4 years wide.

    The quadratic term's own coefficient p-value (from `metric ~ age +
    age^2`) IS the curvature test -- same convention as
    `per_animal_age_trends`'s adjusted model, which already reads
    `.pvalues` directly off the richer model rather than a separate
    F-test. `delta_aic = aic_linear - aic_quad` (positive => quadratic
    fits better). `vertex_age` (parabola turning point) is reported only
    when it falls inside that animal's own observed age range --
    otherwise the "curve" is just a monotonic bend and the vertex itself
    is an extrapolation, not a finding.

    Animals/metrics with fewer than `min_sessions` sessions or a span
    under `min_age_span_years` get `estimable=False` and NaN stats
    (curvature isn't identifiable in a narrow window) -- reported, not
    silently dropped.
    """
    rows = []
    for metric, label in metrics:
        for animal, g in session_df.groupby(animal_col, observed=True):
            g = g.dropna(subset=[metric, age_col])
            span = float(g[age_col].max() - g[age_col].min()) if len(g) else 0.0
            estimable = len(g) >= min_sessions and span >= min_age_span_years
            row = dict(metric=metric, label=label, animal=animal, n_sessions=int(len(g)),
                       age_span=span, estimable=bool(estimable))
            if not estimable:
                row.update(quad_coef=np.nan, quad_p=np.nan, aic_linear=np.nan, aic_quad=np.nan,
                           delta_aic=np.nan, vertex_age=np.nan, vertex_in_range=False)
                rows.append(row)
                continue
            quad_term = f"I({age_col} ** 2)"
            m0 = smf.ols(f"Q('{metric}') ~ {age_col}", data=g).fit()
            m1 = smf.ols(f"Q('{metric}') ~ {age_col} + {quad_term}", data=g).fit()
            b1, b2 = m1.params[age_col], m1.params[quad_term]
            vertex = -b1 / (2 * b2) if b2 != 0 else np.nan
            in_range = bool(pd.notna(vertex) and g[age_col].min() <= vertex <= g[age_col].max())
            row.update(
                quad_coef=float(b2), quad_p=float(m1.pvalues[quad_term]),
                aic_linear=float(m0.aic), aic_quad=float(m1.aic), delta_aic=float(m0.aic - m1.aic),
                vertex_age=float(vertex) if in_range else np.nan, vertex_in_range=in_range,
            )
            rows.append(row)
    return pd.DataFrame(rows)


def pooled_nonlinear_age_effects(session_df, epoch_df, metrics, animal_col="Animal_Name", age_col="Age_Years",
                                 condition_col="prob_Condition", spline_df=3, grid_n=100):
    """Cohort-level test of whether a flexible (curved) age term fits the
    pooled data better than a straight line, at two levels:
    - EPOCH level (primary, non-pseudoreplicated): `y ~ age + C(animal)`
      vs `+ I(age**2)` vs `+ cr(age, df=spline_df)` (a natural cubic
      spline -- linear beyond its boundary knots, so it doesn't
      extrapolate wildly into Fiona's unshared old-age tail), same
      animal-fixed-effects convention as `epoch_level_tests`.
    - SESSION level (secondary, reported for consistency with the
      session-level checks elsewhere in RA6 but pseudoreplicated -- not
      the headline result): the same three age specs, animal- AND
      condition-adjusted.
    Both levels use plain OLS with animal fixed effects rather than
    `mixed_model_age_effects`'s random-intercept + epoch-variance-
    component structure. That combination was tried here and found
    numerically fragile (a flexible age term plus a per-animal epoch
    variance component is often nearly singular, because within one
    animal "which epoch" and "how old" carry almost the same
    information) -- animal fixed effects test the same "does curvature
    survive accounting for who the animal is" question without that
    instability, at the cost of not decomposing within- vs. between-
    epoch variance the way the linear mixed model does.

    Model comparison per level: AIC of all 3 specs (lower = better fit)
    plus a nested likelihood-ratio test (linear->quadratic,
    quadratic->spline; chi2 on the difference in fitted-parameter count).

    Also fits one purely DESCRIPTIVE pooled spline (no animal or
    condition adjustment at all) over an age grid spanning the cohort's
    full observed range, for the display curve -- like the pooled PCA
    elsewhere in RA6, this is the animal-identity-confounded baseline,
    not an adjusted result, and must be read together with the
    age-coverage plot rather than on its own.

    Returns (summary_df, curve_df). `curve_df`: metric, age_col, pred,
    ci_lo, ci_hi (95%% CI) over the grid.
    """
    def _lrt(m_small, m_big):
        lr = 2 * (m_big.llf - m_small.llf)
        df = len(m_big.params) - len(m_small.params)
        p = float(stats.chi2.sf(lr, df)) if df > 0 and lr >= 0 else np.nan
        return p

    def _fit3(data, y_expr, suffix):
        m_lin = smf.ols(f"{y_expr} ~ {age_col}{suffix}", data=data).fit()
        m_quad = smf.ols(f"{y_expr} ~ {age_col} + I({age_col}**2){suffix}", data=data).fit()
        m_spl = smf.ols(f"{y_expr} ~ cr({age_col}, df={spline_df}){suffix}", data=data).fit()
        return m_lin, m_quad, m_spl

    rows, curve_rows = [], []
    age_grid = np.linspace(session_df[age_col].min(), session_df[age_col].max(), grid_n)
    for metric, label in metrics:
        y_expr = f"Q('{metric}')"

        de = epoch_df.dropna(subset=[metric, age_col]).copy()
        e_lin, e_quad, e_spl = _fit3(de, y_expr, f" + C({animal_col})")

        ds = session_df.dropna(subset=[metric, age_col, condition_col]).copy()
        s_lin, s_quad, s_spl = _fit3(ds, y_expr, f" + C({animal_col}) + C({condition_col})")

        rows.append(dict(
            metric=metric, label=label, n_epochs=int(len(de)), n_sessions=int(len(ds)),
            epoch_aic_linear=float(e_lin.aic), epoch_aic_quad=float(e_quad.aic), epoch_aic_spline=float(e_spl.aic),
            epoch_lin_to_quad_p=_lrt(e_lin, e_quad), epoch_quad_to_spline_p=_lrt(e_quad, e_spl),
            session_aic_linear=float(s_lin.aic), session_aic_quad=float(s_quad.aic), session_aic_spline=float(s_spl.aic),
            session_lin_to_quad_p=_lrt(s_lin, s_quad), session_quad_to_spline_p=_lrt(s_quad, s_spl),
        ))

        d_pool = session_df.dropna(subset=[metric, age_col]).copy()
        m_pool_spl = smf.ols(f"{y_expr} ~ cr({age_col}, df={spline_df})", data=d_pool).fit()
        pred = m_pool_spl.get_prediction(pd.DataFrame({age_col: age_grid})).summary_frame(alpha=0.05)
        curve_rows.append(pd.DataFrame({
            "metric": metric, age_col: age_grid, "pred": pred["mean"].to_numpy(),
            "ci_lo": pred["mean_ci_lower"].to_numpy(), "ci_hi": pred["mean_ci_upper"].to_numpy(),
        }))

    summary_df = pd.DataFrame(rows)
    curve_df = pd.concat(curve_rows, ignore_index=True) if curve_rows else pd.DataFrame()
    return summary_df, curve_df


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


def within_animal_life_stage_comparison(session_df, animals, metrics, bin_col="Life_Stage",
                                        animal_col="Animal_Name"):
    """Per animal, per metric: Adolescent vs. Adult session values,
    Mann-Whitney U (two-sided, unpaired -- sessions are not matched
    across the two life stages, just two unordered groups of sessions
    from the same animal). Deliberately NOT pooled across `animals`: this
    is a set of separate within-animal comparisons (see age_effects.
    assign_life_stage_bin's module docstring -- Knuckles/Sonic are
    littermates, not independent replicates of "adolescent").
    """
    rows = []
    for animal in animals:
        d_animal = session_df[session_df[animal_col] == animal]
        for metric, label in metrics:
            d = d_animal.dropna(subset=[metric, bin_col])
            adol = d.loc[d[bin_col] == "Adolescent", metric].values
            adult = d.loc[d[bin_col] == "Adult", metric].values
            if len(adol) >= 1 and len(adult) >= 1:
                u_stat, p = stats.mannwhitneyu(adol, adult, alternative="two-sided")
            else:
                u_stat, p = np.nan, np.nan
            rows.append(dict(
                animal=animal, metric=metric, label=label,
                n_adolescent=int(len(adol)), n_adult=int(len(adult)),
                median_adolescent=float(np.median(adol)) if len(adol) else np.nan,
                median_adult=float(np.median(adult)) if len(adult) else np.nan,
                iqr_adolescent=float(np.subtract(*np.percentile(adol, [75, 25]))) if len(adol) else np.nan,
                iqr_adult=float(np.subtract(*np.percentile(adult, [75, 25]))) if len(adult) else np.nan,
                u_stat=float(u_stat) if pd.notna(u_stat) else np.nan, p=float(p) if pd.notna(p) else np.nan,
            ))
    return pd.DataFrame(rows)


def within_animal_life_stage_comparison_adjusted(session_df, animals, metrics, bin_col="Life_Stage",
                                                  animal_col="Animal_Name", condition_col="prob_Condition"):
    """Condition-adjusted companion to `within_animal_life_stage_comparison`.
    Per animal, per metric: OLS `metric ~ C(Life_Stage) + C(prob_Condition)`,
    reporting the Life_Stage (Adult vs. Adolescent) coefficient after
    controlling for prob_Condition. Needed because each animal's own
    condition MIX shifts sharply between its Adolescent and Adult
    sessions (verified: e.g. Knuckles is 84%% 80-20 as an adolescent vs.
    38%% as an adult) -- without this adjustment, a raw Adolescent-vs-
    Adult difference in a condition-sensitive metric could just be
    reflecting that mix shift, not maturation.
    """
    rows = []
    for animal in animals:
        d_animal = session_df[session_df[animal_col] == animal]
        for metric, label in metrics:
            d = d_animal.dropna(subset=[metric, bin_col, condition_col]).copy()
            n_conditions = d[condition_col].nunique()
            if d[bin_col].nunique() < 2 or n_conditions < 2 or len(d) < n_conditions + 2:
                rows.append(dict(animal=animal, metric=metric, label=label, n_sessions=int(len(d)),
                                 adj_coef=np.nan, adj_p=np.nan, note="not estimable"))
                continue
            fit = smf.ols(f"Q('{metric}') ~ C({bin_col}) + C({condition_col})", data=d).fit()
            term = [t for t in fit.params.index if t.startswith(f"C({bin_col})")][0]
            rows.append(dict(
                animal=animal, metric=metric, label=label, n_sessions=int(len(d)),
                adj_coef=float(fit.params[term]), adj_p=float(fit.pvalues[term]), note="",
            ))
    return pd.DataFrame(rows)
