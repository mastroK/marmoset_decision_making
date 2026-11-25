"""Supplementary figure: sticky Q-learning (Q-learning with a choice kernel; alpha,
beta, kappa) by reward schedule, with a parameter-recovery check per schedule
(notebooks/SuppFig_RL_by_schedule.ipynb).

Model and fitter are the paper's own: `q_following_model.fit_sticky_qlearning`
(Q-values and choice kernel reset every session, multi-start L-BFGS-B, bounds
from config suppfig3) and its generative twin `fig8_kmeans.simulate_sticky_on_
schedule` (same reset, reward probability p_high on the block's high side and
1 - p_high otherwise). Every simulation is run on the animal's OWN real session
structure for the schedule in question (block sides, block lengths, session
breaks), so the recovery check asks whether the parameters are identifiable from
the trials that were actually collected, not from an idealised task.

What is new here:
* `simulate_refit`: simulate one parameter set on one animal's sessions and refit
  it (used for the recovery check and for the PT2026 practice control, which is
  the same operation with the baseline fit replayed on the return sessions; the
  practice control reproduces the SfN-poster script
  compute_pt2026_return_param_null.py exactly: same sort order, seeds (seed, sim),
  20 starts, fit seed 42);
* recovery summaries (bias, error, how often a refit sits at a bound);
* the profile likelihood of alpha (beta, kappa re-optimised at each fixed alpha),
  which shows directly whether alpha is constrained by the data at a schedule;
* paired tests between schedules with Holm correction across the three
  parameters (as in the poster code).
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from . import fig8_kmeans as f8
from . import fig9_cross_species as f9
from . import q_following_model as qf

PAR = ["alpha", "beta", "kappa"]


# --------------------------------------------------------------------------- simulate + refit
def _animal_arrays(df_animal):
    g = df_animal.sort_values(["Session_ID", "Trial"]).reset_index(drop=True)
    sid = g["Session_ID"].to_numpy()
    start = np.r_[True, sid[1:] != sid[:-1]]
    return g, sid, start


def simulate_refit(df_animal, params, p_high, x0, bounds, n_starts, fit_seed, rng_seed):
    """Simulate `params` (alpha, beta, kappa) on the animal's own sessions
    (`df_animal`: one animal, one schedule; High_Prob_Is_Right gives the block's
    high side) with `np.random.default_rng(rng_seed)` and refit the simulated
    choices with `fit_sticky_qlearning` (n_starts, fit_seed, reset per session).
    Returns the refitted parameters, nll, n_starts_at_best and the simulated
    P(high-probability choice)."""
    g, sid, start = _animal_arrays(df_animal)
    rng = np.random.default_rng(rng_seed)
    hp = g["High_Prob_Is_Right"].to_numpy(bool)
    ch, rw = f8.simulate_sticky_on_schedule(params["alpha"], params["beta"], params["kappa"], hp, start, p_high, rng)
    sim_df = pd.DataFrame({"Animal_Name": g["Animal_Name"].iloc[0], "Session_ID": sid, "Trial": g["Trial"].to_numpy(),
                           "Choice_Binary": ch, "Outcome_Binary": rw})
    r = qf.fit_sticky_qlearning(sim_df, x0, bounds, n_starts=n_starts, seed=fit_seed, reset_per_session=True).iloc[0]
    return {**{k: float(r[k]) for k in PAR}, "nll": float(r["nll"]), "n_starts_at_best": int(r["n_starts_at_best"]),
            "n_trials": int(len(g)), "sim_p_high_choice": float(np.mean(ch == hp.astype(int)))}


def run_simulate_refit(jobs, x0, bounds, n_starts, fit_seed, n_jobs=-1):
    """jobs: dicts with `df` (one animal, one schedule), `params`, `p_high`,
    `rng_seed` and any identifying keys (copied to the output). One row per job."""
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=n_jobs)(delayed(simulate_refit)(j["df"], j["params"], j["p_high"], x0, bounds, n_starts,
                                                          fit_seed, j["rng_seed"]) for j in jobs)
    rows = []
    for j, r in zip(jobs, res):
        ids = {k: v for k, v in j.items() if k not in ("df", "params", "rng_seed")}
        rows.append({**ids, **{f"gen_{p}": float(j["params"][p]) for p in PAR}, **{f"rec_{p}": r[p] for p in PAR},
                     **{k: r[k] for k in ("nll", "n_starts_at_best", "n_trials", "sim_p_high_choice")}})
    return pd.DataFrame(rows)


def flag_bounds(df, bounds, cols_fmt="{}", tol=1e-3):
    """Boolean columns `<p>_at_bound` (within tol of either bound) for each parameter."""
    out = df.copy()
    for p in PAR:
        lo, hi = bounds[p]
        v = out[cols_fmt.format(p)]
        out[f"{p}_at_bound"] = (np.abs(v - lo) <= tol) | (np.abs(v - hi) <= tol)
    out["any_at_bound"] = out[[f"{p}_at_bound" for p in PAR]].any(axis=1)
    return out


def recovery_by_animal(rec, keys):
    """Per (keys..., animal): generating value, mean / median / 95% range of the
    recovered values over simulations, mean error (recovered - generating) and the
    fraction of refits with that parameter at a bound."""
    rows = []
    for k, g in rec.groupby(keys + ["Animal_Name"], sort=False):
        row = dict(zip(keys + ["Animal_Name"], k))
        row["n_sims"] = int(len(g))
        for p in PAR:
            v = g[f"rec_{p}"].to_numpy(float)
            row[f"gen_{p}"] = float(g[f"gen_{p}"].iloc[0])
            row[f"rec_{p}_mean"] = float(v.mean())
            row[f"rec_{p}_median"] = float(np.median(v))
            row[f"rec_{p}_ci95_low"], row[f"rec_{p}_ci95_high"] = (float(x) for x in np.percentile(v, [2.5, 97.5]))
            row[f"err_{p}_mean"] = float(np.mean(v - row[f"gen_{p}"]))
            row[f"abs_err_{p}_median"] = float(np.median(np.abs(v - row[f"gen_{p}"])))
            row[f"frac_rec_{p}_at_bound"] = float(g[f"{p}_at_bound"].mean())
            row[f"gen_{p}_inside_rec_ci95"] = bool(row[f"rec_{p}_ci95_low"] <= row[f"gen_{p}"] <= row[f"rec_{p}_ci95_high"])
        row["frac_any_at_bound"] = float(g["any_at_bound"].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def recovery_by_schedule(rec, by_animal, keys):
    """Per (keys...): over all refits, the fraction at a bound (per parameter, any)
    and the median absolute error relative to the generating value; over animals,
    the Pearson r between generating and mean recovered values (n animals given)
    and the mean error."""
    out = {}
    for k, g in rec.groupby(keys, sort=False):
        k = k if isinstance(k, tuple) else (k,)
        ba = by_animal
        for kk, vv in zip(keys, k):
            ba = ba[ba[kk] == vv]
        res = {"n_animals": int(g["Animal_Name"].nunique()), "n_refits": int(len(g)),
               "frac_refits_any_at_bound": float(g["any_at_bound"].mean())}
        for p in PAR:
            e = g[f"rec_{p}"] - g[f"gen_{p}"]
            rel = np.abs(e) / np.maximum(np.abs(g[f"gen_{p}"]), 1e-9)
            res[p] = {"frac_refits_at_bound": float(g[f"{p}_at_bound"].mean()),
                      "frac_generating_at_bound": float(g[f"gen_{p}_at_bound"].mean()) if f"gen_{p}_at_bound" in g else None,
                      "mean_error_rec_minus_gen": float(e.mean()),
                      "median_abs_error": float(np.median(np.abs(e))),
                      "median_abs_relative_error": float(np.median(rel)),
                      "n_animals_gen_inside_rec_ci95": int(ba[f"gen_{p}_inside_rec_ci95"].sum()),
                      "pearson_r_gen_vs_mean_rec_across_animals":
                          float(np.corrcoef(ba[f"gen_{p}"], ba[f"rec_{p}_mean"])[0, 1])
                          if len(ba) > 2 and ba[f"gen_{p}"].std() > 0 and ba[f"rec_{p}_mean"].std() > 0 else None}
        out["|".join(map(str, k))] = res
    return out


# --------------------------------------------------------------------------- practice control
def practice_control(sims, real_return, baseline, arms):
    """Frozen-baseline practice control (PT2026 return to 80-20). sims: one row per
    (Animal_Name, sim) with the refitted alpha/beta/kappa of the baseline fit
    replayed on the mouse's own return sessions. Per mouse: 95% range of its refits,
    real return value and whether it is outside. Per arm (as the poster's S2_11): the
    distribution over simulations of the arm mean of the refits, its 95% range and
    the empirical two-sided p of the real arm mean ((count + 1) / (n + 1))."""
    per_mouse = {}
    for a, g in sims.groupby("Animal_Name"):
        per_mouse[a] = {}
        for p in PAR:
            lo, hi = np.percentile(g[p], [2.5, 97.5])
            real = float(real_return.loc[a, p])
            per_mouse[a][p] = {"baseline_fit": float(baseline.loc[a, p]), "null_mean": float(g[p].mean()),
                               "null_ci95": [float(lo), float(hi)], "real_return": real,
                               "outside_own_ci95": bool(not (lo <= real <= hi)),
                               "p_two_sided": f8._emp_p_two_sided(g[p].to_numpy(float), real)}
    by_arm = {}
    for arm, am in arms.items():
        res = {}
        for p in PAR:
            grp = sims[sims["Animal_Name"].isin(am)].groupby("sim")[p].mean().to_numpy()
            real = float(real_return.loc[am, p].mean())
            lo_p = (np.sum(grp <= real) + 1) / (len(grp) + 1)
            hi_p = (np.sum(grp >= real) + 1) / (len(grp) + 1)
            res[p] = {"null_group_mean": float(grp.mean()),
                      "null_group_ci95": [float(np.percentile(grp, 2.5)), float(np.percentile(grp, 97.5))],
                      "real_return_mean": real, "baseline_mean": float(baseline.loc[am, p].mean()),
                      "p_two_sided_group": float(min(1.0, 2 * min(lo_p, hi_p))),
                      "n_mice_outside_own_ci95": int(sum(per_mouse[a][p]["outside_own_ci95"] for a in am)),
                      "n_mice_real_above_own_null_mean": int(sum(per_mouse[a][p]["real_return"] > per_mouse[a][p]["null_mean"]
                                                                 for a in am)),
                      "n_mice": len(am)}
        by_arm[arm] = res
    return per_mouse, by_arm


# --------------------------------------------------------------------------- statistics
def paired_holm(a, b, params=PAR):
    """Paired t-test b - a for each parameter (fig9_cross_species.paired), Holm
    across the parameters. a, b: DataFrames indexed by animal."""
    res = {p: f9.paired(a[p], b[p]) for p in params}
    return f9.holm_into(res)


# --------------------------------------------------------------------------- profile likelihood
def _choices(df_animal):
    g = df_animal.sort_values(["Session_ID", "Trial"])
    return (g["Choice_Binary"].astype(int).tolist(), g["Outcome_Binary"].astype(int).tolist(),
            qf._session_starts(g["Session_ID"].tolist()))


def _profile_one(df_animal, alpha, starts_bk, bounds):
    ch, rw, ns = _choices(df_animal)
    f = lambda bk: qf._qlearn_sticky_nll((alpha, bk[0], bk[1]), ch, rw, ns)
    fits = [minimize(f, x0=np.array(s, float), method="L-BFGS-B",
                     bounds=[tuple(bounds["beta"]), tuple(bounds["kappa"])]) for s in starts_bk]
    best = min(fits, key=lambda r: r.fun)
    return {"alpha": float(alpha), "beta": float(best.x[0]), "kappa": float(best.x[1]), "nll": float(best.fun)}


def alpha_profile(dfs_by_cell, fits_by_cell, alpha_grid, bounds, extra_starts=((2.0, 0.0), (1.0, 1.0)), n_jobs=-1):
    """Profile negative log-likelihood of alpha: for each cell (key -> one animal's
    trials at one schedule) and each alpha in `alpha_grid`, beta and kappa are
    re-optimised (starts: the cell's own fitted beta, kappa plus `extra_starts`).
    delta_nll = nll(alpha) - the cell's own fitted nll (min over the grid if lower).
    One row per (cell, alpha)."""
    from joblib import Parallel, delayed
    jobs = []
    for key, d in dfs_by_cell.items():
        fp = fits_by_cell[key]
        starts = [(fp["beta"], fp["kappa"])] + [tuple(s) for s in extra_starts]
        for a in alpha_grid:
            jobs.append((key, d, a, starts))
    res = Parallel(n_jobs=n_jobs)(delayed(_profile_one)(d, a, st, bounds) for _, d, a, st in jobs)
    df = pd.DataFrame([{**dict(zip(("condition", "Animal_Name"), key)), **r} for (key, *_), r in zip(jobs, res)])
    ref = {k: v["nll"] for k, v in fits_by_cell.items()}
    df["fit_nll"] = [ref[(c, a)] for c, a in zip(df["condition"], df["Animal_Name"])]
    df["min_nll"] = np.minimum(df.groupby(["condition", "Animal_Name"])["nll"].transform("min"), df["fit_nll"])
    df["delta_nll"] = df["nll"] - df["min_nll"]
    return df


def profile_interval(prof, threshold=1.92):
    """Per cell: the approximate 95% profile interval of alpha, i.e. where
    delta_nll <= `threshold` (1.92 = the chi-square(1) 95% cut / 2), with each end
    linearly interpolated between grid points (an end at the grid edge / the fit
    bound is reported as that edge), and delta_nll at every grid alpha."""
    out = {}
    for (c, a), g in prof.groupby(["condition", "Animal_Name"]):
        g = g.sort_values("alpha").reset_index(drop=True)
        x, y = g["alpha"].to_numpy(float), g["delta_nll"].to_numpy(float)
        ins = np.flatnonzero(y <= threshold)
        i0, i1 = ins.min(), ins.max()
        lo = x[i0] if i0 == 0 else x[i0 - 1] + (threshold - y[i0 - 1]) * (x[i0] - x[i0 - 1]) / (y[i0] - y[i0 - 1])
        hi = x[i1] if i1 == len(x) - 1 else x[i1] + (threshold - y[i1]) * (x[i1 + 1] - x[i1]) / (y[i1 + 1] - y[i1])
        out[f"{c}|{a}"] = {"alpha_at_min_on_grid": float(x[np.argmin(g["nll"].to_numpy())]),
                           "profile_95_low": float(lo), "profile_95_high": float(hi),
                           "upper_end_at_fit_bound": bool(i1 == len(x) - 1),
                           "delta_nll_at_grid_alpha": {f"{v:g}": float(w) for v, w in zip(x, y)}}
    return out
