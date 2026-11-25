"""Q-learning + choice-kernel models: multi-start fitting, per-session reset,
the outcome-split (post-win / post-loss) kernel, and a simulation null.

Reviewer-response analysis RA8. Written to check three things the
submitted analysis did not: (1) whether the single-start L-BFGS-B fits used
throughout the pipeline (`q_following_model.fit_sticky_qlearning`) reach the
global optimum; (2) whether carrying Q-values and the previous choice across
session boundaries during fitting (as that function does, unlike
`compute_qvalues_sticky` and the Methods, which reset at each session)
changes the fitted parameters; (3) whether the outcome-split kernel result
quoted in the Results (kappa_win > kappa_loss) survives a proper fit and
exceeds what the single-kernel model itself produces when its simulated
choices are refitted with the split model.

Model (identical parameterisation to q_following_model):
    stick(t) = +1 if the previous choice was right, -1 if left, 0 on the
               first trial (of a session when reset=True)
    z(t)     = beta * (Q_right - Q_left) + k(t) * stick(t)
    P(right) = sigmoid(z)
    single kernel:  k(t) = kappa
    outcome split:  k(t) = kappa_win if trial t-1 was rewarded else kappa_loss
    Q_chosen <- Q_chosen + alpha * (reward - Q_chosen); Q initialised to 0.5.

Likelihood loops are plain Python on float lists (no numba in the pipeline
environment); fits are parallelised across processes by the caller.
"""

import math
import numpy as np
import pandas as pd
from scipy.optimize import minimize

PARAM_NAMES = {"single": ["alpha", "beta", "kappa"],
               "split": ["alpha", "beta", "kappa_win", "kappa_loss"]}


def _log_sigmoid(x):
    # log(1 / (1 + exp(-x))), numerically stable
    if x >= 0:
        return -math.log1p(math.exp(-x))
    return x - math.log1p(math.exp(x))


def sessions_from_df(df, animal):
    """List of (choices, rewards, high_is_right) int lists, one per session,
    in Session_ID / Trial order -- the same ordering fit_sticky_qlearning uses."""
    a = df[df["Animal_Name"] == animal].sort_values(["Session_ID", "Trial"])
    out = []
    for _, s in a.groupby("Session_ID", sort=False):
        hir = s["High_Prob_Is_Right"].astype(int).tolist() if "High_Prob_Is_Right" in s else None
        out.append((s["Choice_Binary"].astype(int).tolist(), s["Outcome_Binary"].astype(int).tolist(), hir))
    return out


def nll(params, sessions, model, reset):
    if model == "single":
        alpha, beta, kappa = params
        kw = kl = kappa
    else:
        alpha, beta, kw, kl = params
    if not (0.0 < alpha < 1.0) or beta <= 0.0:
        return np.inf
    total = 0.0
    q0 = q1 = 0.5
    prev = -1
    prev_r = 0
    for ch, rw, _ in sessions:
        if reset:
            q0 = q1 = 0.5
            prev = -1
        for c, r in zip(ch, rw):
            z = beta * (q1 - q0)
            if prev >= 0:
                k = kw if prev_r == 1 else kl
                z += k if prev == 1 else -k
            total -= _log_sigmoid(z if c == 1 else -z)
            if c == 1:
                q1 += alpha * (r - q1)
            else:
                q0 += alpha * (r - q0)
            prev = c
            prev_r = r
    return total


def _bounds(model, cfg_bounds):
    b = [tuple(cfg_bounds["alpha"]), tuple(cfg_bounds["beta"]), tuple(cfg_bounds["kappa"])]
    return b if model == "single" else b + [tuple(cfg_bounds["kappa"])]


def random_starts(model, n, seed, include=None):
    rng = np.random.default_rng(seed)
    starts = [] if include is None else [list(include)]
    k = 1 if model == "single" else 2
    while len(starts) < n:
        alpha = rng.uniform(0.02, 0.98)
        beta = float(np.exp(rng.uniform(np.log(0.05), np.log(20.0))))
        kappas = list(rng.uniform(-3.0, 5.0, size=k))
        starts.append([alpha, beta] + kappas)
    return starts[:n]


def fit_one(sessions, model, reset, x0, cfg_bounds):
    res = minimize(nll, x0=np.asarray(x0, float), args=(sessions, model, reset),
                   method="L-BFGS-B", bounds=_bounds(model, cfg_bounds))
    return {"x": [float(v) for v in res.x], "nll": float(res.fun), "x0": [float(v) for v in x0],
            "converged": bool(res.success)}


def multistart(sessions, model, reset, starts, cfg_bounds, tol=0.01):
    """Fit from every start; return the best fit plus how many starts reached it."""
    fits = [fit_one(sessions, model, reset, x0, cfg_bounds) for x0 in starts]
    best = min(fits, key=lambda f: f["nll"])
    n_at_best = sum(f["nll"] <= best["nll"] + tol for f in fits)
    nlls = sorted(f["nll"] for f in fits)
    return {"best": best, "n_starts": len(fits), "n_at_best": int(n_at_best), "nll_sorted": nlls,
            "first_start": fits[0]}


def at_bound(x, model, cfg_bounds, rel=1e-3):
    flags = {}
    for name, v, (lo, hi) in zip(PARAM_NAMES[model], x, _bounds(model, cfg_bounds)):
        span = hi - lo
        flags[name] = bool(v - lo < rel * span or hi - v < rel * span)
    return flags


def n_trials(sessions):
    return int(sum(len(ch) for ch, _, _ in sessions))


def bic(nll_value, k, n):
    return float(k * math.log(n) + 2.0 * nll_value)


def simulate(params, sessions, model, rng, p_high=0.8):
    """Simulate choices from a fitted model on the animal's real session
    lengths and real block sequence (High_Prob_Is_Right per trial), drawing
    rewards with p_high for the high-probability side and 1 - p_high
    otherwise. Q resets per session. Returns sessions in the same format."""
    if model == "single":
        alpha, beta, kappa = params
        kw = kl = kappa
    else:
        alpha, beta, kw, kl = params
    out = []
    for ch, _, hir in sessions:
        if hir is None:
            raise ValueError("simulate needs High_Prob_Is_Right")
        q0 = q1 = 0.5
        prev = -1
        prev_r = 0
        sc, sr = [], []
        for h in hir:
            z = beta * (q1 - q0)
            if prev >= 0:
                k = kw if prev_r == 1 else kl
                z += k if prev == 1 else -k
            p1 = 1.0 / (1.0 + math.exp(-max(min(z, 50.0), -50.0)))
            c = 1 if rng.random() < p1 else 0
            p_rew = p_high if (c == 1) == (h == 1) else 1.0 - p_high
            r = 1 if rng.random() < p_rew else 0
            if c == 1:
                q1 += alpha * (r - q1)
            else:
                q0 += alpha * (r - q0)
            sc.append(c); sr.append(r)
            prev = c; prev_r = r
        out.append((sc, sr, hir))
    return out


# ---------------------------------------------------------------------------
# Picklable job functions for multiprocessing (one call = one task)
# ---------------------------------------------------------------------------

def job_multistart(args):
    """(key, sessions, model, reset, starts, cfg_bounds) -> (key, multistart result)."""
    key, sessions, model, reset, starts, cfg_bounds = args
    return key, multistart(sessions, model, reset, starts, cfg_bounds)


def job_null(args):
    """Simulate one dataset from the fitted single-kernel model (Q reset per
    session) and refit both models from `n_starts` random starts.
    (animal, i, params_single, sessions, cfg_bounds, n_starts, seed) ->
    dict with the split fit, both NLLs and the BIC difference."""
    animal, i, params_single, sessions, cfg_bounds, n_starts, seed = args
    rng = np.random.default_rng(seed)
    sim = simulate(params_single, sessions, "single", rng)
    single = multistart(sim, "single", True, random_starts("single", n_starts, seed + 1, include=params_single),
                        cfg_bounds)["best"]
    split = multistart(sim, "split", True,
                       random_starts("split", n_starts, seed + 2,
                                     include=list(params_single[:2]) + [params_single[2], params_single[2]]),
                       cfg_bounds)["best"]
    n = n_trials(sim)
    return {"animal": animal, "sim": i, "kappa_win": split["x"][2], "kappa_loss": split["x"][3],
            "delta_kappa": split["x"][2] - split["x"][3],
            "delta_bic_split_minus_single": bic(split["nll"], 4, n) - bic(single["nll"], 3, n),
            "alpha_split": split["x"][0], "beta_split": split["x"][1]}


def job_rl_model(args):
    """Multi-start one Supp Fig 2 model (pure / forgetting / adaptive
    forgetting) on an animal's training sessions with that module's own
    likelihood. (key, model, train_seqs, starts, bounds) -> (key, list of fits)."""
    from . import rl_model_comparison as rlc
    key, model, train_seqs, starts, bounds = args
    fn = {"pure": rlc.fit_qlearning_pure, "forgetting": rlc.fit_qlearning_forgetting,
          "adaptive_forgetting": rlc.fit_qlearning_adaptive_forgetting}[model]
    fits = []
    for x0 in starts:
        x, f = fn(train_seqs, x0, bounds)
        fits.append({"x0": [float(v) for v in x0], "x": [float(v) for v in x], "nll": float(f)})
    return key, fits
