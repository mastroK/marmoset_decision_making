"""Frozen strategy vs the ideal Bayesian observer (RA14, added 2026-11-24).

Source of the ideal observer: Beron, Neufeld, Linderman & Sabatini, unpublished eLife submission
(13 May 2021), Methods "Simplified HMM log-odds update" (lines 775-818). With R = odds that the
RIGHT port is the rewarded one, s = q / (1 - q) (odds the hidden side stays) and x = p / (1 - p)
(odds of the emission), one trial updates

    Rc = x ** (c_bar * r_bar) * R        (conditioning; c_bar = +1 right / -1 left, r_bar = +1 / -1)
    R' = (1 + s * Rc) / (s + Rc)         (prediction; R' stays within [1/s, s])

Two corrections to that text, used here: line 801 should read Psi^(c) (not Psi^(c+1)), and the bound
1/(sx) <= . <= sx on line 816 holds for the conditional odds Rc, not for R(t+1).

The split. The frozen strategy (history_agent.py) is
    logit P(right) = b0 + sum_k b_k r_{t-k} s_{t-k} + sum_k w_k s_{t-k},   s = +/-1, r = 0/1.
Since r s = (s (2r - 1) + s) / 2, the same model is exactly
    b0 + sum_k e_k s_{t-k} (2 r_{t-k} - 1) + sum_k eps_k s_{t-k},   e_k = b_k / 2,  eps_k = w_k + b_k / 2.
e_k is symmetric evidence (a win pulls toward a side as much as a loss pushes away), as in the ideal
observer; eps_k is stickiness, a pull to repeat whatever the outcome.

The benchmark. The ideal observer is not eps = 0 in this regression: with a stochastic choice rule
its past choices carry evidence from beyond the 5 lags, so a 5-lag fit gives it apparent stickiness.
The benchmark is therefore the same regression fitted to the ideal observer run on the animal's own
sessions (same session starts and high-probability sides; rewards drawn from p), n_runs times.
"""
import os
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import history_agent as ha

K = ha.K_DEFAULT


# ----------------------------------------------------------------------------- the split
def split_theta(theta, K=K):
    """Evidence / stickiness split of history-agent coefficients theta = [b0, b_1..b_K, w_1..w_K]."""
    th = np.asarray(theta, float)
    b, w = th[1:1 + K], th[1 + K:1 + 2 * K]
    e, eps = b / 2, w + b / 2
    return {"bias": float(th[0]), "e": e.tolist(), "eps": eps.tolist(),
            "evidence_sum": float(e.sum()), "stickiness_sum": float(eps.sum()),
            "evidence_lag1": float(e[0]), "stickiness_lag1": float(eps[0]),
            "win_sum": float((b + w).sum()),     # summed log-odds push toward a side after a rewarded choice there
            "loss_sum": float(w.sum())}          # ... after an unrewarded choice there (ideal: negative)


# ----------------------------------------------------------------------------- the ideal observer
def simulate_ideal(hp_is_right, start, p, q, rng, n_runs, policy="thompson"):
    """n_runs independent runs of the ideal observer on one schedule (vectorised over runs).
    Belief resets to 1:1 at every session start. Choice rule (the paper's two policies, lines 840-850):
    policy="thompson": P(right) = belief; policy="greedy": the more likely side (a coin flip at 1:1).
    Returns (choice, reward), each n_runs x n_trials int arrays."""
    if not 0.5 < p < 1.0:
        raise ValueError("p must be in (0.5, 1): the update is a limit at p = 1")
    hp = np.asarray(hp_is_right, bool); st = np.asarray(start, bool); n = len(hp)
    s, logx = q / (1 - q), np.log(p / (1 - p))
    u1, u2 = rng.random((n_runs, n)), rng.random((n_runs, n))
    ch = np.zeros((n_runs, n), np.int8); rw = np.zeros((n_runs, n), np.int8)
    R = np.ones(n_runs)
    for t in range(n):
        if st[t]:
            R[:] = 1.0
        if policy == "greedy":
            c = np.where(R == 1.0, u1[:, t] < 0.5, R > 1.0)
        else:
            c = u1[:, t] < R / (1.0 + R)
        good = c == hp[t]
        r = u2[:, t] < np.where(good, p, 1.0 - p)
        sign = np.where(c, 1.0, -1.0) * np.where(r, 1.0, -1.0)
        Rc = R * np.exp(sign * logx)
        R = (1.0 + s * Rc) / (s + Rc)
        ch[:, t], rw[:, t] = c, r
    return ch, rw


def simulate_ideal_hsmm(hp_is_right, start, p, dur_pmf, d0, rng, n_runs, policy="thompson"):
    """Block-length-aware ideal observer (hidden semi-Markov): it knows the distribution of block
    lengths (dur_pmf[k-1] = P(block lasts k trials)), that every block change flips the rewarded side,
    and how many trials of the first block had passed at session start (d0). It tracks a joint belief
    over (rewarded side, trials elapsed in the current block). With a fixed length and d0 known (the
    marmoset task) it knows every reversal time and only has to learn the starting side.
    Same choice rules and outputs as simulate_ideal."""
    if not 0.5 < p < 1.0:
        raise ValueError("p must be in (0.5, 1)")
    pmf = np.asarray(dur_pmf, float); pmf = pmf / pmf.sum(); Lmax = len(pmf)
    surv = np.r_[1.0, 1.0 - np.cumsum(pmf)[:-1]]                   # P(L >= k), k = 1..Lmax
    with np.errstate(divide="ignore", invalid="ignore"):
        haz = np.where(surv > 1e-12, pmf / surv, 1.0)                 # P(block ends after trial k | lasted k-1)
    hp = np.asarray(hp_is_right, bool); st = np.asarray(start, bool); n = len(hp)
    u1, u2 = rng.random((n_runs, n)), rng.random((n_runs, n))
    ch = np.zeros((n_runs, n), np.int8); rw = np.zeros((n_runs, n), np.int8)
    B = np.zeros((n_runs, 2, Lmax))                                   # [run, side (0 left, 1 right), d]
    for t in range(n):
        if st[t]:
            B[:] = 0.0; B[:, :, min(d0, Lmax - 1)] = 0.5
        pr = B[:, 1, :].sum(axis=1)
        if policy == "greedy":
            c = np.where(np.isclose(pr, 0.5), u1[:, t] < 0.5, pr > 0.5)
        else:
            c = u1[:, t] < pr
        good = c == hp[t]
        r = u2[:, t] < np.where(good, p, 1.0 - p)
        # likelihood of the outcome under each side
        lik_right = np.where(c, np.where(r, p, 1 - p), np.where(r, 1 - p, p))
        lik_left = np.where(c, np.where(r, 1 - p, p), np.where(r, p, 1 - p))
        B[:, 1, :] *= lik_right[:, None]; B[:, 0, :] *= lik_left[:, None]
        B /= B.sum(axis=(1, 2), keepdims=True)
        # transition: the block either continues (d -> d + 1) or ends (side flips, d -> 0)
        end = B * haz[None, None, :]
        cont = B * (1.0 - haz[None, None, :])
        newB = np.zeros_like(B)
        newB[:, :, 1:] = cont[:, :, :-1]
        newB[:, 0, 0] = end[:, 1, :].sum(axis=1)
        newB[:, 1, 0] = end[:, 0, :].sum(axis=1)
        B = newB / newB.sum(axis=(1, 2), keepdims=True)
        ch[:, t], rw[:, t] = c, r
    return ch, rw


def _simulate(hp, start, p, observer, rng, n_runs, policy):
    """observer: a float q (Markov ideal observer) or {"dur_pmf": [...], "d0": int} (block-length-aware)."""
    if isinstance(observer, dict):
        return simulate_ideal_hsmm(hp, start, p, observer["dur_pmf"], observer["d0"], rng, n_runs, policy)
    return simulate_ideal(hp, start, p, observer, rng, n_runs, policy)


def _fit_quiet(choice, reward, start):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            th = ha.fit(choice, reward, start)
        except Exception:  # noqa: BLE001 -- a failed fit is dropped and counted
            return None
    return th if np.all(np.isfinite(th)) and np.max(np.abs(th)) < 15 else None


def ideal_benchmark_one(df_animal, p, q, n_runs, seed):
    """q: a stay probability (Markov ideal observer) or a block-length-aware observer spec (see _simulate).
    Fit the history agent to n_runs ideal-observer runs on one animal's sessions.
    Returns a DataFrame, one row per successful run, with the split_theta summaries."""
    d = df_animal.sort_values(["Session_ID", "Trial"])
    sess = d["Session_ID"].to_numpy()
    start = np.r_[True, sess[1:] != sess[:-1]]
    ch, rw = _simulate(d["High_Prob_Is_Right"].to_numpy(bool), start, p, q, np.random.default_rng(seed), n_runs, "thompson")
    rows = []
    for i in range(n_runs):
        th = _fit_quiet(ch[i], rw[i], start)
        if th is not None:
            sp = split_theta(th); sp.pop("e"); sp.pop("eps")
            rows.append({"run": i, **sp})
    return pd.DataFrame(rows)


def ideal_benchmarks(jobs, n_runs, seed, n_jobs=-1):
    """jobs: list of (key, df_animal, p, q). Returns {key: DataFrame of runs}. Each job gets its own
    seed (seed + index), so results do not depend on the number of workers."""
    res = Parallel(n_jobs=n_jobs)(delayed(ideal_benchmark_one)(d, p, q, n_runs, seed + i)
                                  for i, (_, d, p, q) in enumerate(jobs))
    return {key: r for (key, _, _, _), r in zip(jobs, res)}


def ideal_occupancy_one(df_animal, p, q, policy, n_runs, seed, model, window, states):
    """State occupancy of the ideal observer on one animal's labelled sessions, through the same path
    as the frozen-strategy null of Figs 8-9 (fig8_kmeans._null_one): simulated choices -> the four
    state features (fig8_kmeans.features_from_choices) -> the unchanged K-means model -> occupancy of
    labelled trials outside the post-reversal window. One row per run; Bias = Left + Right Bias."""
    from . import fig8_kmeans as f8, kmeans_states as kms
    d = df_animal.sort_values(["Session_ID", "Trial"]).reset_index(drop=True)
    sess = d["Session_ID"].to_numpy()
    start = np.r_[True, sess[1:] != sess[:-1]]
    hp = d["High_Prob_Is_Right"].to_numpy(bool)
    post = d["Post_Reversal"].to_numpy(bool)
    ch, rw = _simulate(hp, start, p, q, np.random.default_rng(seed), n_runs, policy)
    rows = []
    for i in range(n_runs):
        f = f8.features_from_choices(ch[i].astype(float), rw[i].astype(float), start, hp, p, window)
        lab = kms.assign_states(f, model)["KMeans_State"].to_numpy(object)
        m = pd.notna(lab) & ~post
        tot = m.sum()
        row = {"run": i, "switch_rate": float(np.mean(ch[i][1:][~start[1:]] != ch[i][:-1][~start[1:]]))}
        for st in states:
            row[st] = float(np.sum(m & (lab == st)) / tot) if tot else np.nan
        row["Bias"] = row.get("Left Bias", 0.0) + row.get("Right Bias", 0.0)
        rows.append(row)
    return pd.DataFrame(rows)


def summarise_runs(runs, real_value, col):
    """Ideal-observer mean and 2.5-97.5 percentiles of `col`, and the two-sided empirical p of the
    animal's value against the runs."""
    v = runs[col].to_numpy()
    lo, hi = np.percentile(v, [2.5, 97.5])
    n = len(v)
    p = min(1.0, 2 * min((1 + (v >= real_value).sum()) / (1 + n), (1 + (v <= real_value).sum()) / (1 + n)))
    return {"ideal_mean": float(v.mean()), "ideal_lo95": float(lo), "ideal_hi95": float(hi), "n_runs": int(n),
            "real": float(real_value), "excess": float(real_value - v.mean()), "p_empirical_two_sided": float(p)}


# ----------------------------------------------------------------------------- data (as notebooks/Fig9.ipynb)
def load_schedule_sets(config, notebooks_dir, return_model=False):
    """The per-schedule trial frames of Fig9.ipynb (cells 3 and 5), unlabelled. Keys (group, set):
    ("marmoset", "80-20 main") = Figs 6-7 data set; ("marmoset", "80-20" / "90-10" / "100-0") = the Fig 8
    data set; ("mouse_beron", schedule); ("mouse_pt2026", "80-20") = baseline, ("mouse_pt2026", "90-10"
    / "70-30") = the switch arms (9 mice each, the same mice as their baseline)."""
    from ..features import state_features
    from ..io.load_snapshots import load_snapshot
    from . import cross_condition_3way as cc3, fig8_kmeans as f8, fig9_cross_species as f9, kmeans_states as kms
    from . import pt2026_data as ptd
    st, kc, f9c, f8c = config["state_taxonomy"], config["kmeans_states"], config["fig9"], config["fig8_3cond"]
    roll, post = st["rolling_window"], kc["adaptation_window"]
    c2p = {k: float(v) for k, v in f9c["condition_to_prob"].items()}
    cs_dir = os.path.normpath(os.path.join(notebooks_dir, "..", f9c["cross_species_dir"]))
    raw80 = load_snapshot(config, st["input_files"]["reversal_80_20_2abt"])
    df_fit = state_features.build_state_features_df(raw80, st["task_type"], st["prob_condition"], roll)
    model = kms.fit_kmeans_states(df_fit, kc["features"], k=kc["k"], seed=kc["seed"], n_init=kc["n_init"])
    sets = {("marmoset", "80-20 main"): df_fit}
    conds = ["80-20", "90-10", "100-0"]
    dfs_loader, _ = cc3.load_and_classify_3way(f8c.get("master_input_file"), cs_dir, conds, f8c["overlapping_animals"], st)
    feat, _ = f8.rebuild_condition_features(dfs_loader, conds, st["task_type"], roll)
    for c in conds:
        sets[("marmoset", c)] = feat[c]
    beron, _ = f9.load_beron(os.path.join(cs_dir, "celia_beron_bandit_data.csv"), c2p, ["70-30", "80-20", "90-10"], roll, 5)
    for c, d in beron.items():
        sets[("mouse_beron", c)] = d
    pt_raw, _, _ = ptd.load_pt2026_trials(config)
    ph, _ = ptd.phase_features(pt_raw, config, model, post)
    sets[("mouse_pt2026", "80-20")] = ph["baseline"]
    for c, d in ph["switch"].items():
        sets[("mouse_pt2026", c)] = d
    return (sets, model) if return_model else sets
