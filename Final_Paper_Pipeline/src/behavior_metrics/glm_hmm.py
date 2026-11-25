"""GLM-HMM for binary choice (added 2026-11-13), after Ashwood et al. 2022 (Nat Neurosci).

K hidden states share one transition matrix; in state k, P(choice = right | x_t) = sigmoid(x_t . w_k).
Sessions are independent sequences (initial-state distribution at every session start). Fitted by
EM: scaled forward-backward on all sessions at once (padded arrays), weighted logistic M-step
(L-BFGS, Gaussian prior on weights, sd `prior_sd`), Dirichlet prior on transition rows and the
initial distribution (`dirichlet_alpha`). Initialised from the 1-state fit plus noise; the restart
with the highest training log posterior is kept.

Model comparison is by held-out log-likelihood over session folds, reported in bits per trial
relative to the 1-state model (Ashwood's normalised log-likelihood).

Designs (`design`):
  "value"   : intercept, Q_right - Q_left (animal's own choice-kernel model), previous choice (+1 right,
              -1 left, 0 on a session's first trial). Weights read as side bias, value sensitivity, stickiness.
  "history" : intercept, 5 lags of reward x choice sign, 5 lags of choice sign (history_agent.design). The
              frozen agent used as the null throughout the paper IS the 1-state model of this design.
"""
import numpy as np
from scipy.optimize import minimize

from . import history_agent

LN2 = np.log(2.0)


# ---------------------------------------------------------------- inputs
def design(d, kind):
    """(X, y, session id array) for one animal's trials sorted by Session_ID, Trial."""
    d = d.sort_values(["Session_ID", "Trial"])
    sess = d["Session_ID"].to_numpy()
    start = np.r_[True, sess[1:] != sess[:-1]]
    y = d["Choice_Binary"].to_numpy(float)
    if kind == "value":
        s = 2 * y - 1
        prev = np.r_[0.0, s[:-1]]; prev[start] = 0.0
        X = np.column_stack([np.ones(len(d)), d["Q_diff"].to_numpy(float), prev])
    elif kind == "history":
        H, _ = history_agent.design(y.astype(int), d["Outcome_Binary"].to_numpy(int), start)
        X = np.column_stack([np.ones(len(d)), H])
    else:
        raise ValueError(kind)
    return X, y, sess


def pad(X, y, sess, keep=None):
    """Padded (S, T, P) inputs, (S, T) choices and mask for the sessions in `keep` (default all)."""
    ids = list(dict.fromkeys(sess))
    if keep is not None:
        ids = [i for i in ids if i in keep]
    rows = [np.flatnonzero(sess == i) for i in ids]
    T = max(len(r) for r in rows); P = X.shape[1]
    Xp = np.zeros((len(rows), T, P)); yp = np.zeros((len(rows), T)); m = np.zeros((len(rows), T), bool)
    for j, r in enumerate(rows):
        Xp[j, :len(r)] = X[r]; yp[j, :len(r)] = y[r]; m[j, :len(r)] = True
    return Xp, yp, m


# ---------------------------------------------------------------- inference
def _log_emissions(Xp, yp, W):
    z = np.clip(np.einsum("stp,kp->stk", Xp, W), -30, 30)
    return yp[..., None] * -np.logaddexp(0, -z) + (1 - yp[..., None]) * -np.logaddexp(0, z)


def forward_backward(Xp, yp, m, W, A, pi, need_posteriors=True):
    """Scaled forward-backward on padded sessions. Returns (log-likelihood, gamma (S,T,K), xi sum (K,K))."""
    S, T, _ = Xp.shape; K = len(pi)
    e = np.exp(_log_emissions(Xp, yp, W))
    alpha = np.zeros((S, T, K)); c = np.ones((S, T))
    a = pi[None] * e[:, 0]; c[:, 0] = a.sum(1); alpha[:, 0] = a / c[:, 0, None]
    for t in range(1, T):
        a = (alpha[:, t - 1] @ A) * e[:, t]
        ct = a.sum(1); v = m[:, t]
        c[v, t] = ct[v]
        alpha[:, t] = np.where(v[:, None], a / np.where(v, ct, 1.0)[:, None], alpha[:, t - 1])
    ll = float(np.log(c[m]).sum())
    if not need_posteriors:
        return ll, None, None
    beta = np.ones((S, T, K)); wts = np.zeros((S, T, K))
    for t in range(T - 2, -1, -1):
        v = m[:, t + 1]
        w = e[:, t + 1] * beta[:, t + 1] / c[:, t + 1, None]
        wts[:, t + 1] = np.where(v[:, None], w, 0.0)
        beta[:, t] = np.where(v[:, None], w @ A.T, beta[:, t + 1])
    xi = A * np.einsum("sti,stj->ij", alpha[:, :-1], wts[:, 1:])
    gamma = alpha * beta
    gamma /= gamma.sum(2, keepdims=True)
    return ll, gamma, xi


# ---------------------------------------------------------------- fitting
def _fit_weighted_glm(X, y, g, w0, prior_sd):
    def f(w):
        z = np.clip(X @ w, -30, 30)
        ll = g * (y * -np.logaddexp(0, -z) + (1 - y) * -np.logaddexp(0, z))
        p = 1 / (1 + np.exp(-z))
        return -ll.sum() + 0.5 * (w @ w) / prior_sd ** 2, -(X.T @ (g * (y - p))) + w / prior_sd ** 2
    return minimize(f, w0, jac=True, method="L-BFGS-B").x


def fit(Xp, yp, m, K, rng, n_restarts=3, prior_sd=2.0, dirichlet_alpha=2.0, max_iter=300, tol=1e-5, w_init=None):
    """EM fit. Returns dict(W, A, pi, ll_train, n_iter, converged)."""
    Xf, yf = Xp[m], yp[m]
    if w_init is None:
        w_init = _fit_weighted_glm(Xf, yf, np.ones(len(yf)), np.zeros(Xp.shape[2]), prior_sd)
    best = None
    for r in range(n_restarts if K > 1 else 1):
        W = np.tile(w_init, (K, 1)) + (rng.normal(0, 0.5, (K, Xp.shape[2])) if K > 1 else 0)
        A = np.full((K, K), 0.05 / max(K - 1, 1)); np.fill_diagonal(A, 0.95 if K > 1 else 1.0)
        pi = np.full(K, 1.0 / K)
        prev = -np.inf; conv = False
        for it in range(max_iter):
            ll, gamma, xi = forward_backward(Xp, yp, m, W, A, pi)
            logpost = ll - 0.5 * (W ** 2).sum() / prior_sd ** 2 + (dirichlet_alpha - 1) * (np.log(A).sum() + np.log(pi).sum())
            if logpost - prev < tol * abs(logpost):
                conv = True; break
            prev = logpost
            g = gamma[m]
            for k in range(K):
                W[k] = _fit_weighted_glm(Xf, yf, g[:, k], W[k], prior_sd)
            if K > 1:
                A = xi + dirichlet_alpha - 1; A /= A.sum(1, keepdims=True)
                pi = gamma[:, 0].sum(0) + dirichlet_alpha - 1; pi /= pi.sum()
        cand = {"W": W.copy(), "A": A.copy(), "pi": pi.copy(), "ll_train": ll, "logpost": logpost, "n_iter": it + 1,
                "converged": conv, "restart": r}
        if best is None or cand["logpost"] > best["logpost"]:
            best = cand
    return best


def cv_loglik(X, y, sess, K_list, n_folds, seed, n_restarts=3, prior_sd=2.0, dirichlet_alpha=2.0):
    """Held-out log-likelihood per K over session folds. Returns {K: {"ll_test", "n_test"}} summed over folds."""
    ids = np.array(list(dict.fromkeys(sess)))
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(ids), n_folds)
    out = {K: {"ll_test": 0.0, "n_test": 0} for K in K_list}
    for f, test in enumerate(folds):
        test = set(test); train = set(ids) - test
        Xa, ya, ma = pad(X, y, sess, train); Xb, yb, mb = pad(X, y, sess, test)
        for K in K_list:
            fitk = fit(Xa, ya, ma, K, np.random.default_rng([seed, f, K]), n_restarts, prior_sd, dirichlet_alpha)
            ll, _, _ = forward_backward(Xb, yb, mb, fitk["W"], fitk["A"], fitk["pi"], need_posteriors=False)
            out[K]["ll_test"] += ll; out[K]["n_test"] += int(mb.sum())
    return out


def bits_per_trial_gain(cv):
    """Held-out log-likelihood relative to K = 1, in bits per trial."""
    base = cv[1]["ll_test"]
    return {K: (v["ll_test"] - base) / (v["n_test"] * LN2) for K, v in cv.items()}


def cv_job(args):
    """(tag, animal, d, kind, K_list, n_folds, seed, n_restarts) -> row dict with the bits/trial gain per K."""
    tag, animal, d, kind, K_list, n_folds, seed, n_restarts = args
    X, y, sess = design(d, kind)
    cv = cv_loglik(X, y, sess, K_list, n_folds, seed, n_restarts)
    gain = bits_per_trial_gain(cv)
    return {"tag": tag, "Animal_Name": animal, "design": kind, "n_trials": int(len(y)),
            **{f"gain_K{K}": gain[K] for K in K_list}, **{f"ll_test_K{K}": cv[K]["ll_test"] for K in K_list}}


def full_fit_job(args):
    """(animal, d, kind, K, seed, n_restarts) -> fitted params and per-trial posteriors on all sessions,
    states ordered by their value (or summed reward-history) weight, high to low."""
    animal, d, kind, K, seed, n_restarts = args
    d = d.sort_values(["Session_ID", "Trial"]).reset_index(drop=True)
    X, y, sess = design(d, kind)
    Xp, yp, m = pad(X, y, sess)
    f = fit(Xp, yp, m, K, np.random.default_rng(seed), n_restarts)
    _, gamma, _ = forward_backward(Xp, yp, m, f["W"], f["A"], f["pi"])
    key = f["W"][:, 1] if kind == "value" else f["W"][:, 1:6].sum(1)
    order = np.argsort(-key)
    post = gamma[m][:, order]
    return {"Animal_Name": animal, "design": kind, "K": K, "W": f["W"][order], "A": f["A"][np.ix_(order, order)],
            "pi": f["pi"][order], "posterior": post, "Session_ID": d["Session_ID"].to_numpy(), "Trial": d["Trial"].to_numpy(),
            "converged": f["converged"], "n_iter": f["n_iter"]}
