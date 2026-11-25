"""Choice-history logistic-regression agent (added 2026-11-04), used as the
fixed-policy ("frozen strategy") null in Figures 8 and 9.

Model: P(right on trial t) = logistic(b0 + sum_k b_k * r_{t-k} s_{t-k} + sum_k w_k * s_{t-k}),
k = 1..K (K = 5), where s = +1 for a right choice and -1 for a left choice and r is the
reward (0/1). b_k weighs rewarded choices (reward-following), w_k all previous choices
(stickiness), b0 a side bias. History is reset at the start of every session (lags that
reach into the previous session are 0), and the first K trials of a session are not used
for fitting, as in the lab's frozen-strategy control.

Why this agent and not the Q-learning model with a choice kernel: the frozen-strategy
control needs an agent that reproduces each animal's own behaviour before it is used as a
null. The choice-kernel model misses Exploitation and Bias occupancy by 0.05-0.10
(Supp Fig 5c); this agent is checked against each animal's occupancy in the figure
notebooks (`calibration` in their manifests).
"""
import math
import numpy as np
import statsmodels.api as sm

K_DEFAULT = 5


def design(choice, reward, start, K=K_DEFAULT):
    """Design matrix (n x 2K: K reward x choice-sign lags, then K choice-sign lags) and a
    mask of trials usable for fitting (at least K previous trials in the same session)."""
    c = np.asarray(choice, float); s = 2 * c - 1; rs = np.asarray(reward, float) * s
    start = np.asarray(start, bool); n = len(c)
    sess = np.cumsum(start)
    pos = np.arange(n) - np.maximum.accumulate(np.where(start, np.arange(n), 0))
    X = np.zeros((n, 2 * K))
    for k in range(1, K + 1):
        ok = pos >= k
        X[k:, k - 1] = rs[:-k]; X[k:, K + k - 1] = s[:-k]
        X[~ok, k - 1] = 0.0; X[~ok, K + k - 1] = 0.0
    return X, pos >= K


def fit(choice, reward, start, K=K_DEFAULT):
    """Maximum-likelihood fit; returns theta = [b0, b_1..b_K, w_1..w_K]."""
    X, m = design(choice, reward, start, K)
    y = np.asarray(choice, float)
    res = sm.Logit(y[m], sm.add_constant(X[m], has_constant="add")).fit(disp=0, maxiter=500)
    return np.asarray(res.params, float)


def simulate(theta, hp_is_right, start, p_high, rng, K=K_DEFAULT):
    """Run the frozen agent on a real schedule (side with the higher reward probability on
    every trial, session starts). Reward probability p_high on the high side, 1 - p_high
    on the other. History resets at every session start. Returns (choice, reward)."""
    b0 = float(theta[0]); b = [float(v) for v in theta[1:1 + K]]; w = [float(v) for v in theta[1 + K:1 + 2 * K]]
    hp = np.asarray(hp_is_right, bool).tolist(); st = np.asarray(start, bool).tolist(); n = len(hp)
    u1, u2 = rng.random(n).tolist(), rng.random(n).tolist()
    ch = [0] * n; rw = [0] * n
    hrs = [0.0] * K; hs = [0.0] * K
    for t in range(n):
        if st[t]:
            hrs = [0.0] * K; hs = [0.0] * K
        z = b0
        for k in range(K):
            z += b[k] * hrs[k] + w[k] * hs[k]
        z = 50.0 if z > 50.0 else (-50.0 if z < -50.0 else z)
        c = 1 if u1[t] < 1.0 / (1.0 + math.exp(-z)) else 0
        r = 1 if u2[t] < (p_high if (c == 1) == hp[t] else 1.0 - p_high) else 0
        s = 2 * c - 1
        hrs = [r * s] + hrs[:-1]; hs = [float(s)] + hs[:-1]
        ch[t], rw[t] = c, r
    return np.array(ch, int), np.array(rw, int)
