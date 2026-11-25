"""Directed vs random exploration (added 2026-11-13), after Gershman (2018, Cognition) and Gershman &
Tzovaras (2018, Cognition): choice is regressed on

    V      = posterior mean(right) - posterior mean(left)        (value)
    RU     = posterior sd(right) - posterior sd(left)            (relative uncertainty -> DIRECTED exploration)
    V x TU = V times the total uncertainty sqrt(var(right) + var(left)), TU centred within animal
             (a negative weight = value guides choice less when total uncertainty is high -> RANDOM
             exploration scaled by uncertainty; this is Gershman's V/TU term written as an interaction,
             which stays identifiable when TU varies little, where V and V/TU are nearly collinear)

plus an intercept and the previous choice (+1 right, -1 left, 0 on a session's first trial).
A positive RU weight means the animal favours the less certain option beyond its value (directed
exploration, an uncertainty bonus); a negative V x TU weight means choices become noisier when total
uncertainty is high (uncertainty-scaled random exploration). A lower V weight alone means value-blind,
uncertainty-independent randomness.

Beliefs: each option has a Beta(a, b) posterior, reset to Beta(1, 1) at every session start; before
every update both options' counts decay toward the prior, a <- 1 + lam (a - 1) (likewise b), so the
learner tracks reversals; the chosen option then adds its reward. `lam` is chosen per animal by
maximum likelihood of the full regression on all of its trials (grid), and the same `lam` is used for
that animal's frozen-agent data.

Per state: the regression is fitted within each previous-window K-means state (window ends on t-1,
so the choice on t cannot shape its own label), per animal, and compared with the same fit on the
animal's frozen history agent (no uncertainty term in its policy) run through the same pipeline.
"""
import numpy as np
import pandas as pd

REGRESSORS = ["intercept", "V", "RU", "V_x_TU", "prev_choice"]
LAMBDA_GRID = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99]


def beliefs(choice, reward, start, lam):
    """Posterior mean and variance of each option before every choice. Returns (mR, mL, vR, vL)."""
    n = len(choice)
    out = np.zeros((n, 4))
    aR = bR = aL = bL = 1.0
    for t in range(n):
        if start[t]:
            aR = bR = aL = bL = 1.0
        sR, sL = aR + bR, aL + bL
        out[t] = (aR / sR, aL / sL, aR * bR / (sR * sR * (sR + 1)), aL * bL / (sL * sL * (sL + 1)))
        aR, bR, aL, bL = 1 + lam * (aR - 1), 1 + lam * (bR - 1), 1 + lam * (aL - 1), 1 + lam * (bL - 1)
        if choice[t] == 1:
            aR += reward[t]; bR += 1 - reward[t]
        else:
            aL += reward[t]; bL += 1 - reward[t]
    return out[:, 0], out[:, 1], out[:, 2], out[:, 3]


def regressors(d, lam):
    """Regressor frame for one animal (sorted by Session_ID, Trial), aligned with d's index."""
    d = d.sort_values(["Session_ID", "Trial"])
    sess = d["Session_ID"].to_numpy(); start = np.r_[True, sess[1:] != sess[:-1]]
    c = d["Choice_Binary"].to_numpy(int); r = d["Outcome_Binary"].to_numpy(int)
    mR, mL, vR, vL = beliefs(c, r, start, lam)
    V = mR - mL; RU = np.sqrt(vR) - np.sqrt(vL); TU = np.sqrt(vR + vL)
    prev = np.r_[0.0, 2.0 * c[:-1] - 1]; prev[start] = 0.0
    return pd.DataFrame({"intercept": 1.0, "V": V, "RU": RU, "V_x_TU": V * (TU - TU.mean()), "prev_choice": prev,
                         "TU": TU, "y": c.astype(float)}, index=d.index)


def logit_fit(X, y, ridge=1e-4, max_iter=60):
    """Logistic regression by Newton-Raphson with a tiny ridge (identifiability). Returns (coef, loglik)."""
    b = np.zeros(X.shape[1])
    for _ in range(max_iter):
        z = np.clip(X @ b, -30, 30); p = 1 / (1 + np.exp(-z))
        g = X.T @ (y - p) - ridge * b
        H = X.T @ (X * (p * (1 - p))[:, None]) + ridge * np.eye(len(b))
        step = np.linalg.solve(H, g); b += step
        if np.max(np.abs(step)) < 1e-8:
            break
    z = np.clip(X @ b, -30, 30)
    return b, float((y * -np.logaddexp(0, -z) + (1 - y) * -np.logaddexp(0, z)).sum())


def choose_lambda(d_animal, grid=LAMBDA_GRID):
    """Forgetting factor maximising the regression likelihood on all of the animal's trials."""
    ll = {}
    for lam in grid:
        R = regressors(d_animal, lam)
        ll[lam] = logit_fit(R[REGRESSORS].to_numpy(), R["y"].to_numpy())[1]
    return max(ll, key=ll.get), ll


def coefficients_by_state(d, lam_by_animal, state_col="KMeans_State3_prev", states=("all trials", "Exploitation", "Exploration", "Bias"),
                          min_trials=200):
    """Per animal and state: regression coefficients (standardised regressors, so weights are comparable
    across states and species) and the number of trials. Exact ties (V == 0) are kept."""
    rows = []
    for a, g in d.groupby("Animal_Name", sort=True):
        R = regressors(g, lam_by_animal[a]).join(g[[state_col]])
        for st in states:
            x = R if st == "all trials" else R[R[state_col] == st]
            if len(x) < min_trials or x["y"].nunique() < 2:
                continue
            Z = x[REGRESSORS].to_numpy().copy()
            sd = Z[:, 1:].std(0); sd[sd == 0] = 1.0
            Z[:, 1:] = Z[:, 1:] / sd
            b, _ = logit_fit(Z, x["y"].to_numpy())
            rows.append({"Animal_Name": a, "state": st, "n_trials": int(len(x)), **{f"w_{k}": float(v) for k, v in zip(REGRESSORS, b)}})
    return pd.DataFrame(rows)


def agent_job(args):
    """(sim index, species data, model, config, seed, lam_by_animal) -> coefficient frame for one frozen-agent data set."""
    from . import species_data
    i, sp_data, model, config, seed, lam = args
    d = species_data.frozen_agent_dataset(sp_data, model, config, seed, i)
    out = coefficients_by_state(d, lam)
    out.insert(0, "sim", i)
    return out


# ---------------------------------------------------------------- rule-based (manuscript) states, added 2026-11-13 (RA13)
RULE_STATES = ("Exploit", "Directed Exploration", "Random Exploration")


def rule_states(d, config, prev_window=True):
    """The manuscript's 7-state labels (state_classifier.classify_state_v7, state_taxonomy.classify_updated
    thresholds), vectorised; Left/Right Bias are merged into "Bias". With prev_window=True the rolling
    features are rebuilt from the window ending on t-1 (state_taxonomy_v7.rebuild_rolling_features_
    excluding_current_trial), so the choice on t cannot shape its own label; False reproduces RA1's labels."""
    from . import state_classifier as sc, state_taxonomy_v7 as sx7
    st = config["state_taxonomy"]; c = st["classify_updated"]
    d = d.sort_values(["Animal_Name", "Session_ID", "Trial"]).reset_index(drop=True)
    f = sx7.rebuild_rolling_features_excluding_current_trial(d, st["rolling_window"]) if prev_window else d
    acc, dev, sw = f["Rolling_Accuracy"].round(6), f["Choice_Deviation"].round(6), f["Rolling_Switch_Rate"].round(6)
    lab = np.select([acc.isna() | dev.isna(), dev > c["bias_deviation_threshold"], acc < c["random_exploration_accuracy_threshold"],
                     (sw >= c["directed_exploration_switch_threshold"]) & (acc <= c["directed_exploration_accuracy_threshold"])],
                    ["Unknown", "Bias", "Random Exploration", "Directed Exploration"], "Exploit")
    adapt = sc.compute_adaptation_labels(d, st["adaptation_window"], st["adaptation_fast_accuracy_threshold"])
    lab = np.where(adapt.notna().to_numpy(), adapt.astype(object).to_numpy(), lab)
    return d.assign(**{"Rule_State_prev" if prev_window else "Rule_State": lab})


def agent_job_rules(args):
    """(sim index, species data, model, config, seed, lam_by_animal, min_trials) -> coefficients by rule-based
    state (same-window and previous-window labels) for one frozen-agent data set."""
    from . import species_data
    i, sp_data, model, config, seed, lam, min_trials = args
    d = species_data.frozen_agent_dataset(sp_data, model, config, seed, i)
    d = rule_states(rule_states(d, config, False), config, True)
    out = pd.concat([coefficients_by_state(d, lam, state_col=col, states=("all trials",) + RULE_STATES, min_trials=min_trials).assign(label=col)
                     for col in ["Rule_State_prev", "Rule_State"]], ignore_index=True)
    out.insert(0, "sim", i)
    return out
