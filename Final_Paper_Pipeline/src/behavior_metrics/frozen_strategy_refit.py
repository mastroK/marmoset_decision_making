"""RA16 (added 2026-11-24): does the Q-learning learning rate rise with reward predictability even for a
strategy that never changes?

Supplementary Figure S7 (SuppFig_RL_by_schedule.ipynb) fits the sticky Q-learning model (alpha, beta, kappa)
to each marmoset at 80/20, 90/10 and 100/0 and finds alpha rising with predictability (to its bound at
100/0). The frozen history strategy (history_agent.py), fitted at one schedule and replayed unchanged on the
others, reproduces the change in state occupancy (Fig 8, S7). To ask whether the alpha rise needs a change
of strategy, each animal's frozen strategy is simulated on that animal's own sessions at every schedule
(same block sides, block lengths and session breaks; rewards drawn from the schedule) and the simulated
choices are refitted with the paper's Q-learning fitter. If the refitted alpha rises as the animals' does,
the rise is produced by the schedule acting on an unchanged strategy, not by a change in the animal.
"""
import numpy as np
import pandas as pd

from . import history_agent as ha
from . import q_following_model as qf

PAR = ["alpha", "beta", "kappa"]


def simulate_history_refit(df_animal, theta, p_high, x0, bounds, n_starts, fit_seed, rng_seed):
    """Simulate the frozen history strategy `theta` on one animal's sessions at one schedule and refit the
    sticky Q-learning model to the simulated choices. Returns the refitted parameters and fit details."""
    g = df_animal.sort_values(["Session_ID", "Trial"]).reset_index(drop=True)
    sid = g["Session_ID"].to_numpy()
    start = np.r_[True, sid[1:] != sid[:-1]]
    hp = g["High_Prob_Is_Right"].to_numpy(bool)
    ch, rw = ha.simulate(theta, hp, start, p_high, np.random.default_rng(rng_seed))
    sim = pd.DataFrame({"Animal_Name": g["Animal_Name"].iloc[0], "Session_ID": sid, "Trial": g["Trial"].to_numpy(),
                        "Choice_Binary": ch, "Outcome_Binary": rw})
    r = qf.fit_sticky_qlearning(sim, x0, bounds, n_starts=n_starts, seed=fit_seed, reset_per_session=True).iloc[0]
    return {**{k: float(r[k]) for k in PAR}, "nll": float(r["nll"]), "n_trials": int(len(g)),
            "sim_p_high_choice": float(np.mean(ch == hp.astype(int))), "sim_reward_rate": float(rw.mean())}


def run(jobs, x0, bounds, n_starts, fit_seed, n_jobs=-1):
    """jobs: dicts with df, theta, p_high, rng_seed and identifying keys (copied to the output)."""
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=n_jobs)(delayed(simulate_history_refit)(j["df"], j["theta"], j["p_high"], x0, bounds,
                                                                  n_starts, fit_seed, j["rng_seed"]) for j in jobs)
    rows = []
    for j, r in zip(jobs, res):
        rows.append({**{k: v for k, v in j.items() if k not in ("df", "theta", "rng_seed")}, **r})
    return pd.DataFrame(rows)
