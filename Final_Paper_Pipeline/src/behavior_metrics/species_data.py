"""Shared loading for the cross-species reviewer analyses (RA10-RA12, added 2026-11-13).

Marmosets: the main 80-20 data set (Figs 6-7). Mice: Beron et al., 80-20 sessions (Fig 9 loader).
Both are labelled with the one K-means model fitted on marmoset 80-20 trials (canonical and
previous-window labels), and Q_right - Q_left is added from each animal's own choice-kernel
Q-learning fit (Fig9.json panel c; trial counts are checked against the fits). The frozen
choice-history agent (history_agent.py) is fitted per animal here, as in Figs 7-9.
"""
import json
import os

import numpy as np

from ..features import state_features
from ..io.load_snapshots import load_snapshot
from . import fig7_adaptation as f7
from . import fig8_kmeans as f8
from . import fig9_cross_species as f9
from . import kmeans_states as kms

SIM_COLS = ["Animal_Name", "Session_ID", "Trial", "BlockCount", "Block_Transition", "Trials_Since_Transition",
            "High_Prob_Is_Right", "Expected_PRight", "Choice_Binary", "Outcome_Binary", "High_Prob", "PhysicalSwitch"]
SPECIES = ["marmoset", "mouse_beron"]


def load_both_species(config, manifest_dir, cross_species_dir, beron_csv="celia_beron_bandit_data.csv",
                      mouse_condition="80-20", min_sessions=5):
    """Returns (model, data) with data[species] = {"raw": feature frame, "d": labelled frame with Q_diff,
    "params": {animal: [alpha, beta, kappa]}, "theta": {animal: history-agent coefficients}}."""
    st, kc = config["state_taxonomy"], config["kmeans_states"]
    W, AW, THR = st["rolling_window"], kc["adaptation_window"], kc["adaptation_fast_accuracy_threshold"]
    raw80 = load_snapshot(config, config["fig7"]["input_files"]["reversal_80_20_2abt"])
    marm = state_features.build_state_features_df(raw80, st["task_type"], st["prob_condition"], W)
    marm = marm.sort_values(["Animal_Name", "Session_ID", "Trial"]).reset_index(drop=True)
    model = kms.fit_kmeans_states(marm, kc["features"], k=kc["k"], seed=kc["seed"], n_init=kc["n_init"])

    c2p = {k: float(v) for k, v in config["fig9"]["condition_to_prob"].items()}
    feats, _ = f9.load_beron(os.path.join(cross_species_dir, beron_csv), c2p, ["70-30", "80-20", "90-10"], W, min_sessions)
    mouse = feats[mouse_condition].sort_values(["Animal_Name", "Session_ID", "Trial"]).reset_index(drop=True)

    fits = json.load(open(os.path.join(manifest_dir, "Fig9.json")))["panel_c_sticky_qlearning"]["fits"]
    data = {}
    for sp, df in [("marmoset", marm), ("mouse_beron", mouse)]:
        fs = [f for f in fits if f["fit_set"] == sp]
        params = {f["Animal_Name"]: [f["alpha"], f["beta"], f["kappa"]] for f in fs}
        n = df.groupby("Animal_Name").size().to_dict()
        assert all(n[f["Animal_Name"]] == f["n_trials"] for f in fs), (sp, n)
        theta = {}
        for a, g in df.groupby("Animal_Name", sort=True):
            th, status = f8.fit_history_checked(g)
            assert th is not None, (sp, a, status)
            theta[a] = th
        d = f7.add_qdiff_by_animal(df, params)
        d, _ = f7.label_trials(d, model, W, AW, THR)
        data[sp] = {"raw": df, "d": d, "params": params, "theta": theta}
    return model, data


def frozen_agent_dataset(sp_data, model, config, seed, sim_i):
    """One data set from the frozen history agent on the species' real sessions, labelled and with
    Q_diff from each animal's own model (fig7_adaptation.simulate_and_label)."""
    st, kc = config["state_taxonomy"], config["kmeans_states"]
    return f7.simulate_and_label(sp_data["raw"][SIM_COLS].copy(), sp_data["params"], model, st["rolling_window"],
                                 kc["adaptation_window"], kc["adaptation_fast_accuracy_threshold"], seed, sim_i,
                                 agent="history", theta_by_animal=sp_data["theta"])
