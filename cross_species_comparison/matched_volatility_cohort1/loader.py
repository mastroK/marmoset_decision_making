"""Loader for the matched-volatility WCL cohort1 DREADD dataset (7 mice,
2-ABT, block lengths ~10-30 trials -- volatility-matched to the marmoset
task). Maps this cohort's own column names onto exactly the columns
`cross_species_comparison/run_pipeline.py`'s `add_rolling_features` /
`make_classify_state_updated_noAdapting` / `fit_sticky_model` expect, so
those functions run UNMODIFIED on this data -- the same convention
`run_pipeline_marmoset.py` already uses for the marmoset side. Does not
import or modify run_pipeline.py itself; this is a sibling loader.

Field mapping (verified directly against the raw file, not assumed):
    Beron-schema field   <- this cohort's column         verification
    ------------------------------------------------------------------
    Mouse                <- Mouse ID                      (direct)
    Session              <- Session ID                    (direct; date is
                                                            embedded MMDDYY --
                                                            never sort this
                                                            as a plain string)
    Trial                <- Trial                         session-cumulative,
                                                            starts at 2 (trial
                                                            1 dropped upstream)
    Choice_Binary        <- Decision                      (direct, 0/1)
    Outcome_Binary        <- Reward                        current trial's own
                                                            outcome -- verified
                                                            "1_Reward" is this
                                                            same column lagged
                                                            by 1, not a dup
    PhysicalSwitch        <- Switch                        verified: Switch ==
                                                            (Decision !=
                                                            Decision.shift(1)),
                                                            100% match
    High_Prob_Is_Right    <- Target                        verified block-
                                                            constant in 4013/
                                                            4017 blocks (99.9%)
    High_Prob (derived)   <- Decision == Target
    block_id              <- Block ID                      given natively here
                                                            (Beron's loader has
                                                            to derive this from
                                                            blockTrial resets;
                                                            this cohort doesn't
                                                            need that)
    blockLength            <- Current Block Length
    (not mapped -- unused by the classifier/model: 1_Port, 1_Reward, 0_ITI,
    0_trialDuration, 1_ITI, 1_trialDuration, session_pos, laser_stim (only 2
    sessions total), "Higher p port" (verified equal to neither Decision nor
    Target, ~50% overlap with each -- not used downstream).)

Per the user's 2026-09-22 decision: DCZ and saline sessions, and both
experimental rounds (90-10 -> 80-20 run twice per mouse, not once -- see
this directory's README/Step-0 notes), are POOLED, not split or
filtered. `treatment` (DCZ/saline) is still carried through as a label
on every row so it CAN be inspected later, just not filtered on now.

Virus/group column: not present in the raw file. Inferred from the
sibling `cohort1&2_ctrl_treatment.csv` (in the same source directory),
which lists control-virus mice by ID across cohorts 1+2: WCL2/WCL4/WCL5/
WCL6 appear there. By elimination within this cohort's 7 mice, WCL1/
WCL3/WCL7 are inferred to be the active-DREADD group. This is an
INFERENCE, not a confirmed label -- flagged as such in every output that
carries `virus_group`.
"""

import pandas as pd

DATA_PATH = "/Volumes/Neurobio/MICROSCOPE/Kevin/3-Experiments/2-Behavior/3-nosepoke_WL/2-Output/dreadd_1_cohort1.csv"

CONTROL_MICE = {"WCL2", "WCL4", "WCL5", "WCL6"}  # from cohort1&2_ctrl_treatment.csv; see docstring
ALL_MICE = {"WCL1", "WCL2", "WCL3", "WCL4", "WCL5", "WCL6", "WCL7"}


def load_and_prepare():
    df = pd.read_csv(DATA_PATH)
    df = df.sort_values(["Mouse ID", "Session ID", "Trial"]).reset_index(drop=True)

    df["Mouse"] = df["Mouse ID"]
    df["Session"] = df["Session ID"]
    df["Choice_Binary"] = df["Decision"].astype(float)
    df["Outcome_Binary"] = df["Reward"].astype(float)
    df["PhysicalSwitch"] = df["Switch"].astype(float)
    df["High_Prob_Is_Right"] = df["Target"].astype(float)
    df["High_Prob"] = (df["Decision"] == df["Target"]).astype(float)
    df["block_id"] = df["Block ID"]
    df["blockLength"] = df["Current Block Length"]

    df["virus_group_inferred"] = df["Mouse"].map(
        lambda m: "control" if m in CONTROL_MICE else "active_dreadd_inferred"
    )

    return df
