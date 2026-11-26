"""Block-transition classification: cued vs. uncued reversals (Fig 2).

Fig 2-specific (the 2-ABT task in Fig 3 has no cued/uncued distinction --
its blocks are all a single probabilistic-reversal type).

Corrected 26 Nov 2026 (definition audit). The version ported from
_source_archive/by_figure/Fig2/05_Fig2_Reversal_v2.ipynb had two errors that
were in the submitted analysis:
  1. It treated the `Block` column as a block index. `Block` is a condition
     label that repeats within a session (1,2,3,4,1,2,3,4...), so taking the
     sorted unique labels found at most 3 transitions per session and merged
     every block that shared a label. The true block index is `BlockCount`
     (it increments exactly when the label changes between consecutive
     trials).
  2. It called a transition CUED when the set of locations the animal CHOSE
     changed. The task defines a cued transition by the stimuli moving, so the
     rule is now whether the pair of TARGET locations changed.
Shaping blocks (target location not recorded, 'LOCATION_NEEDED') are not
blocks of the task; transitions into or out of them are skipped.
"""

import pandas as pd

MISSING_LOCATION = "LOCATION_NEEDED"


def mark_vdt_exclusions(df):
    """Adds boolean columns used to exclude non-task trials in Fig 2:
      - `shaping`: trials of shaping blocks (no target location recorded, in a
        session whose name says 'with Shaping'); all no-response trials are
        among them.
      - `no_location_session`: every trial of a session that has no target
        location recorded at all outside shaping (one session, Fiona 22 Feb
        2024), whose cued/uncued structure cannot be recovered.
    """
    d = df.copy()
    missing = d["Target1_location"].eq(MISSING_LOCATION) | d["Target2_location"].eq(MISSING_LOCATION)
    shaping_session = d["Session_ID"].str.contains("with Shaping", regex=False)
    d["shaping"] = missing & shaping_session
    d["no_location_session"] = d["Session_ID"].isin(d.loc[missing & ~shaping_session, "Session_ID"].unique())
    return d


def classify_transitions(df, block_col="BlockCount"):
    """For each session, classify each block-to-block transition (consecutive
    values of `block_col` in trial order) as CUED (the pair of target locations
    changed, i.e. the stimuli moved) or UNCUED (same target locations; only the
    rewarded stimulus flipped). Transitions into or out of a block with no
    recorded target location (shaping) are skipped.

    Returns one row per transition: session_id, from_block, to_block,
    transition_type ('CUED'/'UNCUED'), animal, date. `to_block` is a value of
    `block_col`, so downstream functions must be called with the same block_col.
    """
    all_transitions = []
    d = df.sort_values(["Session_ID", "Trial"])
    for session_id, session_df in d.groupby("Session_ID", sort=False):
        blocks = session_df.groupby(block_col, sort=False).agg(
            first_trial=("Trial", "min"),
            t1=("Target1_location", "first"),
            t2=("Target2_location", "first"),
        ).sort_values("first_trial")
        pairs = [frozenset((a, b)) for a, b in zip(blocks["t1"], blocks["t2"])]
        ids = blocks.index.tolist()
        for i in range(1, len(ids)):
            prev_pair, next_pair = pairs[i - 1], pairs[i]
            if MISSING_LOCATION in prev_pair or MISSING_LOCATION in next_pair:
                continue
            all_transitions.append({
                "session_id": session_id,
                "from_block": ids[i - 1],
                "to_block": ids[i],
                "transition_type": "UNCUED" if prev_pair == next_pair else "CUED",
                "animal": session_df["Animal_Name"].iloc[0],
                "date": session_df["Date"].iloc[0],
            })
    return pd.DataFrame(all_transitions)


def first_trial_after_cued(df, trans_df, block_col="BlockCount"):
    """Boolean Series (index of df): the first trial of each block entered by a
    CUED transition. On that trial the stimuli have moved, so the location chosen
    always differs from the previous trial's: a forced physical 'switch' that
    says nothing about win-stay / lose-switch."""
    cued = trans_df[trans_df["transition_type"] == "CUED"][["session_id", "to_block"]]
    keys = set(zip(cued["session_id"], cued["to_block"]))
    d = df.sort_values(["Session_ID", "Trial"])
    first = ~d.duplicated(["Session_ID", block_col])
    in_cued = pd.Series([(s, b) in keys for s, b in zip(d["Session_ID"], d[block_col])], index=d.index)
    return (first & in_cued).reindex(df.index)
