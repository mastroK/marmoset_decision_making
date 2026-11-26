"""Figure 9 and Supplementary Figure 5 (rebuilt 2026-11-04): marmosets and mice on
the same two-armed bandit, described with the paper's unsupervised K-means states.

Two groups:

* marmosets -- the main 80-20 data set of Figures 6-7 (and Figure 8's data set for
  80-20 vs 90-10);
* published mice (Beron et al. 2022; cross_species_comparison/celia_beron_bandit_data.csv).

In both tasks the high-probability side reverses independently of performance
(marmosets: every 20 trials; Beron et al.: with probability 0.02 per trial, giving
geometric block lengths). A lab mouse cohort (WCL) was considered and dropped
(author decision 2026-11-04): its blocks end on a performance criterion, so its block
structure is not comparable.

Nothing here changes how a state is defined. The mouse trials are mapped onto the
marmoset raw schema (`map_mouse_trials`) and passed through the SAME feature code
(`state_features.build_state_features_df`) and the SAME K-means model
(`kmeans_states.fit_kmeans_states` on the marmoset 80-20 data, `assign_states`
unchanged). Reversals, the post-reversal window, occupancy, win-stay/lose-switch,
the sticky Q-learning fit and the fixed-policy null are reused from
`fig8_kmeans`. What is new:

* the mouse-to-marmoset schema mapping and its checks;
* block-length tables and a vectorised reversal alignment that stops at block
  boundaries;
* Welch tests between groups on one value per animal;
* the task-versus-policy simulations of panel e: every animal's fitted model is
  run on its own sessions and on the other species' session structures (block
  lengths, high side, session breaks), the synthetic choices are labelled with the
  same K-means model, and the occupancy gap between species is split into the part
  that follows the block structure and the part that follows the policy.
"""

import numpy as np
import pandas as pd
from scipy import stats

from . import kmeans_states as kms
from . import fig8_kmeans as f8
from . import history_agent
from ..features import state_features

STATES_4 = kms.STATES_4                       # Exploitation, Exploration, Left Bias, Right Bias
STATES_3 = kms.STATES_3                       # Exploitation, Exploration, Bias


# =========================================================================== mouse data
def map_mouse_trials(df, mouse_col, session_col, trial_col, choice_col, reward_col, target_col,
                     condition_col, condition_to_prob, switch_col=None, keep=()):
    """Map a mouse trial table onto the raw marmoset columns that
    `state_features.build_state_features_df` reads, so the mouse features are built
    by exactly the same code as the model's training features.

    PhysicalChoice: choice 1 (right port) -> "TopRight", 0 -> "BottomLeft". Both
    `_code_choice` (Left/Right) and the vertical-session recoding (Top = 1) give the
    same 0/1 from these two strings, so a session in which a mouse only ever chose
    one port cannot be recoded wrongly. Outcome = reward. ProbReward = reward
    probability of the CHOSEN option (the schedule's high value if the chosen port
    is the block's high-probability port, otherwise 1 - high), which is what the
    marmoset files store and from which state_features recovers High_Prob and
    High_Prob_Is_Right. BlockCount: runs of a constant high-probability side within
    a session (a new block starts exactly when the side flips), so every block after
    a session's first is a reversal."""
    d = df.sort_values([mouse_col, session_col, trial_col]).reset_index(drop=True)
    p_high = d[condition_col].map(condition_to_prob).astype(float)
    choice = d[choice_col].astype(int)
    target = d[target_col].astype(int)
    out = pd.DataFrame({
        "Animal_Name": d[mouse_col].astype(str).to_numpy(),
        "Session_ID": d[session_col].astype(str).to_numpy(),
        "Trial": d[trial_col].astype(int).to_numpy(),
        "PhysicalChoice": np.where(choice == 1, "TopRight", "BottomLeft"),
        "Outcome": d[reward_col].astype(int).to_numpy(),
        "ProbReward": np.where(choice == target, p_high, 1.0 - p_high).round(6),
        "Task_Type": "Reversal",
        "prob_Condition": d[condition_col].astype(str).to_numpy(),
        "Target": target.to_numpy(),
        "Source_Switch": d[switch_col].astype(float).to_numpy() if switch_col else np.nan,
    })
    flip = out.groupby("Session_ID")["Target"].diff().fillna(0).ne(0)
    out["BlockCount"] = flip.groupby(out["Session_ID"]).cumsum().astype(int)
    for k in keep:
        out[k] = d[k].to_numpy()
    return out


def source_block_check(raw, session_col, trial_col, target_col, block_id):
    """Compare the file's own blocks (`block_id`: a Series aligned to `raw`) with
    blocks defined by side flips: blocks whose side is not constant, block
    boundaries without a side flip."""
    d = raw.assign(_b=block_id.values).sort_values([session_col, trial_col])
    g = d.groupby([session_col, "_b"], sort=False)[target_col]
    b = g.agg(["nunique", "first"]).reset_index()
    b["prev"] = b.groupby(session_col)["first"].shift(1)
    nb = b["prev"].notna()
    return {"n_source_blocks": int(len(b)),
            "n_source_blocks_with_side_change_inside": int((b["nunique"] > 1).sum()),
            "n_source_block_boundaries": int(nb.sum()),
            "n_source_block_boundaries_without_side_flip": int((b.loc[nb, "first"] == b.loc[nb, "prev"]).sum())}


def build_features(mapped, conditions, rolling_window):
    """`state_features.build_state_features_df` for every schedule of a mapped mouse
    table (one call per schedule, as for the marmoset data)."""
    return {c: state_features.build_state_features_df(mapped, "Reversal", c, rolling_window) for c in conditions}


def mapping_checks(feat):
    """Check the features built from a mapped table against the source columns it
    carries through (state_features keeps every input column): Choice_Binary =
    choice, High_Prob_Is_Right = block's high side (Target), High_Prob = (choice ==
    high side), Outcome_Binary = reward, PhysicalSwitch = the file's own switch
    column (session-first trials excluded: state_features sets them to 0)."""
    m = feat
    choice_src = (m["PhysicalChoice"] == "TopRight").astype(int)
    first = m.groupby("Session_ID").cumcount() == 0
    out = {"n_trials": int(len(m)),
           "choice_equal": float((m["Choice_Binary"] == choice_src).mean()),
           "high_side_equal": float((m["High_Prob_Is_Right"].astype(int) == m["Target"]).mean()),
           "high_prob_choice_equal": float((m["High_Prob"] == (choice_src == m["Target"]).astype(int)).mean()),
           "outcome_equal": float((m["Outcome_Binary"] == m["Outcome"]).mean()),
           "reward_prob_values": sorted(float(v) for v in m["ProbReward"].unique()),
           "expected_pright_values": sorted(float(v) for v in np.round(m["Expected_PRight"].unique(), 6))}
    if m["Source_Switch"].notna().any():
        ok = ~first & m["Source_Switch"].notna()
        out["switch_equal_excluding_session_first"] = float((m.loc[ok, "PhysicalSwitch"] == m.loc[ok, "Source_Switch"]).mean())
        out["n_session_first_trials_with_source_switch_1"] = int((first & (m["Source_Switch"] == 1)).sum())
    return out


# =========================================================================== loaders
def load_beron(csv_path, condition_to_prob, conditions, rolling_window, min_sessions):
    """Published mice: map, check the file's own blocks against side flips, build
    the features per schedule. Mouse x schedule cells with fewer than
    `min_sessions` sessions are dropped (reported). Returns (features by schedule,
    qc dict)."""
    raw = pd.read_csv(csv_path).sort_values(["Mouse", "Session", "Trial"]).reset_index(drop=True)
    n_sess = raw.groupby(["Mouse", "Condition"])["Session"].nunique()
    small = [(m, c) for (m, c), n in n_sess.items() if n < min_sessions]
    for m, c in small:
        raw = raw[~((raw["Mouse"] == m) & (raw["Condition"] == c))]
    src_blocks = raw.groupby("Session")["blockTrial"].transform(lambda x: (x.diff().fillna(1) <= 0).cumsum())
    qc = {"n_rows_file": int(len(raw)), "sessions_by_mouse_schedule": {f"{m}|{c}": int(n) for (m, c), n in n_sess.items()},
          "mouse_schedules_dropped_lt_min_sessions": [f"{m}|{c}" for m, c in small],
          "first_trial_in_file_by_session": {str(k): int(v) for k, v in raw.groupby("Session")["Trial"].min().value_counts().items()},
          "source_blocks_vs_side_flips": source_block_check(raw, "Session", "Trial", "Target", src_blocks),
          "reward_rate_by_schedule_and_high_side_choice": {
              f"{c}|chose_high={bool(h)}": float(v) for (c, h), v in
              raw.groupby(["Condition", raw["Decision"] == raw["Target"]])["Reward"].mean().items()}}
    mapped = map_mouse_trials(raw, "Mouse", "Session", "Trial", "Decision", "Reward", "Target", "Condition",
                              condition_to_prob, switch_col="Switch", keep=("blockLength",))
    feats = build_features(mapped, conditions, rolling_window)
    qc["mapping_checks"] = {c: mapping_checks(feats[c]) for c in conditions}
    return feats, qc


# =========================================================================== labelled data
def label_and_mark_reversals(df, model, post_window, signed_col="Signed_Deviation"):
    """K-means labels (unchanged model) + reversal columns (fig8_kmeans)."""
    d = kms.assign_states(df, model, signed_col=signed_col)
    return f8.add_reversal_columns(d, post_window)


def dataset_counts(df):
    rev, n_nonflip = f8.reversal_table(df)
    return {**f8.dataset_counts(df), "n_reversals": int(len(rev)), "n_block_increments_without_side_flip": n_nonflip}


def block_length_table(df):
    """One row per block: trials in the block, and whether it is the session's
    first or last block (both can be truncated: the first by trials removed at the
    start of mouse sessions, the last by the end of the session)."""
    b = (df.groupby(["Animal_Name", "Session_ID", "BlockCount"], sort=False)
         .agg(n_trials=("Trial", "size"), high_side_right=("High_Prob_Is_Right", "first")).reset_index())
    first = b.groupby("Session_ID")["BlockCount"].transform("min") == b["BlockCount"]
    last = b.groupby("Session_ID")["BlockCount"].transform("max") == b["BlockCount"]
    b["first_in_session"], b["last_in_session"] = first.to_numpy(), last.to_numpy()
    b["complete"] = ~b["first_in_session"] & ~b["last_in_session"]
    return b


def block_length_summary(b):
    c = b.loc[b["complete"], "n_trials"]
    if not len(c):
        return {"n_complete_blocks": 0}
    q = np.percentile(c, [25, 50, 75])
    return {"n_complete_blocks": int(len(c)), "median": float(q[1]), "iqr": [float(q[0]), float(q[2])],
            "mean": float(c.mean()), "min": int(c.min()), "max": int(c.max()),
            "p95": float(np.percentile(c, 95)), "n_blocks_all": int(len(b)),
            "median_blocks_per_session": float(b.groupby("Session_ID").size().median())}


def reversal_aligned(df, value_cols, pre, post):
    """Values at positions -pre..post around every reversal (0 = first trial of
    the new block). Negative positions are taken only from the block before the
    reversal and positive ones only from the new block, so a window never runs into
    a neighbouring reversal. Long format, one row per (reversal, position)."""
    d = df.sort_values(["Session_ID", "Trial"]).reset_index(drop=True)
    sess = d["Session_ID"].to_numpy()
    blk = d["BlockCount"].to_numpy()
    starts = np.flatnonzero(d["Is_Reversal_Block"].to_numpy() & (d["Trials_Since_Transition"].to_numpy() == 0))
    offs = np.arange(-pre, post + 1)
    idx = starts[:, None] + offs[None, :]
    inb = (idx >= 0) & (idx < len(d))
    idc = np.clip(idx, 0, len(d) - 1)
    same_s = sess[idc] == sess[starts][:, None]
    target_blk = np.where(offs[None, :] < 0, blk[starts - 1][:, None], blk[starts][:, None])
    ok = inb & same_s & (blk[idc] == target_blk)
    r, k = np.nonzero(ok)
    out = pd.DataFrame({"Animal_Name": d["Animal_Name"].to_numpy()[starts[r]],
                        "Session_ID": sess[starts[r]], "reversal": r, "position": offs[k]})
    for c in value_cols:
        out[c] = d[c].to_numpy(float)[idc[r, k]]
    return out


def aligned_summary(aligned, value_col):
    """Per-animal mean at each position, then mean, SEM and n across animals."""
    pa = aligned.groupby(["position", "Animal_Name"])[value_col].mean().reset_index()
    s = pa.groupby("position")[value_col].agg(
        mean="mean", sem=lambda x: x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan, n="count").reset_index()
    return pa, s


def performance_by_animal(df, late_from, late_to, trailing_n):
    """Per animal: late-block accuracy = P(high-probability choice) on trials
    `late_from`..`late_to` after a reversal (same trials-since-reversal in every
    group, whatever the block length); trailing-block accuracy = mean over complete
    reversal blocks (not a session's last) of P(high) on the block's last
    `trailing_n` trials (the paper's late-accuracy convention); overall P(high);
    switch rate = P(choice differs from previous trial), session-first trials
    excluded."""
    rows = []
    blk_last = df.groupby("Session_ID")["BlockCount"].transform("max") == df["BlockCount"]
    for a, g in df.groupby("Animal_Name"):
        late = g[g["Is_Reversal_Block"] & g["Trials_Since_Transition"].between(late_from, late_to)]
        gb = g[g["Is_Reversal_Block"] & ~blk_last.loc[g.index]]
        tr = gb.groupby(["Session_ID", "BlockCount"])["High_Prob"].apply(
            lambda x: x.iloc[-trailing_n:].mean() if len(x) >= trailing_n else np.nan)
        nf = g[g["Session_Index"] > 0]
        rows.append({"Animal_Name": a, "late_block_accuracy": float(late["High_Prob"].mean()),
                     "n_late_trials": int(len(late)),
                     "trailing_block_accuracy": float(tr.mean()), "n_blocks_trailing": int(tr.notna().sum()),
                     "p_high_all_trials": float(g["High_Prob"].mean()),
                     "switch_rate": float(nf["PhysicalSwitch"].mean()), "n_decisions": int(len(nf)),
                     "reward_rate": float(g["Outcome_Binary"].mean())})
    return pd.DataFrame(rows).set_index("Animal_Name")


def occupancy_wide(df, exclude_post_reversal):
    """Animals x states (4 states + Bias = Left + Right)."""
    long = f8.occupancy_by_animal(df, STATES_4, exclude_post_reversal)
    w = long.pivot(index="Animal_Name", columns="state", values="occupancy")[STATES_4]
    w["Bias"] = w["Left Bias"] + w["Right Bias"]
    w["n_trials"] = long.groupby("Animal_Name")["n_trials"].first()
    return w


def session_number(session_ids):
    """Beron et al. session IDs are '<mouse>_<n>'; n is taken as the session's place
    in that mouse's sequence (the file carries no dates)."""
    return pd.Series(session_ids).astype(str).str.rsplit("_", n=1).str[-1].astype(int).to_numpy()


def schedule_sequence(labelled_by_schedule, session_col="Session_ID"):
    """Per animal, the run-length sequence of schedules in session-number order:
    [{"schedule", "first_session", "last_session", "n_sessions"}, ...]."""
    s = pd.concat([d[["Animal_Name", session_col]].drop_duplicates().assign(schedule=c)
                   for c, d in labelled_by_schedule.items()], ignore_index=True)
    s["n"] = session_number(s[session_col])
    out = {}
    for a, g in s.sort_values(["Animal_Name", "n"]).groupby("Animal_Name"):
        runs = []
        for c, n in zip(g["schedule"], g["n"]):
            if runs and runs[-1]["schedule"] == c:
                runs[-1]["last_session"] = int(n); runs[-1]["n_sessions"] += 1
            else:
                runs.append({"schedule": c, "first_session": int(n), "last_session": int(n), "n_sessions": 1})
        out[a] = runs
    return out


def practice_from_repeated_schedule(labelled_by_schedule, repeated, exclude_post_reversal=True,
                                    session_col="Session_ID"):
    """Practice control for a cohort that ran one schedule twice (Beron et al.: 90-10
    at the start and again at the end). Each animal's sessions of `repeated` are split
    into 'early' (its first run of consecutive `repeated` sessions) and 'late' (its last
    run); any runs in between are not used. (In Beron et al. each mouse also has one
    80-20 session after its last 90-10 run, so 'after every other schedule' would be
    empty.)
    State occupancy (same labels and exclusions as `occupancy_wide`) is compared late
    minus early within animal (paired t). Same schedule, so the difference estimates the
    effect of practice over the intervening sessions without a simulated null.
    Also returns each animal's occupancy in every phase in session order."""
    seq = schedule_sequence(labelled_by_schedule, session_col)
    d = labelled_by_schedule[repeated].copy()
    d["_n"] = session_number(d[session_col])
    runs = {a: [r for r in s_ if r["schedule"] == repeated] for a, s_ in seq.items()}
    bad = [a for a, r in runs.items() if len(r) < 2]
    assert not bad, f"{repeated} is not repeated for {bad}"
    first = pd.Series({a: r[0]["last_session"] for a, r in runs.items()}, name="_first_end")
    last = pd.Series({a: r[-1]["first_session"] for a, r in runs.items()}, name="_last_start")
    d = d.join(first, on="Animal_Name").join(last, on="Animal_Name")
    d["_phase"] = np.where(d["_n"] <= d["_first_end"], "early",
                           np.where(d["_n"] >= d["_last_start"], "late", "middle"))
    phase_occ, n_sess = {}, {}
    for ph in ["early", "late"]:
        sub = d[d["_phase"] == ph]
        phase_occ[f"{repeated} {ph}"] = occupancy_wide(sub, exclude_post_reversal)
        n_sess[f"{repeated} {ph}"] = sub.groupby("Animal_Name")[session_col].nunique()
    for c, g in labelled_by_schedule.items():
        if c != repeated:
            phase_occ[c] = occupancy_wide(g, exclude_post_reversal)
            n_sess[c] = g.groupby("Animal_Name")[session_col].nunique()
    states = STATES_4 + ["Bias"]
    early, late = phase_occ[f"{repeated} early"], phase_occ[f"{repeated} late"]
    tests = {s: paired(early[s], late[s]) for s in states}
    holm_into({s: tests[s] for s in ["Exploitation", "Exploration", "Bias"]})
    return {
        "design": (f"each animal's {repeated} sessions split into early (its first run of {repeated} sessions) and "
                   f"late (its last run); late minus early occupancy within animal, paired t (Holm across "
                   f"Exploitation, Exploration and Bias); same schedule, so no simulated null is needed"),
        "assumption": "session order is the session number in the source Session ID (the file has no dates)",
        "exclude_post_reversal": bool(exclude_post_reversal),
        "schedule_sequence_by_animal": seq,
        "n_sessions_by_phase": {ph: {a: int(v) for a, v in s_.items()} for ph, s_ in n_sess.items()},
        "n_middle_sessions_unused": int(d.loc[d["_phase"] == "middle", session_col].nunique()),
        "occupancy_by_phase": {ph: {s: {a: float(v) for a, v in w[s].items()} for s in states}
                               for ph, w in phase_occ.items()},
        "group_mean_by_phase": {ph: {s: float(w[s].mean()) for s in states} for ph, w in phase_occ.items()},
        "late_minus_early": tests,
    }


# =========================================================================== statistics
def welch(a, b):
    """Welch t-test (unequal variances) on two samples of animal values, with the
    Welch-Satterthwaite df; Mann-Whitney U as a rank-based check."""
    a = np.asarray(pd.Series(a).dropna(), float)
    b = np.asarray(pd.Series(b).dropna(), float)
    na, nb = len(a), len(b)
    res = {"n_a": na, "n_b": nb, "mean_a": float(a.mean()) if na else None, "mean_b": float(b.mean()) if nb else None,
           "sem_a": float(a.std(ddof=1) / np.sqrt(na)) if na > 1 else None,
           "sem_b": float(b.std(ddof=1) / np.sqrt(nb)) if nb > 1 else None,
           "diff_a_minus_b": float(a.mean() - b.mean()) if na and nb else None}
    if na < 2 or nb < 2:
        return {**res, "t": None, "df": None, "p": None}
    va, vb = a.var(ddof=1) / na, b.var(ddof=1) / nb
    if va + vb == 0:
        return {**res, "t": None, "df": None, "p": None}
    t, p = stats.ttest_ind(a, b, equal_var=False)
    dof = (va + vb) ** 2 / (va ** 2 / (na - 1) + vb ** 2 / (nb - 1))
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    u, pu = stats.mannwhitneyu(a, b, alternative="two-sided")
    return {**res, "t": float(t), "df": float(dof), "p": float(p),
            "cohens_d": float((a.mean() - b.mean()) / sp) if sp > 0 else None,
            "mannwhitney_U": float(u), "mannwhitney_p": float(pu)}


def paired(a, b):
    """Paired t-test b - a on animals present in both."""
    d = pd.concat([pd.Series(a, name="a"), pd.Series(b, name="b")], axis=1).dropna()
    n = len(d)
    diff = d["b"] - d["a"]
    res = {"n": n, "mean_a": float(d["a"].mean()) if n else None, "mean_b": float(d["b"].mean()) if n else None,
           "mean_diff_b_minus_a": float(diff.mean()) if n else None,
           "sem_diff": float(diff.std(ddof=1) / np.sqrt(n)) if n > 1 else None,
           "n_increase": int((diff > 0).sum())}
    if n < 2 or diff.std(ddof=1) == 0:
        return {**res, "t": None, "df": None, "p": None}
    t, p = stats.ttest_rel(d["b"], d["a"])
    return {**res, "t": float(t), "df": int(n - 1), "p": float(p)}


def holm_into(results, key="p", out="p_holm"):
    """Holm-adjust the `key` p-values of a dict of result dicts (in place)."""
    names = [k for k, v in results.items() if v.get(key) is not None]
    if names:
        for k, ph in zip(names, f8.holm([results[k][key] for k in names])):
            results[k][out] = float(ph)
    return results


def compare_groups(values_by_group, ref, others, holm_family=None):
    """Welch tests `ref` vs each of `others` for one measure. values_by_group:
    {group: Series(animal -> value)}."""
    return {g: welch(values_by_group[ref], values_by_group[g]) for g in others}


# =========================================================================== simulations
def structure_arrays(df):
    """Session structure for simulation: session starts, high side per trial and
    the post-reversal flag, in (Session_ID, Trial) order."""
    d = df.sort_values(["Session_ID", "Trial"])
    sess = d["Session_ID"].to_numpy()
    return {"start": np.r_[True, sess[1:] != sess[:-1]], "hp": d["High_Prob_Is_Right"].to_numpy(bool),
            "post": d["Post_Reversal"].to_numpy(bool), "n_trials": int(len(d)), "n_sessions": int(len(np.unique(sess)))}


def _sim_job(job, model, window, n_sims):
    """Run one fitted policy on one session structure `n_sims` times; occupancy
    (post-reversal window excluded and all trials), switch rate and P(high)."""
    st, p = job["structure"], job["params"]
    rows = []
    for sim in range(n_sims):
        rng = np.random.default_rng(list(job["seed_key"]) + [sim])
        if job.get("agent", "sticky") == "history":
            ch, rw = history_agent.simulate(p["theta"], st["hp"], st["start"], job["p_high"], rng)
        else:
            ch, rw = f8.simulate_sticky_on_schedule(p["alpha"], p["beta"], p["kappa"], st["hp"], st["start"],
                                                    job["p_high"], rng)
        f = f8.features_from_choices(ch, rw, st["start"], st["hp"], job["p_high"], window)
        lab = kms.assign_states(f, model)
        s4 = lab["KMeans_State"].to_numpy(object)
        ok = pd.notna(s4)
        row = {k: job[k] for k in ("policy_group", "Animal_Name", "task_group", "task_source")}
        row["sim"] = sim
        for tag, m in (("excl", ok & ~st["post"]), ("all", ok)):
            tot = m.sum()
            for s in STATES_4:
                row[f"occ_{tag}|{s}"] = float(np.sum(m & (s4 == s)) / tot) if tot else np.nan
            row[f"occ_{tag}|Bias"] = row[f"occ_{tag}|Left Bias"] + row[f"occ_{tag}|Right Bias"]
        sw = np.r_[0, (ch[1:] != ch[:-1]).astype(int)]
        nf = ~st["start"]
        row["switch_rate"] = float(sw[nf].mean())
        row["p_high"] = float(np.mean(ch == st["hp"].astype(int)))
        rows.append(row)
    return rows


def run_simulations(jobs, model, window, n_sims, n_jobs=-1):
    """jobs: dicts with policy_group, Animal_Name, params {alpha, beta, kappa},
    task_group, task_source, structure (structure_arrays), p_high, seed_key (tuple
    of ints), and optionally agent ("sticky", default, params {alpha, beta, kappa}; or
    "history", params {"theta"}: history_agent.simulate). One row per (job, simulation)."""
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=n_jobs)(delayed(_sim_job)(j, model, window, n_sims) for j in jobs)
    return pd.DataFrame([r for rows in res for r in rows])


def sim_animal_means(sims, metric_cols):
    """Mean over simulations per (policy_group, animal, task_group)."""
    return sims.groupby(["policy_group", "Animal_Name", "task_group", "task_source"])[metric_cols].mean().reset_index()


def decomposition(real_by_group, sim_means, ref, other, states, col_fmt="occ_excl|{}"):
    """2 x 2 (policy x task structure) decomposition of the occupancy gap between
    group `ref` (marmoset) and `other` (one mouse group).

    Cells (means over animals of each animal's mean over simulations):
      RR = ref policies on their own sessions, RO = ref policies on `other` sessions,
      OR = other policies on ref sessions,  OO = other policies on their own sessions.
    Simulated gap = RR - OO. Task (block-structure) effect = mean of (RR - RO) and
    (OR - OO): the change produced by swapping only the session structure, averaged
    over the two policies. Policy effect = mean of (RR - OR) and (RO - OO): the change
    produced by swapping only the policy, averaged over the two structures. Task +
    policy = simulated gap exactly (two-way Shapley split). Tests: task effect for a
    given policy set = paired t over those animals (same animal, two structures);
    policy effect on a given structure = Welch t over animals of the two groups.
    """
    out = {}
    sm = sim_means
    for s in states:
        col = col_fmt.format(s)
        cell = lambda pg, tg: sm[(sm["policy_group"] == pg) & (sm["task_group"] == tg)].set_index("Animal_Name")[col]
        RR, RO, OR_, OO = cell(ref, ref), cell(ref, other), cell(other, ref), cell(other, other)
        real_r, real_o = real_by_group[ref][s], real_by_group[other][s]
        task_ref_policy = paired(RR, RO)          # RO - RR
        task_other_policy = paired(OR_, OO)       # OO - OR
        pol_ref_task = welch(RR, OR_)             # RR - OR
        pol_other_task = welch(RO, OO)            # RO - OO
        sim_gap = RR.mean() - OO.mean()
        task = 0.5 * ((RR.mean() - RO.mean()) + (OR_.mean() - OO.mean()))
        pol = 0.5 * ((RR.mean() - OR_.mean()) + (RO.mean() - OO.mean()))
        out[s] = {
            "real_ref": float(real_r.mean()), "real_other": float(real_o.mean()),
            "real_gap_ref_minus_other": float(real_r.mean() - real_o.mean()),
            "real_gap_welch": welch(real_r, real_o),
            "cells": {"ref_policy_ref_task": float(RR.mean()), "ref_policy_other_task": float(RO.mean()),
                      "other_policy_ref_task": float(OR_.mean()), "other_policy_other_task": float(OO.mean())},
            "cells_sem": {k: float(v.std(ddof=1) / np.sqrt(len(v))) for k, v in
                          (("ref_policy_ref_task", RR), ("ref_policy_other_task", RO),
                           ("other_policy_ref_task", OR_), ("other_policy_other_task", OO))},
            "simulated_gap_ref_minus_other": float(sim_gap),
            "task_effect": float(task), "policy_effect": float(pol),
            "fraction_task": float(task / sim_gap) if abs(sim_gap) > 1e-9 else None,
            "fraction_policy": float(pol / sim_gap) if abs(sim_gap) > 1e-9 else None,
            "task_effect_ref_policies_RR_minus_RO": float(RR.mean() - RO.mean()),
            "task_effect_other_policies_OR_minus_OO": float(OR_.mean() - OO.mean()),
            "policy_effect_on_ref_task_RR_minus_OR": float(RR.mean() - OR_.mean()),
            "policy_effect_on_other_task_RO_minus_OO": float(RO.mean() - OO.mean()),
            "test_task_ref_policies_paired": task_ref_policy,
            "test_task_other_policies_paired": task_other_policy,
            "test_policy_on_ref_task_welch": pol_ref_task,
            "test_policy_on_other_task_welch": pol_other_task,
            "_cells_by_animal": {"RR": RR, "RO": RO, "OR": OR_, "OO": OO},
        }
    return out


def most_predictable_unpinned_fit(fits, schedules_most_to_least, bounds, tol=1e-3):
    """Fixed policy for the predictability null: for each animal, the sticky
    Q-learning fit at its most predictable schedule whose parameters are all inside
    the bounds (`q_following_model.flag_boundary_pinned_fits`). `fits` has columns
    condition, Animal_Name, alpha, beta, kappa. Returns ({animal: params},
    {animal: {schedule, skipped_pinned}})."""
    from .q_following_model import flag_boundary_pinned_fits
    fl = flag_boundary_pinned_fits(fits.rename(columns={"Animal_Name": "animal"}), bounds, tol=tol)
    params, source = {}, {}
    for a, g in fl.groupby("animal"):
        skipped = []
        for c in schedules_most_to_least:
            r = g[g["condition"] == c]
            if not len(r):
                continue
            r = r.iloc[0]
            if r["any_boundary_pinned"]:
                skipped.append({"schedule": c, **{p: bool(r[f"{p}_boundary_pinned"]) for p in ("alpha", "beta", "kappa")},
                                **{f"{p}_value": float(r[p]) for p in ("alpha", "beta", "kappa")}})
                continue
            params[a] = {p: float(r[p]) for p in ("alpha", "beta", "kappa")}
            source[a] = {"schedule": c, "skipped_pinned": skipped}
            break
    return params, source


# =========================================================================== Supp Fig 5
def kmeans_agreement(df, model_ref, model_other):
    """Labels from two K-means models on the same trials (3-state labels): adjusted
    Rand index, % trials with the same label, and the contingency table."""
    from sklearn.metrics import adjusted_rand_score
    a = kms.assign_states(df, model_ref)["KMeans_State3"]
    b = kms.assign_states(df, model_other)["KMeans_State3"]
    ok = a.notna() & b.notna()
    tab = pd.crosstab(a[ok], b[ok]).reindex(index=STATES_3, columns=STATES_3, fill_value=0)
    return {"n_trials": int(ok.sum()), "ari": float(adjusted_rand_score(a[ok], b[ok])),
            "pct_same_label": float(100 * (a[ok] == b[ok]).mean()),
            "contingency_rows_marmoset_model_cols_mouse_model": {r: {c: int(tab.loc[r, c]) for c in STATES_3}
                                                                 for r in STATES_3}}


def centroid_profiles_raw(model):
    """Cluster centroids back on the raw feature scale, keyed by state name."""
    C = np.asarray(model["centroids_standardised"]) * np.asarray(model["scaler_scale"]) + np.asarray(model["scaler_mean"])
    return {model["cluster_names"][i]: {f: float(C[i, j]) for j, f in enumerate(model["features"])}
            for i in range(len(C))}


# --------------------------------------------------------------------------- Supp Fig 5d: labelling schemes
def fit_per_animal_models(df, features, k, seed, n_init):
    """One K-means model per animal, fitted on that animal's trials of `df` alone
    (standardised on them), same features, k, seed, n_init and naming rule as the
    shared model."""
    return {a: kms.fit_kmeans_states(g, features, k=k, seed=seed, n_init=n_init) for a, g in df.groupby("Animal_Name")}


def scheme_occupancy(dfs_by_condition, conditions, model_for, post_window,
                     states=("Exploitation", "Exploration", "Bias", "Left Bias", "Right Bias")):
    """Occupancy per animal and schedule (post-reversal window excluded) when each
    animal's trials are labelled with `model_for(animal)`. Long format: one row per
    (animal, schedule)."""
    rows = []
    for c in conditions:
        for a, g in dfs_by_condition[c].groupby("Animal_Name"):
            w = occupancy_wide(label_and_mark_reversals(g, model_for(a), post_window), True).iloc[0]
            rows.append({"Animal_Name": a, "condition": c, **{s: float(w[s]) for s in states},
                         "n_trials": int(w["n_trials"])})
    return pd.DataFrame(rows)



def strategy_effect_reverses(d):
    """Figure 7d rule (26 Nov 2026): a state's task/strategy split is not
    interpreted when the strategy effect changes sign between the two session
    sets, i.e. when the two lines of the panel cross: (marmoset strategies -
    mouse strategies) on marmoset sessions versus on mouse sessions. `d` is one
    decomposition entry (one mouse group, one state). Replaces Bias being
    marked as an interaction in both mouse groups regardless of the data."""
    a = d["policy_effect_on_ref_task_RR_minus_OR"]
    b = d["policy_effect_on_other_task_RO_minus_OO"]
    return bool(np.sign(a) != np.sign(b))
