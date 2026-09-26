"""Synthetic-data identifiability study: can the 2ABT state pipeline tell
"strategy fixed, environment changed" apart from "strategy changed by
introducing a side bias"? Built for the mouse (new 80-20-trained cohort to
be switched to 90-10) and then generalized over a SpeciesSpec so the same
machinery runs the MARMOSET null in the H1 direction (90-10 -> 80-20).

Motivation: analyses/RA6_9010_vs_8020 found mice reallocate into spatial
Bias when uncertainty rises (90-10 -> 80-20, Bias_Total +0.031, 6/6 mice)
while marmosets reallocate into exploration. Before either half of that
contrast can be read as a STRATEGY change, each species' pipeline must pass:
  (1) NULL: an agent whose strategy is held FIXED while only the reward
      schedule changes should produce NO change in either the refitted
      logistic-regression parameters or the state-classifier occupancy.
      Whatever change is reported anyway is an environment-only artifact.
  (2) IDENTIFIABILITY: an agent that genuinely adds a side bias at the
      switch should be distinguishable from (1); the smallest such bias is
      the minimum detectable effect.

GENERATIVE AGENT = FIT MODEL: Beron-style history logistic regression
(Beron et al. 2022, PNAS, fit to the mouse dataset):
    logit P(right_t) = bias + sum_{k=1..K} [ b_k * r_{t-k} c_{t-k} + c_k * c_{t-k} ]
with c in {-1,+1} (right = +1), r in {0,1}, K = K_LAGS.

Everything here IMPORTS (never modifies) cross_species_comparison/
run_pipeline.py (mouse loader, rolling features, the noAdapting 5-state
classifier, the "marmoset" threshold set), run_pipeline_marmoset.py (the
marmoset loader/rolling features, which drop cued-transition sessions) and
analyses/RA6_9010_vs_8020/lib.py (occupancy_by_id_condition, paired_step).
Each species' features are built by ITS OWN loader's add_rolling_features,
exactly as the H1 analysis did -- including the species difference that the
marmoset pipeline's Rolling_Accuracy is a rolling REWARD rate
(Outcome_Binary) while the mouse pipeline's is P(chose high-prob side).
"""

import os
import sys
import importlib.util
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.api as sm

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
CROSS_SPECIES_DIR = os.path.join(REPO_ROOT, "cross_species_comparison")
RA6_DIR = os.path.join(REPO_ROOT, "analyses", "RA6_9010_vs_8020")

if CROSS_SPECIES_DIR not in sys.path:
    sys.path.insert(0, CROSS_SPECIES_DIR)
import run_pipeline as rp  # noqa: E402
import run_pipeline_marmoset as rpm  # noqa: E402

# RA6_9010_vs_8020's module is also named lib.py -- load it under an alias
# via importlib rather than by name, so it cannot collide with this module.
_spec = importlib.util.spec_from_file_location("ra6_lib", os.path.join(RA6_DIR, "lib.py"))
ra6_lib = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ra6_lib)

MOUSE_IDS = list(ra6_lib.MOUSE_IDS)
MARMOSET_IDS = list(ra6_lib.MARMOSET_ANIMALS)
STATES_5 = list(ra6_lib.STATES_5)
BIAS_STATES = list(ra6_lib.BIAS_STATES)
STATE_COLS = STATES_5 + ["Bias_Total"]

K_LAGS = 5
BURN_IN = 10           # mouse: real sessions are pre-trimmed to start at Trial 11 (verified 525/525)
BASE_SEED = 42
THRESHOLD_SET = "marmoset"   # headline set in analyses/RA6_9010_vs_8020 (marmoset cutoffs applied unchanged to mice)
CONDITIONS = ("80-20", "90-10")   # mouse study default: baseline -> switched, the new cohort's direction
COND_PROBS = {"80-20": (0.8, 0.2), "90-10": (0.9, 0.1), "70-30": (0.7, 0.3), "100-0": (1.0, 0.0)}
DELTA_GRID = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5]
N_SEEDS = 200
ALPHA = 0.05
POWER_TARGET = 0.8

FEATURE_NAMES = [f"rc_lag{k}" for k in range(1, K_LAGS + 1)] + [f"c_lag{k}" for k in range(1, K_LAGS + 1)]
PARAM_NAMES = ["bias"] + FEATURE_NAMES


# ---------------------------------------------------------------------------
# Species specs
# ---------------------------------------------------------------------------

@dataclass
class SpeciesSpec:
    name: str
    id_col: str
    session_col: str
    cond_col: str
    ids: list
    load: object                 # callable -> prepared trial df, all conditions
    add_rolling_features: object  # callable(df) -> df, that species' own feature builder
    burn_in: int
    struct_cols: list
    trial_col: str = "Trial"


def _load_mouse():
    return rp.load_and_prepare()


def _load_marmoset():
    d = rpm.load_and_prepare()   # drops cued-transition sessions; Task_Type == Reversal
    return d[d["Animal_Name"].isin(MARMOSET_IDS)].copy()


MOUSE = SpeciesSpec(
    name="mouse", id_col="Mouse", session_col="Session", cond_col="Condition", ids=MOUSE_IDS,
    load=_load_mouse, add_rolling_features=rp.add_rolling_features, burn_in=BURN_IN,
    struct_cols=["Mouse", "Session", "Trial", "Condition", "blockTrial", "block_id",
                 "Trials_Since_Transition", "Target", "High_Prob_Is_Right"],
)
MARMOSET = SpeciesSpec(
    name="marmoset", id_col="Animal_Name", session_col="Session_ID", cond_col="prob_Condition", ids=MARMOSET_IDS,
    load=_load_marmoset, add_rolling_features=rpm.add_rolling_features, burn_in=0,   # sessions start at Trial 1
    struct_cols=["Animal_Name", "Session_ID", "Trial", "prob_Condition", "Date", "BlockCount", "Block_Transition",
                 "Trials_Since_Transition", "High_Prob_Is_Right", "Expected_PRight"],
)
SPECIES = {"mouse": MOUSE, "marmoset": MARMOSET}


# ---------------------------------------------------------------------------
# Real data
# ---------------------------------------------------------------------------

def load_real(sp=MOUSE, conditions=CONDITIONS):
    """That species' own loader, restricted to `conditions`, sorted by
    id/session/trial."""
    df = sp.load()
    df = df[df[sp.cond_col].isin(conditions)].copy()
    return df.sort_values([sp.id_col, sp.session_col, sp.trial_col]).reset_index(drop=True)


def load_real_mouse(conditions=CONDITIONS):
    return load_real(MOUSE, conditions)


# ---------------------------------------------------------------------------
# History logistic regression: design matrix + fit
# ---------------------------------------------------------------------------

def history_design(df, k_lags=K_LAGS, sp=MOUSE):
    """X (n, 2K) = [rc_lag1..K, c_lag1..K], y (n,) = right (0/1), valid (n,)
    = all K lags fall inside the same (id, session). `df` must be sorted by
    id/session/trial."""
    c = df["Choice_Binary"].to_numpy(dtype=float) * 2.0 - 1.0
    r = df["Outcome_Binary"].to_numpy(dtype=float)
    rc = r * c
    sess = pd.factorize(df[sp.id_col].astype(str) + "|" + df[sp.session_col].astype(str))[0]
    n = len(df)
    X = np.zeros((n, 2 * k_lags))
    valid = np.ones(n, dtype=bool)
    for k in range(1, k_lags + 1):
        ok = np.roll(sess, k) == sess
        ok[:k] = False
        valid &= ok
        X[:, k - 1] = np.roll(rc, k)
        X[:, k_lags + k - 1] = np.roll(c, k)
    y = df["Choice_Binary"].to_numpy(dtype=int)
    return X, y, valid


def fit_history_lr(df, k_lags=K_LAGS, sp=MOUSE):
    """Unpenalized MLE (statsmodels Logit) with per-parameter SE."""
    X, y, valid = history_design(df, k_lags, sp)
    Xc = sm.add_constant(X[valid], has_constant="add")
    res = sm.Logit(y[valid], Xc).fit(disp=0, maxiter=200)
    return dict(
        params=pd.Series(np.asarray(res.params), index=PARAM_NAMES),
        se=pd.Series(np.asarray(res.bse), index=PARAM_NAMES),
        n=int(valid.sum()), llf=float(res.llf), converged=bool(res.mle_retvals.get("converged", True)),
    )


def fit_theta_by_id_condition(df, sp=MOUSE):
    """Long table: one row per (id, condition, param) with value/se/n/converged."""
    rows = []
    for (ident, cond), g in df.groupby([sp.id_col, sp.cond_col], sort=True):
        fit = fit_history_lr(g.sort_values([sp.session_col, sp.trial_col]), sp=sp)
        for p in PARAM_NAMES:
            rows.append({sp.id_col: ident, sp.cond_col: cond, "param": p, "value": float(fit["params"][p]),
                         "se": float(fit["se"][p]), "n": fit["n"], "converged": fit["converged"]})
    return pd.DataFrame(rows)


def theta_wide(theta_long, sp=MOUSE):
    """(id, condition) x param wide frame of point estimates -- shaped so
    ra6_lib.paired_step can difference it exactly like an occupancy table."""
    return theta_long.pivot_table(index=[sp.id_col, sp.cond_col], columns="param", values="value").reset_index()


def theta_base_by_donor(theta_long, base_cond, sp=MOUSE):
    w = theta_wide(theta_long, sp)
    w = w[w[sp.cond_col] == base_cond].set_index(sp.id_col)
    return {i: w.loc[i, PARAM_NAMES] for i in sp.ids}


# ---------------------------------------------------------------------------
# Schedule bank: each real (id, condition) session's structural columns, with
# the per-trial reward schedule (High_Prob_Is_Right) preserved exactly
# ---------------------------------------------------------------------------

def _session_sort_key(s):
    tail = str(s).rsplit("_", 1)[-1]
    return (0, int(tail)) if tail.isdigit() else (1, str(s))


def build_schedule_bank(df_real, sp=MOUSE):
    """{(id, cond): [ {session, n, hpr(bool array), frame(DataFrame of
    sp.struct_cols)} ... ]}, sessions in a fixed order (reproducible
    common-random-number mapping)."""
    cols = [c for c in sp.struct_cols if c in df_real.columns]
    bank = {}
    for (ident, cond), g in df_real.groupby([sp.id_col, sp.cond_col], sort=True):
        entries = []
        for sess in sorted(g[sp.session_col].unique(), key=_session_sort_key):
            f = g[g[sp.session_col] == sess].sort_values(sp.trial_col)[cols].reset_index(drop=True)
            entries.append(dict(session=sess, n=len(f), hpr=f["High_Prob_Is_Right"].to_numpy().astype(bool), frame=f))
        bank[(ident, cond)] = entries
    return bank


# ---------------------------------------------------------------------------
# Generative history-LR agent, replayed on real schedules
# ---------------------------------------------------------------------------

def draw_uniforms(seed, id_idx, cond_idx, n_sessions, max_len):
    """Common random numbers keyed by (BASE_SEED, seed, id_idx, cond_idx) --
    identical across delta levels, so delta=0 reproduces the null
    bit-for-bit and the sweep is a paired comparison."""
    rng = np.random.default_rng(np.random.SeedSequence([BASE_SEED, seed, id_idx, cond_idx]))
    return rng.random((n_sessions, max_len)), rng.random((n_sessions, max_len))


def simulate_lr_agent_on_sessions(theta, sessions, high_prob, low_prob, u_choice, u_reward,
                                  bias_shift=0.0, k_lags=K_LAGS, burn_in=BURN_IN):
    """Vectorized across `sessions`, looped over within-session trial
    index. History is the AGENT's own simulated choices/rewards (ring
    buffers), never the real animal's. `burn_in` trials (if any) are
    simulated on each session's first-trial schedule value and discarded.
    Returns list of (choice01, reward01, switch01) per session."""
    theta = np.asarray(theta, dtype=float)
    bias = theta[0] + bias_shift
    b = theta[1:1 + k_lags]
    cw = theta[1 + k_lags:1 + 2 * k_lags]

    S = len(sessions)
    lengths = np.array([s["n"] for s in sessions])
    L = int(lengths.max()) + burn_in
    hpr = np.zeros((S, L), dtype=bool)
    for i, s in enumerate(sessions):
        hpr[i, :burn_in] = s["hpr"][0]
        hpr[i, burn_in:burn_in + s["n"]] = s["hpr"]
        hpr[i, burn_in + s["n"]:] = s["hpr"][-1]

    hist_rc = np.zeros((S, k_lags))
    hist_c = np.zeros((S, k_lags))
    choices = np.zeros((S, L), dtype=np.int8)
    rewards = np.zeros((S, L), dtype=np.int8)
    for t in range(L):
        z = bias + hist_rc @ b + hist_c @ cw
        p_right = 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))
        right = u_choice[:, t] < p_right
        c = np.where(right, 1.0, -1.0)
        r_prob = np.where(right == hpr[:, t], high_prob, low_prob)
        r = (u_reward[:, t] < r_prob).astype(float)
        choices[:, t] = right
        rewards[:, t] = r
        hist_rc[:, 1:] = hist_rc[:, :-1]
        hist_c[:, 1:] = hist_c[:, :-1]
        hist_rc[:, 0] = r * c
        hist_c[:, 0] = c

    out = []
    for i, s in enumerate(sessions):
        ch = choices[i, burn_in:burn_in + s["n"]].astype(float)
        rw = rewards[i, burn_in:burn_in + s["n"]].astype(float)
        first_prev = choices[i, burn_in - 1] if burn_in > 0 else ch[0]   # no burn-in: first trial is not a switch
        prev = np.concatenate([[first_prev], ch[:-1]]).astype(float)
        sw = (ch != prev).astype(float)
        out.append((ch, rw, sw))
    return out


def assemble_synthetic_frame(sessions, sims):
    """Structural columns copied from the real sessions; choice/outcome/
    switch/High_Prob overwritten from the simulation, in the column set
    each species' own add_rolling_features expects."""
    frames = []
    for s, (ch, rw, sw) in zip(sessions, sims):
        f = s["frame"].copy()
        f["Choice_Binary"] = ch
        f["Outcome_Binary"] = rw
        f["PhysicalSwitch"] = sw
        f["Decision"] = ch
        f["Reward"] = rw
        f["Switch"] = sw
        f["High_Prob"] = (f["Choice_Binary"] == f["High_Prob_Is_Right"].astype(float)).astype(float)
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Cohort: which synthetic animals, from which donors, with which sessions
# ---------------------------------------------------------------------------

@dataclass
class CohortSpec:
    n_mice: int | None = None          # None = one synthetic animal per donor
    n_sessions_80: int | None = None   # None = all of the donor's real sessions (base condition)
    n_sessions_90: int | None = None   # (switched condition)
    donor_map: list | None = None
    bias_direction: str = "baseline_sign"   # baseline_sign | right | left | random

    def is_default_structure(self, sp):
        return (self.n_mice is None or self.n_mice == len(sp.ids)) and self.n_sessions_80 is None \
            and self.n_sessions_90 is None and self.donor_map is None


def _pick_sessions(entries, n_wanted, rng, session_col=None):
    """Subsample a donor's sessions. When more sessions are requested than
    the donor has, sessions are drawn WITH replacement and every repeat gets
    a UNIQUE session id (suffix '#r<k>', propagated into the structural
    frame): with a shared id the fitter would sort the two independent
    realizations together by Trial and interleave them into one bogus
    sequence -- which silently collapsed b_1 in early power sweeps."""
    if n_wanted is None or n_wanted == len(entries):
        return list(entries)
    replace = n_wanted > len(entries)
    idx = sorted(rng.choice(len(entries), size=n_wanted, replace=replace))
    out, seen = [], {}
    for i in idx:
        e = entries[i]
        k = seen.get(i, 0); seen[i] = k + 1
        if k == 0:
            out.append(e); continue
        sid = f"{e['session']}#r{k}"
        f = e["frame"].copy()
        if session_col is not None and session_col in f.columns:
            f[session_col] = sid
        out.append(dict(session=sid, n=e["n"], hpr=e["hpr"], frame=f))
    return out


def make_cohort(spec, bank, theta_base, seed, sp=MOUSE, base_cond="80-20", switch_cond="90-10"):
    """List of synthetic-animal dicts: sid, donor, theta (PARAM_NAMES order,
    fit on `base_cond`), direction (+1/-1), sessions per condition. With the
    default spec each synthetic animal IS its donor (all real sessions)."""
    n = spec.n_mice if spec.n_mice is not None else len(sp.ids)
    donors = spec.donor_map or [sp.ids[i % len(sp.ids)] for i in range(n)]
    cohort = []
    for i, donor in enumerate(donors):
        rng_sess = np.random.default_rng(np.random.SeedSequence([BASE_SEED, seed, i, 99]))
        theta = theta_base[donor].reindex(PARAM_NAMES).to_numpy(dtype=float)
        if spec.bias_direction == "baseline_sign":
            direction = 1.0 if theta[0] >= 0 else -1.0
        elif spec.bias_direction == "right":
            direction = 1.0
        elif spec.bias_direction == "left":
            direction = -1.0
        elif spec.bias_direction == "random":
            direction = float(np.random.default_rng(np.random.SeedSequence([BASE_SEED, seed, i, 7])).choice([-1.0, 1.0]))
        else:
            raise ValueError(spec.bias_direction)
        sid = donor if spec.is_default_structure(sp) else f"s{i + 1:02d}({donor})"
        cohort.append(dict(
            sid=sid, donor=donor, theta80=theta, theta=theta, direction=direction,
            sessions={
                base_cond: _pick_sessions(bank[(donor, base_cond)], spec.n_sessions_80, rng_sess, sp.session_col),
                switch_cond: _pick_sessions(bank[(donor, switch_cond)], spec.n_sessions_90, rng_sess, sp.session_col),
            },
        ))
    return cohort


def simulate_condition(cohort, cond, seed, delta=0.0, apply_bias=False, sp=MOUSE):
    """One synthetic realization of `cond` for the whole cohort, features
    added with that species' own add_rolling_features (unmodified).
    `apply_bias` adds delta * direction_i to each animal's intercept -- used
    for the switched condition of the BIAS agent only."""
    high, low = COND_PROBS[cond]
    cond_idx = list(COND_PROBS).index(cond)
    frames = []
    for i, m in enumerate(cohort):
        sessions = m["sessions"][cond]
        L = max(s["n"] for s in sessions) + sp.burn_in
        u_c, u_r = draw_uniforms(seed, i, cond_idx, len(sessions), L)
        shift = delta * m["direction"] if apply_bias else 0.0
        sims = simulate_lr_agent_on_sessions(m["theta"], sessions, high, low, u_c, u_r, bias_shift=shift,
                                             burn_in=sp.burn_in)
        f = assemble_synthetic_frame(sessions, sims)
        f[sp.id_col] = m["sid"]
        frames.append(f)
    df = pd.concat(frames, ignore_index=True).sort_values([sp.id_col, sp.session_col, sp.trial_col]).reset_index(drop=True)
    return sp.add_rolling_features(df)


# ---------------------------------------------------------------------------
# Classifier: vectorized re-implementation of rp.make_classify_state_updated_
# noAdapting (same branch order), asserted equal to the row-wise original
# ---------------------------------------------------------------------------

def classify_states_vectorized(df, thresholds=None):
    t = thresholds or rp.THRESHOLD_SETS[THRESHOLD_SET]
    acc = df["Rolling_Accuracy"].to_numpy(dtype=float)
    dev = df["Choice_Deviation"].to_numpy(dtype=float)
    sw = df["Rolling_Switch_Rate"].to_numpy(dtype=float)
    pr = df["Rolling_PRight"].to_numpy(dtype=float)
    hpr = df["High_Prob_Is_Right"].to_numpy(dtype=float).astype(bool)

    unknown = np.isnan(acc) | np.isnan(dev)
    bias_branch = dev > t["bias_dev_floor"]
    is_left = np.where(hpr, pr < t["bias_pright_lo"], ~(pr > t["bias_pright_hi"]))
    random_expl = acc < t["random_acc_ceiling"]
    directed = (sw >= t["directed_switch_floor"]) & (acc <= t["directed_acc_ceiling"])
    return np.select(
        [unknown, bias_branch & is_left, bias_branch & ~is_left, random_expl, directed],
        ["Unknown", "Left Bias", "Right Bias", "Random Exploration", "Directed Exploration"],
        default="Exploitation",
    )


def assert_vectorized_matches_rowwise(df_featured, thresholds=None):
    """Hard equality check on every row -- run once on each species' real
    data before the vectorized classifier is trusted there."""
    t = thresholds or rp.THRESHOLD_SETS[THRESHOLD_SET]
    rowwise = df_featured.apply(rp.make_classify_state_updated_noAdapting(t), axis=1).to_numpy()
    vec = classify_states_vectorized(df_featured, t)
    mismatch = int((rowwise != vec).sum())
    assert mismatch == 0, f"{mismatch} of {len(vec)} trials differ between vectorized and row-wise classifier"
    return len(vec)


def add_states(df, thresholds=None):
    df = df.copy()
    df["Behavioral_State"] = classify_states_vectorized(df, thresholds)
    return df


# ---------------------------------------------------------------------------
# Readouts: occupancy deltas + refitted-LR deltas across the step, both
# through ra6_lib.paired_step (its pivot is generic over columns)
# ---------------------------------------------------------------------------

def occupancy_step(df_states, sp=MOUSE, from_cond="80-20", to_cond="90-10"):
    occ = ra6_lib.occupancy_by_id_condition(df_states, sp.id_col, sp.cond_col)
    delta_df, test_df, ids = ra6_lib.paired_step(occ, sp.id_col, sp.cond_col, from_cond, to_cond, STATE_COLS)
    return occ, delta_df, test_df


def lr_step(df, directions=None, from_cond="80-20", to_cond="90-10", sp=MOUSE):
    """Refit the history LR per (id, condition), difference to->from per
    parameter, paired tests across ids. If `directions` ({sid: +/-1}) is
    given, the intercept delta is multiplied by it so an introduced bias of
    +delta shows up as +delta regardless of side."""
    from scipy import stats as _st
    theta_long = fit_theta_by_id_condition(df, sp)
    wide = theta_wide(theta_long, sp)
    delta_df, test_df, ids = ra6_lib.paired_step(wide, sp.id_col, sp.cond_col, from_cond, to_cond, PARAM_NAMES)
    if directions is not None:
        signs = delta_df[sp.id_col].map(directions).astype(float).to_numpy()
        delta_df["bias"] = delta_df["bias"].to_numpy() * signs
        vals = delta_df["bias"].to_numpy()
        t, p_t = _st.ttest_1samp(vals, 0.0)
        try:
            _, p_w = _st.wilcoxon(vals) if np.any(vals != 0) else (np.nan, np.nan)
        except ValueError:
            p_w = np.nan
        i = test_df.index[test_df["state"] == "bias"][0]
        test_df.loc[i, ["n_pos", "n_neg", "n_zero", "mean_delta", "t", "p_ttest", "p_wilcoxon"]] = [
            int((vals > 0).sum()), int((vals < 0).sum()), int((vals == 0).sum()), float(vals.mean()),
            float(t), float(p_t), float(p_w) if p_w == p_w else np.nan,
        ]
    return theta_long, delta_df, test_df


def behavior_summary(df_states, sp=MOUSE):
    """Per (id, condition) calibration metrics: 5-state occupancy,
    P(high-prob choice), switch rate, fraction of trials whose rolling
    accuracy is exactly 1.0."""
    occ = ra6_lib.occupancy_by_id_condition(df_states, sp.id_col, sp.cond_col).set_index([sp.id_col, sp.cond_col])
    g = df_states.groupby([sp.id_col, sp.cond_col])
    extra = pd.DataFrame({
        "p_high": g["High_Prob"].mean(),
        "switch_rate": g["PhysicalSwitch"].mean(),
        "frac_rolling_acc_1": g["Rolling_Accuracy"].apply(lambda x: float(np.mean(x.dropna() == 1.0))),
        "n_trials": g.size(),
    })
    return occ.join(extra).reset_index()


def cohort_readouts(df_from_states, df_to_states, directions, delta, seed, sp=MOUSE, from_cond="80-20", to_cond="90-10"):
    """Everything recorded per (delta, seed): occupancy paired-step tests
    for all STATE_COLS and LR paired-step tests for all PARAM_NAMES, in one
    long frame (readout = 'occupancy:<state>' | 'lr:<param>'), plus the
    per-animal deltas."""
    both = pd.concat([df_from_states, df_to_states], ignore_index=True)
    _, occ_delta, occ_test = occupancy_step(both, sp, from_cond, to_cond)
    _, lr_delta, lr_test = lr_step(both, directions, from_cond, to_cond, sp)
    occ_test = occ_test.assign(readout="occupancy:" + occ_test["state"])
    lr_test = lr_test.assign(readout="lr:" + lr_test["state"])
    per_seed = pd.concat([occ_test, lr_test], ignore_index=True).drop(columns=["state"])
    per_seed.insert(0, "seed", seed)
    per_seed.insert(0, "delta", delta)
    occ_delta = occ_delta.melt(id_vars=sp.id_col, var_name="readout", value_name="value")
    occ_delta["readout"] = "occupancy:" + occ_delta["readout"]
    lr_delta = lr_delta.melt(id_vars=sp.id_col, var_name="readout", value_name="value")
    lr_delta["readout"] = "lr:" + lr_delta["readout"]
    per_id = pd.concat([occ_delta, lr_delta], ignore_index=True).rename(columns={sp.id_col: "id"})
    per_id.insert(0, "seed", seed)
    per_id.insert(0, "delta", delta)
    return per_seed, per_id


# ---------------------------------------------------------------------------
# Detection summary over the sweep
# ---------------------------------------------------------------------------

def _auc(x_alt, x_null):
    """P(alt > null) over all pairs, ties 0.5 (rank-based, distribution-free)."""
    x_alt = np.asarray(x_alt, float)[:, None]
    x_null = np.asarray(x_null, float)[None, :]
    return float(np.mean((x_alt > x_null) + 0.5 * (x_alt == x_null)))


def detection_summary(sweep_per_seed, alpha=ALPHA, power_target=POWER_TARGET):
    """One row per (readout, delta): power under the t-test and Wilcoxon,
    mean/sd of the cohort-mean delta across seeds, AUC and d' vs. delta=0.
    Power at delta=0 is the pipeline's false-positive rate under the
    environment-only null."""
    rows = []
    for readout, g in sweep_per_seed.groupby("readout", sort=False):
        null = g.loc[g["delta"] == 0, "mean_delta"].to_numpy()
        for delta, gd in g.groupby("delta", sort=True):
            md = gd["mean_delta"].to_numpy()
            pooled_sd = np.sqrt((np.var(md, ddof=1) + np.var(null, ddof=1)) / 2) if len(md) > 1 and len(null) > 1 else np.nan
            rows.append(dict(
                readout=readout, delta=float(delta), n_seeds=len(gd),
                power_ttest=float(np.mean(gd["p_ttest"] < alpha)),
                power_wilcoxon=float(np.mean(gd["p_wilcoxon"] < alpha)),
                mean_of_mean_delta=float(md.mean()), sd_of_mean_delta=float(md.std(ddof=1)) if len(md) > 1 else np.nan,
                frac_all_pos=float(np.mean(gd["n_neg"] == 0)) if "n_neg" in gd else np.nan,
                auc_vs_null=_auc(md, null),
                dprime_vs_null=float((md.mean() - null.mean()) / pooled_sd) if pooled_sd and pooled_sd > 0 else np.nan,
            ))
    return pd.DataFrame(rows)


def minimum_detectable_delta(summary, readout, power_col="power_ttest", target=POWER_TARGET):
    """Smallest delta on the grid at which power >= target, linearly
    interpolated between the bracketing grid points; NaN if never reached."""
    s = summary[summary["readout"] == readout].sort_values("delta")
    d, p = s["delta"].to_numpy(), s[power_col].to_numpy()
    above = np.where(p >= target)[0]
    if len(above) == 0:
        return float("nan")
    j = above[0]
    if j == 0:
        return float(d[0])
    return float(d[j - 1] + (target - p[j - 1]) * (d[j] - d[j - 1]) / (p[j] - p[j - 1])) if p[j] != p[j - 1] else float(d[j])


def equivalent_delta_for_shift(summary, readout, target_shift):
    """The delta whose mean cohort shift equals `target_shift` -- SIGNED,
    on the sweep's own scale (linear interpolation on mean_of_mean_delta,
    which must be monotone in delta); NaN if the target is outside the
    swept range or the curve is not monotone."""
    s = summary[summary["readout"] == readout].sort_values("delta")
    d, m = s["delta"].to_numpy(), s["mean_of_mean_delta"].to_numpy()
    if m[-1] < m[0]:
        d, m = d[::-1], m[::-1]
    if not np.all(np.diff(m) >= 0) or target_shift < m.min() or target_shift > m.max():
        return float("nan")
    return float(np.interp(target_shift, m, d))


def null_empirical_p(sweep_per_seed, readout, observed_shift):
    """Fraction of delta=0 seeds whose |cohort-mean shift| >= |observed| --
    same construction as Final_Paper_Pipeline's null_occupancy.null_shift_test."""
    null = sweep_per_seed.loc[(sweep_per_seed["delta"] == 0) & (sweep_per_seed["readout"] == readout), "mean_delta"].to_numpy()
    return float(np.mean(np.abs(null) >= abs(observed_shift))), len(null)


def run_tag(species, from_cond, to_cond, tag=""):
    """Output-file suffix: '' for the original mouse 80-20 -> 90-10 study,
    otherwise '_<species>_<from>_<to>' (+ any extra tag)."""
    base = "" if (species == "mouse" and from_cond == "80-20" and to_cond == "90-10") \
        else f"_{species}_{from_cond.replace('-', '')}_{to_cond.replace('-', '')}"
    return base + tag


# ---------------------------------------------------------------------------
# Arbitrary cohort files (the new 80-20-trained mice, the WCL DREADD mice,
# or any Beron-format export): schema-aware preparation + a SpeciesSpec
# built from the data itself, so analyze_cohort.py runs the identical
# machinery on a file it has never seen.
# ---------------------------------------------------------------------------

def prepare_beron_frame(df):
    """rp.load_and_prepare's own steps, applied to an arbitrary Beron-schema
    frame (Mouse/Session/Trial/Decision/Reward/Switch/Target/Condition/
    blockTrial) instead of the hard-wired Beron CSV path."""
    df = df.sort_values(["Mouse", "Session", "Trial"]).reset_index(drop=True)
    df["Choice_Binary"] = df["Decision"].astype(float)
    df["Outcome_Binary"] = df["Reward"].astype(float)
    df["PhysicalSwitch"] = df["Switch"].astype(float)
    df["High_Prob_Is_Right"] = df["Target"].astype(float)
    df["High_Prob"] = (df["Decision"] == df["Target"]).astype(float)
    resets = df.groupby(["Mouse", "Session"])["blockTrial"].diff().fillna(1) <= 0
    df["block_id"] = resets.groupby([df["Mouse"], df["Session"]]).cumsum()
    df["Trials_Since_Transition"] = df.groupby(["Mouse", "Session", "block_id"]).cumcount()
    return df


def prepare_wcl_frame(df):
    """The lab's own nosepoke_WL export (columns: Trial, Block Trial,
    Decision, Reward, Switch, Target, Mouse ID, Session ID, Condition,
    Block ID, Current Block Length, treatment, laser_stim). Field mapping
    verified against the raw file in
    cross_species_comparison/matched_volatility_cohort1/loader.py."""
    df = df.sort_values(["Mouse ID", "Session ID", "Trial"]).reset_index(drop=True)
    out = pd.DataFrame({
        "Mouse": df["Mouse ID"].astype(str), "Session": df["Session ID"].astype(str), "Trial": df["Trial"],
        "Condition": df["Condition"].astype(str), "blockTrial": df["Block Trial"], "block_id": df["Block ID"],
        "Decision": df["Decision"], "Reward": df["Reward"], "Switch": df["Switch"], "Target": df["Target"],
    })
    for extra in ("Current Block Length", "treatment", "laser_stim", "session_pos"):
        if extra in df.columns:
            out[extra.replace(" ", "_")] = df[extra].to_numpy()
    out["Choice_Binary"] = out["Decision"].astype(float)
    out["Outcome_Binary"] = out["Reward"].astype(float)
    out["PhysicalSwitch"] = out["Switch"].astype(float)
    out["High_Prob_Is_Right"] = out["Target"].astype(float)
    out["High_Prob"] = (out["Decision"] == out["Target"]).astype(float)
    out["Trials_Since_Transition"] = out.groupby(["Mouse", "Session", "block_id"]).cumcount()
    return out


SCHEMAS = {"beron": prepare_beron_frame, "wcl": prepare_wcl_frame}
COHORT_STRUCT_COLS = ["Mouse", "Session", "Trial", "Condition", "blockTrial", "block_id", "Trials_Since_Transition",
                      "Target", "High_Prob_Is_Right", "treatment", "laser_stim", "Current_Block_Length"]


def cohort_spec_from_csv(path, schema, name, conditions, exclude_laser=True, treatment=None, min_sessions=None):
    """Read + prepare a cohort file once and wrap it as a SpeciesSpec.
    Filters: `conditions` (kept), laser-stimulation SESSIONS dropped when
    `exclude_laser` (any laser_stim>0 row marks the whole session),
    `treatment` (e.g. 'DCZ' or 'saline'; None = pooled, the convention
    used for the WCL cohort in matched_volatility_cohort1). Burn-in is
    inferred from the data: sessions that start at Trial t were trimmed of
    t-1 leading trials upstream, so t-1 burn-in trials are simulated and
    discarded (Beron: 10, WCL: 1). Returns (spec, qc_df) where qc_df is the
    per-(mouse, condition) session/trial count with an `unstable` flag
    (< min_sessions) and a record of what was excluded."""
    raw = pd.read_csv(path, low_memory=False)
    df = SCHEMAS[schema](raw)
    n0 = len(df)
    notes = {"n_trials_raw": int(n0)}
    df = df[df["Condition"].isin(conditions)].copy()
    notes["n_trials_after_condition_filter"] = int(len(df))
    if exclude_laser and "laser_stim" in df.columns:
        laser_sessions = df.loc[df["laser_stim"].fillna(0) > 0, ["Mouse", "Session"]].drop_duplicates()
        key = df["Mouse"] + "|" + df["Session"]
        drop = set(laser_sessions["Mouse"] + "|" + laser_sessions["Session"])
        df = df[~key.isin(drop)].copy()
        notes["laser_sessions_dropped"] = int(len(drop))
    if treatment is not None and "treatment" in df.columns:
        df = df[df["treatment"] == treatment].copy()
        notes["treatment_kept"] = treatment
    df = df.sort_values(["Mouse", "Session", "Trial"]).reset_index(drop=True)
    first_trial = int(df.groupby(["Mouse", "Session"])["Trial"].min().min())
    burn_in = max(first_trial - 1, 0)
    notes["first_trial_value"] = first_trial
    notes["burn_in_inferred"] = burn_in

    qc = df.groupby(["Mouse", "Condition"]).agg(n_sessions=("Session", "nunique"), n_trials=("Trial", "size")).reset_index()
    if min_sessions is not None:
        qc["unstable"] = qc["n_sessions"] < min_sessions
        bad = set(qc.loc[qc["unstable"], "Mouse"])
        both = qc.pivot(index="Mouse", columns="Condition", values="n_sessions").reindex(columns=list(conditions))
        missing = set(both[both.isna().any(axis=1)].index)
        excluded = sorted(bad | missing)
        notes["mice_excluded"] = excluded
        df = df[~df["Mouse"].isin(excluded)].copy()
    ids = sorted(df["Mouse"].unique())
    notes["mice_kept"] = ids
    struct_cols = [c for c in COHORT_STRUCT_COLS if c in df.columns]
    frozen = df.reset_index(drop=True)
    spec = SpeciesSpec(name=name, id_col="Mouse", session_col="Session", cond_col="Condition", ids=ids,
                       load=lambda: frozen.copy(), add_rolling_features=rp.add_rolling_features, burn_in=burn_in,
                       struct_cols=struct_cols)
    return spec, qc, notes


# Pre-registered directional predictions for the LR parameters, derived from
# the Beron mice's own 90-10 -> 80-20 step (b_1..b_4 and c_1 all rise 6/6 when
# uncertainty INCREASES; intercept does not move). Sign is relative to an
# uncertainty INCREASE; analyze_cohort flips it for a decrease.
PREDICTED_SIGN_UNCERTAINTY_UP = {"bias": 0, "rc_lag1": +1, "rc_lag2": +1, "rc_lag3": +1, "rc_lag4": +1, "c_lag1": +1}
BERON_REFERENCE_DELTA_UNCERTAINTY_UP = {"bias": 0.09, "rc_lag1": 0.41, "rc_lag2": 0.38, "rc_lag3": 0.16, "rc_lag4": 0.10, "c_lag1": 0.32}


def uncertainty_direction(from_cond, to_cond):
    """+1 if the step increases uncertainty (lower high-prob), -1 if it decreases."""
    return 1 if COND_PROBS[to_cond][0] < COND_PROBS[from_cond][0] else -1


def check_predictions(lr_test_df, from_cond, to_cond, alpha=ALPHA):
    """One row per pre-registered parameter: predicted sign, observed
    mean delta, p, and a verdict -- confirmed / null_consistent /
    disconfirmed / inconclusive."""
    d = uncertainty_direction(from_cond, to_cond)
    t = lr_test_df.set_index("state")
    rows = []
    for p, s in PREDICTED_SIGN_UNCERTAINTY_UP.items():
        pred = s * d
        obs, pv, npos, nneg = float(t.loc[p, "mean_delta"]), float(t.loc[p, "p_ttest"]), int(t.loc[p, "n_pos"]), int(t.loc[p, "n_neg"])
        if pred == 0:
            verdict = "null_consistent (predicted no change)" if pv >= alpha else "UNEXPECTED change"
        elif pv < alpha and np.sign(obs) == pred:
            verdict = "confirmed"
        elif pv < alpha and np.sign(obs) == -pred:
            verdict = "DISCONFIRMED (significant, opposite sign)"
        else:
            verdict = "inconclusive (n.s.)"
        rows.append(dict(param=p, predicted_sign=pred, beron_reference_abs_delta=BERON_REFERENCE_DELTA_UNCERTAINTY_UP[p],
                         observed_mean_delta=obs, n_pos=npos, n_neg=nneg, p_ttest=pv, verdict=verdict))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# "Exploration proper": three measures defined relative to the animal's own
# policy/values, not to how often it was paid -- each computable identically
# on real data and on frozen-policy null data.
#   M1 policy unpredictability : mean binary entropy of the fitted history-LR's
#                                predicted P(right) (bits), + log-lik/trial
#   M2 value-relative          : P(chose the lower-Q option) with (alpha, kappa)
#                                held FIXED at the animal's base-condition fit;
#                                its slope vs |Q_right - Q_left| (directed vs
#                                random); plus a (secondary) beta refit
#   M3 win-shift               : P(switch_t | reward_{t-1} = 1); lose-stay
# ---------------------------------------------------------------------------

from scipy.optimize import minimize as _minimize

QGAP_SMALL, QGAP_LARGE = 0.15, 0.40   # fixed |Q_diff| cutoffs so real and null are binned identically


def _policy_entropy(df, sp, k_lags=K_LAGS):
    X, y, valid = history_design(df, k_lags, sp)
    Xc = sm.add_constant(X[valid], has_constant="add")
    res = sm.Logit(y[valid], Xc).fit(disp=0, maxiter=200)
    p = np.clip(res.predict(Xc), 1e-9, 1 - 1e-9)
    ent = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    return float(ent.mean()), float(res.llf / valid.sum()), int(valid.sum())


def _q_violation(df, alpha):
    """Q-trajectory with FIXED alpha (same recurrence as rp.qlearn_sticky_nll,
    Q reset at each session start), then P(chose lower-Q option) overall, in
    the lowest and highest tercile of |Q_diff| for THIS animal-condition
    (relative bins: robust to species differences in the |Q_diff| scale), the
    directedness contrast (low-gap minus high-gap violation rate), and the
    point-biserial correlation between violating and |Q_diff| (bounded in
    [-1, 1]; negative = fewer violations when values are far apart = directed)."""
    viol_all, gap_all = [], []
    for _, s in df.groupby("__sid", sort=False):
        c = s["Choice_Binary"].to_numpy(int); r = s["Outcome_Binary"].to_numpy(int)
        Q = np.array([0.5, 0.5]); qd = np.empty(len(c))
        for t in range(len(c)):
            qd[t] = Q[1] - Q[0]
            Q[c[t]] += alpha * (r[t] - Q[c[t]])
        m = qd != 0
        chose_higher = ((c == 1) & (qd > 0)) | ((c == 0) & (qd < 0))
        viol_all.append((~chose_higher)[m].astype(float)); gap_all.append(np.abs(qd[m]))
    v = np.concatenate(viol_all); g = np.concatenate(gap_all)
    lo, hi = np.quantile(g, [1 / 3, 2 / 3]) if len(g) > 10 else (np.nan, np.nan)
    low_rate = float(v[g <= lo].mean()) if len(g) > 10 else np.nan
    high_rate = float(v[g >= hi].mean()) if len(g) > 10 else np.nan
    corr = float(np.corrcoef(g, v)[0, 1]) if len(g) > 10 and v.std() > 0 else np.nan
    return dict(q_violation_rate=float(v.mean()), q_violation_lowgap=low_rate, q_violation_highgap=high_rate,
                q_directedness=low_rate - high_rate, q_violation_gap_corr=corr, n_q_trials=int(len(v)))


def _win_shift(df):
    g = df.groupby("__sid", sort=False)
    prev_r = g["Outcome_Binary"].shift(1); sw = df["PhysicalSwitch"].to_numpy(float)
    win = (prev_r == 1).to_numpy(); lose = (prev_r == 0).to_numpy()
    return dict(win_shift=float(sw[win].mean()) if win.any() else np.nan,
                lose_stay=float(1 - sw[lose].mean()) if lose.any() else np.nan,
                switch_rate=float(np.nanmean(sw)))


def _sticky_nll_vectorized(params, C, R, M):
    """Sticky Q-learning NLL, vectorized across sessions (rows of the padded
    arrays C/R with mask M), looped over within-session trial index. Same
    recurrence as rp.qlearn_sticky_nll except Q and the stick reset at each
    session start (rp fits one concatenated sequence per animal-condition)."""
    alpha, beta, kappa = params
    if not (0 < alpha < 1) or beta <= 0:
        return np.inf
    S, L = C.shape
    Q = np.full((S, 2), 0.5); stick = np.zeros(S); nll = 0.0
    for t in range(L):
        z = beta * (Q[:, 1] - Q[:, 0]) + kappa * stick
        p1 = 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))
        c = C[:, t]; r = R[:, t]; m = M[:, t]
        p = np.where(c == 1, p1, 1.0 - p1)
        nll -= float(np.sum(np.log(p + 1e-12) * m))
        Qc = Q[np.arange(S), c]
        Q[np.arange(S), c] = np.where(m, Qc + alpha * (r - Qc), Qc)
        stick = np.where(m, np.where(c == 1, 1.0, -1.0), stick)
    return nll


def _pad_sessions(df):
    groups = [g for _, g in df.groupby("__sid", sort=False)]
    L = max(len(g) for g in groups); S = len(groups)
    C = np.zeros((S, L), int); R = np.zeros((S, L), int); M = np.zeros((S, L), bool)
    for i, g in enumerate(groups):
        n = len(g); C[i, :n] = g["Choice_Binary"].to_numpy(int); R[i, :n] = g["Outcome_Binary"].to_numpy(int); M[i, :n] = True
    return C, R, M


def fit_sticky_vectorized(df, x0=None, n_restarts=5, seed=0):
    """Per-session-reset sticky Q-learning fit; warm-started from `x0` plus
    (n_restarts-1) random starts. Bounds as rp.fit_sticky_model."""
    C, R, M = _pad_sessions(df)
    bounds = [(1e-4, 1 - 1e-4), (1e-3, 50.0), (-10.0, 10.0)]
    rng = np.random.default_rng(seed)
    # Warm start (if given) + deterministic sensible starts first: random-only
    # starts let L-BFGS-B settle on a degenerate alpha~0 optimum (Q never
    # moves, beta unidentified) for some marmosets, with a WORSE likelihood
    # than the sane fit -- seen for Fiona 90-10 before this guard was added.
    starts = [np.asarray(x0, float)] if x0 is not None else []
    starts += [np.array(s) for s in ((0.5, 2.0, 1.0), (0.7, 1.0, 1.5), (0.3, 3.0, 0.5))]
    while len(starts) < n_restarts:
        starts.append(np.array([rng.uniform(0.1, 0.9), rng.uniform(0.5, 5.0), rng.uniform(-2.0, 2.0)]))
    best = None
    for s in starts:
        res = _minimize(_sticky_nll_vectorized, x0=s, args=(C, R, M), method="L-BFGS-B", bounds=bounds)
        if best is None or res.fun < best.fun:
            best = res
    x = best.x
    at_bound = any(abs(x[i] - lo) < 1e-3 or abs(x[i] - hi) < 1e-3 for i, (lo, hi) in enumerate(bounds))
    return dict(alpha=float(x[0]), beta=float(x[1]), kappa=float(x[2]), nll=float(best.fun),
                converged=bool(best.success), at_bound=bool(at_bound))


def exploration_measures(df, sp, rl_fixed_by_id, refit_beta=False, beta_x0_by_id=None):
    """One row per (id, condition) with M1/M2/M3. `rl_fixed_by_id`:
    {id: (alpha, beta, kappa)} held fixed for the Q-violation measure --
    the animal's own BASE-condition fit, applied identically to both
    conditions and to real and null data. `refit_beta` additionally refits
    (alpha, beta, kappa) per (id, condition) with fit_sticky_vectorized."""
    d = df.sort_values([sp.id_col, sp.session_col, sp.trial_col]).copy()
    d["__sid"] = d[sp.id_col].astype(str) + "|" + d[sp.session_col].astype(str)
    rows = []
    for (ident, cond), g in d.groupby([sp.id_col, sp.cond_col], sort=True):
        ent, llpt, n = _policy_entropy(g, sp)
        row = {sp.id_col: ident, sp.cond_col: cond, "policy_entropy_bits": ent, "lr_loglik_per_trial": llpt, "n_lr_trials": n}
        row.update(_q_violation(g, rl_fixed_by_id[ident][0]))
        row.update(_win_shift(g))
        if refit_beta:
            x0 = beta_x0_by_id.get(ident) if beta_x0_by_id else None
            fit = fit_sticky_vectorized(g, x0=x0)
            row.update(alpha_refit=fit["alpha"], beta_refit=fit["beta"], kappa_refit=fit["kappa"], rl_converged=fit["converged"],
                       rl_at_bound=fit["at_bound"])
        rows.append(row)
    return pd.DataFrame(rows)


EXPLORATION_MEASURES = ["policy_entropy_bits", "lr_loglik_per_trial", "q_violation_rate", "q_violation_lowgap",
                        "q_violation_highgap", "q_directedness", "q_violation_gap_corr", "win_shift", "lose_stay", "switch_rate"]
BETA_MEASURES = ["alpha_refit", "beta_refit", "kappa_refit"]
