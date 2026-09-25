"""Null-agent calibration and the environment-only artifact, across ALL
three classifier threshold sets, for one species and one from->to step.
Default = the original mouse study (80-20 -> 90-10, theta fit on 80-20).

    python3 run_calibration.py
    python3 run_calibration.py --species marmoset --from-cond 90-10 --to-cond 80-20
    python3 run_calibration.py --species mouse    --from-cond 90-10 --to-cond 80-20

Outputs (suffix = lib.run_tag(species, from, to); '' for the default):
    calibration_null_vs_real<tag>.csv   -- per animal: real behavior summary on
        the FROM condition vs. the null agent's (mean/sd across seeds) on the
        same schedules.
    null_artifact_by_threshold_set<tag>.csv -- per (seed, threshold_set, state):
        the null agent's from->to cohort occupancy shift and paired tests.
        Strategy is FIXED, so any shift is the classifier reacting to the
        schedule change alone.
    real_step_by_threshold_set<tag>.csv -- the real animals' observed from->to
        shift under each threshold set.
    theta_real<tag>.csv                 -- that species' real per-animal LR fits
        (both conditions) and theta_real_step_test<tag>.csv, the real animals'
        own from->to LR-parameter step.
"""
import os
import sys
import time
import argparse
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import lib  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
N_NULL_SEEDS = 20
THRESHOLD_SETS = list(lib.rp.THRESHOLD_SETS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seeds", type=int, default=N_NULL_SEEDS)
    ap.add_argument("--species", default="mouse", choices=list(lib.SPECIES))
    ap.add_argument("--from-cond", default="80-20")
    ap.add_argument("--to-cond", default="90-10")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    sp = lib.SPECIES[args.species]
    frm, to = args.from_cond, args.to_cond
    tag = lib.run_tag(args.species, frm, to, args.tag)
    print(f"species={sp.name}  step {frm} -> {to}  (theta fit on {frm})  tag='{tag}'")

    df_real = lib.load_real(sp, (frm, to))
    df_real_feat = sp.add_rolling_features(df_real.copy())
    n_checked = lib.assert_vectorized_matches_rowwise(df_real_feat)
    print(f"vectorized classifier == row-wise on all {n_checked:,} real {sp.name} trials")

    theta_long = lib.fit_theta_by_id_condition(df_real, sp)
    theta_long.to_csv(os.path.join(HERE, f"theta_real{tag}.csv"), index=False)
    _, _, lr_test = lib.lr_step(df_real, None, frm, to, sp)
    lr_test.to_csv(os.path.join(HERE, f"theta_real_step_test{tag}.csv"), index=False)
    print(f"\nreal {sp.name} LR fits (all converged: {theta_long['converged'].all()}):")
    print(lib.theta_wide(theta_long, sp).round(3).to_string(index=False))
    print(f"\nreal {sp.name} LR parameter step {frm} -> {to} (paired across animals):")
    print(lr_test.round(4).to_string(index=False))

    theta_base = lib.theta_base_by_donor(theta_long, frm, sp)
    bank = lib.build_schedule_bank(df_real, sp)
    spec = lib.CohortSpec()

    real_rows, real_sum = [], None
    for ts in THRESHOLD_SETS:
        states = lib.add_states(df_real_feat, lib.rp.THRESHOLD_SETS[ts])
        _, _, test = lib.occupancy_step(states, sp, frm, to)
        real_rows.append(test.assign(threshold_set=ts))
        if ts == lib.THRESHOLD_SET:
            real_sum = lib.behavior_summary(states[states[sp.cond_col] == frm], sp).assign(source="real")
    real_step = pd.concat(real_rows, ignore_index=True)
    real_step.to_csv(os.path.join(HERE, f"real_step_by_threshold_set{tag}.csv"), index=False)

    art_rows, null_sums = [], []
    t0 = time.time()
    for seed in range(args.n_seeds):
        cohort = lib.make_cohort(spec, bank, theta_base, seed, sp, frm, to)
        d_from = lib.simulate_condition(cohort, frm, seed, sp=sp)
        d_to = lib.simulate_condition(cohort, to, seed, sp=sp)
        for ts in THRESHOLD_SETS:
            thr = lib.rp.THRESHOLD_SETS[ts]
            s_from, s_to = lib.add_states(d_from, thr), lib.add_states(d_to, thr)
            _, _, test = lib.occupancy_step(pd.concat([s_from, s_to], ignore_index=True), sp, frm, to)
            art_rows.append(test.assign(seed=seed, threshold_set=ts))
            if ts == lib.THRESHOLD_SET:
                null_sums.append(lib.behavior_summary(s_from, sp).assign(seed=seed))
        if (seed + 1) % 5 == 0:
            print(f"  {seed + 1}/{args.n_seeds} null seeds ({time.time() - t0:.0f}s)", flush=True)

    artifact = pd.concat(art_rows, ignore_index=True)
    artifact.to_csv(os.path.join(HERE, f"null_artifact_by_threshold_set{tag}.csv"), index=False)

    null_all = pd.concat(null_sums, ignore_index=True)
    metrics = [c for c in null_all.columns if c not in (sp.id_col, sp.cond_col, "seed")]
    null_mean = null_all.groupby(sp.id_col)[metrics].mean().add_suffix("_null_mean")
    null_sd = null_all.groupby(sp.id_col)[metrics].std(ddof=1).add_suffix("_null_sd")
    calib = real_sum.set_index(sp.id_col)[metrics].add_suffix("_real").join(null_mean).join(null_sd).reset_index()
    calib = calib.rename(columns={sp.id_col: "Mouse"})   # generic id column name expected by plotting.plot_calibration
    calib.to_csv(os.path.join(HERE, f"calibration_null_vs_real{tag}.csv"), index=False)

    print(f"\n=== Calibration on {frm} (real vs. null-agent mean across seeds) ===")
    show = ["Exploitation", "Bias_Total", "p_high", "switch_rate", "frac_rolling_acc_1"]
    print(calib[["Mouse"] + [f"{m}_real" for m in show] + [f"{m}_null_mean" for m in show]].round(3).to_string(index=False))

    print(f"\n=== Environment-only artifact: null agent's {frm} -> {to} shift (mean over seeds) vs. REAL ===")
    summ = artifact.groupby(["threshold_set", "state"]).agg(
        null_mean_delta=("mean_delta", "mean"), null_sd=("mean_delta", "std"),
        frac_p_lt_05=("p_ttest", lambda p: float(np.mean(p < 0.05))),
    ).reset_index()
    real_idx = real_step.set_index(["threshold_set", "state"])["mean_delta"]
    summ["real_delta"] = [real_idx.loc[(t, s)] for t, s in zip(summ["threshold_set"], summ["state"])]
    print(summ.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
