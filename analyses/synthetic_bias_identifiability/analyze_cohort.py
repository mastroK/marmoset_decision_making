"""THE ONE COMMAND for a new mouse dataset: primary (pre-registered) LR
readouts, prediction check, and classifier occupancy reported ONLY
alongside its fixed-strategy null.

    python3 analyze_cohort.py --data <csv> --schema wcl   --from-cond 80-20 --to-cond 90-10 --tag newcohort
    python3 analyze_cohort.py --data <csv> --schema beron --from-cond 80-20 --to-cond 90-10 --tag beron_check

Steps (everything reuses lib.py; nothing here is new statistics):
  0. QC: mice, sessions/trials per condition, exclusions (laser sessions,
     treatment filter, mice below --min-sessions in either condition).
  1. PRIMARY: Beron-style history LR per (mouse, condition); paired
     to-minus-from delta per parameter across mice (t-test + Wilcoxon);
     pre-registered prediction check (see PREREGISTRATION.md).
  2. SECONDARY: classifier state occupancy from->to, per threshold set,
     next to the fixed-strategy null (theta fit on the FROM condition,
     replayed on the cohort's own real schedules, --n-null realizations).
  3. Figures: reward kernels per mouse, per-mouse LR deltas, real-vs-null
     occupancy. Report: cohort_runs/<tag>/report.md + manifest.json.
"""
import os
import sys
import json
import time
import argparse
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import lib  # noqa: E402
import plotting  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def _md_table(df, floatfmt="{:.3f}"):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, (float, np.floating)) and not pd.isna(v) else str(v) for v in r]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--schema", required=True, choices=list(lib.SCHEMAS))
    ap.add_argument("--from-cond", default="80-20")
    ap.add_argument("--to-cond", default="90-10")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n-null", type=int, default=200)
    ap.add_argument("--min-sessions", type=int, default=5)
    ap.add_argument("--include-laser", action="store_true")
    ap.add_argument("--treatment", default=None, help="keep only this treatment label (default: pooled)")
    args = ap.parse_args()
    frm, to = args.from_cond, args.to_cond
    out_dir = os.path.join(HERE, "cohort_runs", args.tag)
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    t_start = time.time()

    # 0. QC
    sp, qc, notes = lib.cohort_spec_from_csv(args.data, args.schema, args.tag, (frm, to), exclude_laser=not args.include_laser,
                                             treatment=args.treatment, min_sessions=args.min_sessions)
    qc.to_csv(os.path.join(out_dir, "qc_sessions_trials.csv"), index=False)
    df_real = lib.load_real(sp, (frm, to))
    print(f"[{args.tag}] {sp.name}: {len(df_real):,} trials, {len(sp.ids)} mice kept {sp.ids}; step {frm} -> {to}; "
          f"burn-in {sp.burn_in}; notes {notes}")
    print(qc.to_string(index=False))
    df_feat = sp.add_rolling_features(df_real.copy())
    lib.assert_vectorized_matches_rowwise(df_feat)

    # 1. PRIMARY: LR fits + paired step + prediction check
    theta_long = lib.fit_theta_by_id_condition(df_real, sp)
    theta_long.to_csv(os.path.join(out_dir, "theta_by_mouse_condition.csv"), index=False)
    _, lr_delta, lr_test = lib.lr_step(df_real, None, frm, to, sp)
    lr_delta.to_csv(os.path.join(out_dir, "lr_step_deltas.csv"), index=False)
    lr_test.to_csv(os.path.join(out_dir, "lr_step_test.csv"), index=False)
    pred = lib.check_predictions(lr_test, frm, to)
    pred.to_csv(os.path.join(out_dir, "predictions_check.csv"), index=False)
    print("\nPRIMARY: LR parameter step, paired across mice")
    print(lr_test.round(4).to_string(index=False))
    print("\nPre-registered prediction check")
    print(pred.round(3).to_string(index=False))

    kernel_fig = os.path.join(fig_dir, "reward_kernels.svg")
    plotting.plot_reward_kernels([dict(label=f"{args.tag} (n={len(sp.ids)})", theta_long=theta_long, id_col="Mouse",
                                       cond_col="Condition", color="#d62728")], kernel_fig, conditions=(frm, to))
    deltas_fig = os.path.join(fig_dir, "lr_param_deltas_per_mouse.svg")
    plotting.plot_param_deltas([(f"{args.tag} (n={len(sp.ids)})", lr_delta, "#d62728")], lib.PARAM_NAMES, deltas_fig,
                               step_label=f"{frm} → {to}")

    # 2. SECONDARY: occupancy step + fixed-strategy null
    theta_base = lib.theta_base_by_donor(theta_long, frm, sp)
    bank = lib.build_schedule_bank(df_real, sp)
    spec = lib.CohortSpec()
    real_rows, art_rows = [], []
    for ts in lib.rp.THRESHOLD_SETS:
        states = lib.add_states(df_feat, lib.rp.THRESHOLD_SETS[ts])
        _, _, test = lib.occupancy_step(states, sp, frm, to)
        real_rows.append(test.assign(threshold_set=ts))
    real_step = pd.concat(real_rows, ignore_index=True)
    t0 = time.time()
    for seed in range(args.n_null):
        cohort = lib.make_cohort(spec, bank, theta_base, seed, sp, frm, to)
        d_from = lib.simulate_condition(cohort, frm, seed, sp=sp)
        d_to = lib.simulate_condition(cohort, to, seed, sp=sp)
        for ts in lib.rp.THRESHOLD_SETS:
            thr = lib.rp.THRESHOLD_SETS[ts]
            both = pd.concat([lib.add_states(d_from, thr), lib.add_states(d_to, thr)], ignore_index=True)
            _, _, test = lib.occupancy_step(both, sp, frm, to)
            art_rows.append(test.assign(seed=seed, threshold_set=ts))
        if (seed + 1) % 50 == 0:
            print(f"  null {seed + 1}/{args.n_null} ({time.time() - t0:.0f}s)", flush=True)
    artifact = pd.concat(art_rows, ignore_index=True)
    real_step.to_csv(os.path.join(out_dir, "occupancy_real_step_by_threshold_set.csv"), index=False)
    artifact.to_csv(os.path.join(out_dir, "occupancy_null_by_threshold_set.csv"), index=False)

    summ = artifact.groupby(["threshold_set", "state"]).agg(null_mean=("mean_delta", "mean"), null_sd=("mean_delta", "std"),
                                                             null_frac_p_lt_05=("p_ttest", lambda p: float(np.mean(p < 0.05)))).reset_index()
    ri = real_step.set_index(["threshold_set", "state"])
    summ["real"] = [ri.loc[(a, b), "mean_delta"] for a, b in zip(summ["threshold_set"], summ["state"])]
    summ["real_p_ttest"] = [ri.loc[(a, b), "p_ttest"] for a, b in zip(summ["threshold_set"], summ["state"])]
    summ["real_minus_null"] = summ["real"] - summ["null_mean"]
    summ["z_vs_null"] = summ["real_minus_null"] / summ["null_sd"]
    summ["null_empirical_p"] = [
        float(np.mean(np.abs(artifact[(artifact.threshold_set == a) & (artifact.state == b)]["mean_delta"] - summ.loc[i, "null_mean"])
                      >= abs(summ.loc[i, "real_minus_null"])))
        for i, (a, b) in enumerate(zip(summ["threshold_set"], summ["state"]))
    ]
    summ.to_csv(os.path.join(out_dir, "occupancy_real_vs_null.csv"), index=False)
    print("\nSECONDARY: classifier occupancy step, real vs. fixed-strategy null")
    print(summ[summ["threshold_set"] == lib.THRESHOLD_SET].round(4).to_string(index=False))
    null_fig = os.path.join(fig_dir, "occupancy_real_vs_null.svg")
    plotting.plot_null_artifact_by_threshold_set(artifact, real_step, lib.STATE_COLS, null_fig, step_label=f"{frm} → {to}",
                                                 real_label=f"real {args.tag}")

    # 3. Report
    hd = summ[summ["threshold_set"] == lib.THRESHOLD_SET].set_index("state")
    report = f"""# Cohort analysis: {args.tag}

Data: `{args.data}` (schema `{args.schema}`). Step **{frm} → {to}**
({'uncertainty increases' if lib.uncertainty_direction(frm, to) > 0 else 'uncertainty decreases'}).
Mice kept: {sp.ids}. Exclusions: {json.dumps({k: v for k, v in notes.items() if k not in ('mice_kept',)})}.
Generated by `analyze_cohort.py` in {time.time() - t_start:.0f}s on {time.strftime('%Y-%m-%d')}.

## QC: sessions and trials per mouse and condition

{_md_table(qc, "{:.0f}")}

## PRIMARY readout: fitted choice-model parameters, {to} minus {frm}, paired across mice

{_md_table(lr_test[["state", "n", "n_pos", "n_neg", "mean_delta", "p_ttest", "p_wilcoxon"]])}

### Pre-registered prediction check (see PREREGISTRATION.md)

{_md_table(pred)}

Figures: `figures/reward_kernels.svg` (kernels per mouse, both conditions), `figures/lr_param_deltas_per_mouse.svg` (the change per mouse).

## SECONDARY readout: classifier occupancy shift — reported only next to its fixed-strategy null

'{lib.THRESHOLD_SET}' threshold set; null = the same mice with their {frm}-fitted policy FROZEN, replayed on their own schedules, {args.n_null} realizations.
A real shift is only evidence of a strategy change to the extent it differs from the null (`real_minus_null`, `z_vs_null`, `null_empirical_p`).

{_md_table(hd.reset_index()[["state", "real", "real_p_ttest", "null_mean", "null_sd", "null_frac_p_lt_05", "real_minus_null", "z_vs_null", "null_empirical_p"]])}

All three threshold sets: `occupancy_real_vs_null.csv`. Figure: `figures/occupancy_real_vs_null.svg`.
"""
    with open(os.path.join(out_dir, "report.md"), "w") as f:
        f.write(report)
    manifest = dict(tag=args.tag, data=args.data, schema=args.schema, from_cond=frm, to_cond=to, notes=notes,
                    qc=qc.to_dict(orient="records"), lr_step_test=lr_test.to_dict(orient="records"),
                    predictions=pred.to_dict(orient="records"), occupancy_real_vs_null=summ.to_dict(orient="records"),
                    n_null=args.n_null, threshold_set_headline=lib.THRESHOLD_SET, k_lags=lib.K_LAGS, base_seed=lib.BASE_SEED,
                    figures=dict(reward_kernels=kernel_fig, lr_param_deltas=deltas_fig, occupancy_real_vs_null=null_fig))
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    print(f"\nwrote {out_dir}/report.md, manifest.json, figures/  ({time.time() - t_start:.0f}s total)")


if __name__ == "__main__":
    main()
