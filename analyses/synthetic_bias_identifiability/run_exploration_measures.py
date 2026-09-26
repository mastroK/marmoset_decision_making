"""Exploration proper -- three policy/value-relative measures, real vs. the
frozen-policy null, for one species and one from->to step.

    python3 run_exploration_measures.py --species marmoset --from-cond 90-10 --to-cond 80-20 --workers 6
    python3 run_exploration_measures.py --species mouse    --from-cond 90-10 --to-cond 80-20 --workers 6

Per (animal, condition): M1 policy entropy under the fitted history-LR,
M2 P(chose lower-Q option) with the animal's base-condition (alpha, beta,
kappa) held fixed (+ its dependence on |Q_diff|), M3 win-shift / lose-stay,
and (secondary, fewer seeds) a per-session-reset sticky-Q refit for beta.

Outputs (tag = lib.run_tag(species, from, to)):
    exploration_real<tag>.csv           per (id, cond) measures, real data
    exploration_real_step<tag>.csv      paired to-minus-from tests across animals, real
    exploration_real_deltas<tag>.csv    per-animal real deltas
    exploration_null_per_seed<tag>.csv  per (seed, id, cond) measures, frozen-policy agent
    exploration_null_step<tag>.csv      per (seed, measure) cohort paired-step results
    exploration_summary<tag>.csv        per measure: real delta, null mean/sd, residual, z, empirical p;
                                         per-animal residuals in exploration_residuals<tag>.csv
    rl_fixed_params<tag>.csv            the base-condition (alpha, beta, kappa) used for M2, per animal
"""
import os
import sys
import json
import time
import argparse
import warnings
import multiprocessing as mp

warnings.filterwarnings("ignore", category=FutureWarning)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import lib  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
_G = {}


def _init_worker(species, frm, to, rl_fixed, beta_x0):
    sp = lib.SPECIES[species]
    df_real = lib.load_real(sp, (frm, to))
    theta_long = lib.fit_theta_by_id_condition(df_real, sp)
    _G.update(sp=sp, frm=frm, to=to, theta_base=lib.theta_base_by_donor(theta_long, frm, sp),
              bank=lib.build_schedule_bank(df_real, sp), spec=lib.CohortSpec(), rl_fixed=rl_fixed, beta_x0=beta_x0)


def _one_seed(args):
    seed, refit_beta = args
    sp, frm, to = _G["sp"], _G["frm"], _G["to"]
    cohort = lib.make_cohort(_G["spec"], _G["bank"], _G["theta_base"], seed, sp, frm, to)
    d = pd.concat([lib.simulate_condition(cohort, frm, seed, sp=sp), lib.simulate_condition(cohort, to, seed, sp=sp)], ignore_index=True)
    meas = lib.exploration_measures(d, sp, _G["rl_fixed"], refit_beta=refit_beta, beta_x0_by_id=_G["beta_x0"])
    meas.insert(0, "seed", seed)
    return meas


def _paired(meas, sp, frm, to, cols):
    return lib.ra6_lib.paired_step(meas, sp.id_col, sp.cond_col, frm, to, cols)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--species", default="mouse", choices=list(lib.SPECIES))
    ap.add_argument("--from-cond", default="90-10")
    ap.add_argument("--to-cond", default="80-20")
    ap.add_argument("--n-null", type=int, default=200)
    ap.add_argument("--n-null-beta", type=int, default=20, help="seeds that also refit (alpha, beta, kappa); 0 to skip")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    sp = lib.SPECIES[args.species]; frm, to = args.from_cond, args.to_cond
    tag = lib.run_tag(args.species, frm, to, args.tag)
    t_all = time.time()

    df_real = lib.load_real(sp, (frm, to))
    print(f"species={sp.name} step {frm} -> {to}: {len(df_real):,} trials, {len(sp.ids)} animals; tag='{tag}'", flush=True)

    # Base-condition RL fit per animal (per-session-reset estimator), held FIXED for M2 on both conditions, real and null
    t0 = time.time()
    d = df_real.sort_values([sp.id_col, sp.session_col, sp.trial_col]).copy()
    d["__sid"] = d[sp.id_col].astype(str) + "|" + d[sp.session_col].astype(str)
    rl_rows = []
    for ident, g in d[d[sp.cond_col] == frm].groupby(sp.id_col):
        fit = lib.fit_sticky_vectorized(g, n_restarts=3, seed=0)
        rl_rows.append({sp.id_col: ident, **fit})
    rl_fixed_df = pd.DataFrame(rl_rows)
    rl_fixed_df.to_csv(os.path.join(HERE, f"rl_fixed_params{tag}.csv"), index=False)
    rl_fixed = {r[sp.id_col]: (r["alpha"], r["beta"], r["kappa"]) for _, r in rl_fixed_df.iterrows()}
    beta_x0 = {k: np.array(v) for k, v in rl_fixed.items()}
    print(f"base-condition RL fits ({frm}) in {time.time() - t0:.0f}s:\n{rl_fixed_df.round(3).to_string(index=False)}", flush=True)

    # Real measures (with the beta refit per condition)
    t0 = time.time()
    real = lib.exploration_measures(df_real, sp, rl_fixed, refit_beta=True, beta_x0_by_id=beta_x0)
    real.to_csv(os.path.join(HERE, f"exploration_real{tag}.csv"), index=False)
    cols_all = lib.EXPLORATION_MEASURES + lib.BETA_MEASURES
    real_delta, real_test, _ = _paired(real, sp, frm, to, cols_all)
    real_delta.to_csv(os.path.join(HERE, f"exploration_real_deltas{tag}.csv"), index=False)
    real_test.to_csv(os.path.join(HERE, f"exploration_real_step{tag}.csv"), index=False)
    print(f"\nREAL measures per animal x condition ({time.time() - t0:.0f}s):")
    print(real.round(3).to_string(index=False))
    print(f"\nREAL paired step {frm} -> {to}:")
    print(real_test.round(4).to_string(index=False), flush=True)

    # Null
    jobs = [(s, s < args.n_null_beta) for s in range(args.n_null)]
    init_args = (args.species, frm, to, rl_fixed, beta_x0)
    t0 = time.time(); out = []
    if args.workers > 1:
        with mp.get_context("spawn").Pool(args.workers, initializer=_init_worker, initargs=init_args) as pool:
            for i, m in enumerate(pool.imap_unordered(_one_seed, jobs), 1):
                out.append(m)
                if i % 25 == 0:
                    print(f"  null {i}/{args.n_null} ({time.time() - t0:.0f}s)", flush=True)
    else:
        _init_worker(*init_args)
        for i, j in enumerate(jobs, 1):
            out.append(_one_seed(j))
            if i % 25 == 0:
                print(f"  null {i}/{args.n_null} ({time.time() - t0:.0f}s)", flush=True)
    null = pd.concat(out, ignore_index=True).sort_values(["seed", sp.id_col, sp.cond_col])
    null.to_csv(os.path.join(HERE, f"exploration_null_per_seed{tag}.csv"), index=False)

    # Per-seed cohort paired step under the null, and per-animal null deltas
    step_rows, null_delta_rows = [], []
    for seed, g in null.groupby("seed"):
        has_beta = "beta_refit" in g.columns and bool(g["beta_refit"].notna().all())
        cols = cols_all if has_beta else lib.EXPLORATION_MEASURES
        dd, tt, _ = _paired(g, sp, frm, to, cols)
        step_rows.append(tt.assign(seed=seed)); null_delta_rows.append(dd.assign(seed=seed))
    null_step = pd.concat(step_rows, ignore_index=True).rename(columns={"state": "measure"})
    null_delta = pd.concat(null_delta_rows, ignore_index=True)
    null_step.to_csv(os.path.join(HERE, f"exploration_null_step{tag}.csv"), index=False)

    # Summary: real cohort delta vs null distribution; per-animal residuals
    summ_rows, resid = [], real_delta[[sp.id_col]].copy()
    rt = real_test.set_index("state")
    for mcol in cols_all:
        nd = null_step.loc[null_step["measure"] == mcol, "mean_delta"].dropna().to_numpy()
        if len(nd) == 0:
            continue
        r = float(rt.loc[mcol, "mean_delta"])
        summ_rows.append(dict(measure=mcol, real_mean_delta=r, real_n_pos=int(rt.loc[mcol, "n_pos"]), real_n_neg=int(rt.loc[mcol, "n_neg"]),
                              real_p_ttest=float(rt.loc[mcol, "p_ttest"]), null_mean_delta=float(nd.mean()), null_sd=float(nd.std(ddof=1)),
                              null_frac_p_lt_05=float(np.mean(null_step.loc[null_step["measure"] == mcol, "p_ttest"] < 0.05)),
                              n_null=int(len(nd)), residual=r - float(nd.mean()), z_vs_null=(r - nd.mean()) / nd.std(ddof=1),
                              null_empirical_p=float(np.mean(np.abs(nd - nd.mean()) >= abs(r - nd.mean())))))
        per_animal_null = null_delta.groupby(sp.id_col)[mcol].mean()
        resid[mcol] = real_delta.set_index(sp.id_col)[mcol].sub(per_animal_null).reindex(real_delta[sp.id_col]).to_numpy()
    summary = pd.DataFrame(summ_rows)
    summary.to_csv(os.path.join(HERE, f"exploration_summary{tag}.csv"), index=False)
    resid.to_csv(os.path.join(HERE, f"exploration_residuals{tag}.csv"), index=False)
    with open(os.path.join(HERE, f"exploration_meta{tag}.json"), "w") as f:
        json.dump(dict(species=args.species, from_cond=frm, to_cond=to, n_null=args.n_null, n_null_beta=args.n_null_beta,
                       qgap_small=lib.QGAP_SMALL, qgap_large=lib.QGAP_LARGE, wall_seconds=time.time() - t_all), f, indent=2)
    print(f"\nSUMMARY ({time.time() - t_all:.0f}s total): real cohort delta vs frozen-policy null")
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
