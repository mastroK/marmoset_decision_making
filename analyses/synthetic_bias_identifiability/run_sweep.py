"""The delta sweep: for each seed, simulate the cohort's FROM-condition
baseline once (null policy, theta fit on the FROM condition), then its
TO-condition side at every delta in the grid (delta=0 is the null agent;
delta>0 is the bias agent, sharing the same random numbers so the
comparison is paired). Records both readouts per (delta, seed).

    python3 run_sweep.py --workers 6                                   # mouse, 80-20 -> 90-10 (default)
    python3 run_sweep.py --workers 6 --n-sessions-80 15 --n-sessions-90 15 --tag _small
    python3 run_sweep.py --workers 6 --bias-direction random --tag _randomdir
    python3 run_sweep.py --workers 6 --species marmoset --from-cond 90-10 --to-cond 80-20
    python3 run_sweep.py --workers 6 --species mouse    --from-cond 90-10 --to-cond 80-20

Outputs (suffix = lib.run_tag(species, from, to) + --tag):
    sweep_per_seed<tag>.csv   one row per (delta, seed, readout): cohort paired-test results
    sweep_per_mouse<tag>.csv  one row per (delta, seed, id, readout): the per-animal deltas
    sweep_summary<tag>.csv    lib.detection_summary over the above
    sweep_meta<tag>.json      species, step, cohort spec, grid, seeds, threshold set, wall time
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
import pandas as pd  # noqa: E402
import lib  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

# Populated per process by _init_worker (spawn context: macOS fork after
# BLAS initialization deadlocks the children, so every worker rebuilds the
# ~1 s of state itself instead of inheriting it).
_G = {}


def _init_worker(species, frm, to, spec_kwargs, grid):
    sp = lib.SPECIES[species]
    df_real = lib.load_real(sp, (frm, to))
    theta_long = lib.fit_theta_by_id_condition(df_real, sp)
    _G["sp"], _G["frm"], _G["to"] = sp, frm, to
    _G["theta_base"] = lib.theta_base_by_donor(theta_long, frm, sp)
    _G["bank"] = lib.build_schedule_bank(df_real, sp)
    _G["spec"] = lib.CohortSpec(**spec_kwargs)
    _G["grid"] = grid


def _one_seed(seed):
    sp, frm, to, spec, bank, theta_base, grid = (_G[k] for k in ("sp", "frm", "to", "spec", "bank", "theta_base", "grid"))
    cohort = lib.make_cohort(spec, bank, theta_base, seed, sp, frm, to)
    directions = {m["sid"]: m["direction"] for m in cohort}
    s_from = lib.add_states(lib.simulate_condition(cohort, frm, seed, sp=sp))
    per_seed, per_id = [], []
    for delta in grid:
        s_to = lib.add_states(lib.simulate_condition(cohort, to, seed, delta=delta, apply_bias=True, sp=sp))
        ps, pm = lib.cohort_readouts(s_from, s_to, directions, delta, seed, sp, frm, to)
        per_seed.append(ps)
        per_id.append(pm)
    return pd.concat(per_seed, ignore_index=True), pd.concat(per_id, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seeds", type=int, default=lib.N_SEEDS)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--species", default="mouse", choices=list(lib.SPECIES))
    ap.add_argument("--from-cond", default="80-20")
    ap.add_argument("--to-cond", default="90-10")
    ap.add_argument("--n-mice", type=int, default=None, help="synthetic animals (default: one per donor)")
    ap.add_argument("--n-sessions-80", type=int, default=None, help="sessions per animal in the FROM condition")
    ap.add_argument("--n-sessions-90", type=int, default=None, help="sessions per animal in the TO condition")
    ap.add_argument("--bias-direction", default="baseline_sign", choices=["baseline_sign", "right", "left", "random"])
    ap.add_argument("--delta-grid", default=",".join(str(d) for d in lib.DELTA_GRID))
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    grid = [float(x) for x in args.delta_grid.split(",")]
    assert grid[0] == 0.0, "delta grid must start at 0 (the null agent)"
    spec = lib.CohortSpec(n_mice=args.n_mice, n_sessions_80=args.n_sessions_80, n_sessions_90=args.n_sessions_90,
                          bias_direction=args.bias_direction)
    frm, to = args.from_cond, args.to_cond
    tag = lib.run_tag(args.species, frm, to, args.tag)
    init_args = (args.species, frm, to, spec.__dict__, grid)

    print(f"species={args.species}  step {frm} -> {to}  cohort: {spec}  |  grid: {grid}  |  seeds: {args.n_seeds}  |  "
          f"workers: {args.workers}  |  tag='{tag}'", flush=True)
    t0 = time.time()
    results = []
    if args.workers > 1:
        ctx = mp.get_context("spawn")
        with ctx.Pool(args.workers, initializer=_init_worker, initargs=init_args) as pool:
            for i, res in enumerate(pool.imap_unordered(_one_seed, range(args.n_seeds)), 1):
                results.append(res)
                if i % 20 == 0:
                    print(f"  {i}/{args.n_seeds} seeds ({time.time() - t0:.0f}s)", flush=True)
    else:
        _init_worker(*init_args)
        for i, seed in enumerate(range(args.n_seeds), 1):
            results.append(_one_seed(seed))
            if i % 20 == 0:
                print(f"  {i}/{args.n_seeds} seeds ({time.time() - t0:.0f}s)", flush=True)
    wall = time.time() - t0

    per_seed = pd.concat([r[0] for r in results], ignore_index=True).sort_values(["delta", "seed", "readout"])
    per_id = pd.concat([r[1] for r in results], ignore_index=True).sort_values(["delta", "seed", "id", "readout"])
    summary = lib.detection_summary(per_seed)

    per_seed.to_csv(os.path.join(HERE, f"sweep_per_seed{tag}.csv"), index=False)
    per_id.to_csv(os.path.join(HERE, f"sweep_per_mouse{tag}.csv"), index=False)
    summary.to_csv(os.path.join(HERE, f"sweep_summary{tag}.csv"), index=False)
    with open(os.path.join(HERE, f"sweep_meta{tag}.json"), "w") as f:
        json.dump(dict(species=args.species, from_cond=frm, to_cond=to, spec=spec.__dict__, delta_grid=grid,
                       n_seeds=args.n_seeds, threshold_set=lib.THRESHOLD_SET, k_lags=lib.K_LAGS,
                       base_seed=lib.BASE_SEED, wall_seconds=wall), f, indent=2)

    print(f"\ndone in {wall:.0f}s")
    for readout in ("occupancy:Bias_Total", "occupancy:Exploitation", "occupancy:Directed Exploration", "lr:bias"):
        s = summary[summary["readout"] == readout][["delta", "power_ttest", "power_wilcoxon", "mean_of_mean_delta", "auc_vs_null"]]
        print(f"\n[{readout}]  MDE(power>=0.8, t-test) = {lib.minimum_detectable_delta(summary, readout):.3f}")
        print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
