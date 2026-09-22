"""Standalone script: session-level bootstrap (n=1000 resamples, seed
lib.SEED) of the 90-10 -> 80-20 occupancy delta, both species. Takes
several minutes (mouse sessions are large; resampling touches the full
trial table each draw) -- run once here rather than inside the notebook.
Writes bootstrap_group_{marmoset,mouse}.csv and
bootstrap_per_id_{marmoset,mouse}.csv, which the notebook loads.
"""
import sys
import time

sys.path.insert(0, ".")
import lib  # noqa: E402

STATE_COLS = lib.STATES_5 + ["Bias_Total"]
N_BOOT = 1000


def main():
    df_m, _ = lib.load_marmoset_classified("marmoset")
    df_mo, _ = lib.load_mouse_classified("marmoset")

    t0 = time.time()
    per_id_m, group_m, ids_m = lib.bootstrap_occupancy_delta(
        df_m, "Animal_Name", "Session_ID", "prob_Condition", "90-10", "80-20", STATE_COLS,
        n_boot=N_BOOT, seed=lib.SEED,
    )
    print(f"Marmoset bootstrap ({N_BOOT} draws) done in {time.time()-t0:.1f}s")
    group_m.to_csv("bootstrap_group_marmoset.csv", index=False)
    per_id_m.to_csv("bootstrap_per_id_marmoset.csv", index=False)
    print(group_m.round(4).to_string(index=False))

    t0 = time.time()
    per_id_mo, group_mo, ids_mo = lib.bootstrap_occupancy_delta(
        df_mo, "Mouse", "Session", "Condition", "90-10", "80-20", STATE_COLS,
        n_boot=N_BOOT, seed=lib.SEED,
    )
    print(f"Mouse bootstrap ({N_BOOT} draws) done in {time.time()-t0:.1f}s")
    group_mo.to_csv("bootstrap_group_mouse.csv", index=False)
    per_id_mo.to_csv("bootstrap_per_id_mouse.csv", index=False)
    print(group_mo.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
