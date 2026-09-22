"""Standalone script: fits the sticky Q-learning model (rp.fit_sticky_model,
10 restarts, L-BFGS-B) per animal/mouse x condition, 90-10 and 80-20 only
(100-0 excluded per spec). Pure-Python NLL loop over tens of thousands of
trials x 10 restarts x 16 (animal/mouse, condition) groups takes ~11
minutes total -- run once here rather than inside the notebook, which
would otherwise re-pay that cost on every notebook rebuild. The notebook
loads rl_fits_marmoset_9010_8020.csv / rl_fits_mouse_9010_8020.csv, which
this script writes.
"""
import sys
import time

sys.path.insert(0, ".")
import lib  # noqa: E402


def main():
    t0 = time.time()
    df_m, oob_m = lib.load_marmoset_classified("marmoset")
    df_mo, missing_mo = lib.load_mouse_classified("marmoset")
    print(f"Loaded marmoset ({len(df_m):,} trials, excluded out-of-cohort {oob_m}) "
          f"and mouse ({len(df_mo):,} trials, missing {missing_mo}) in {time.time()-t0:.1f}s")

    t0 = time.time()
    fits_m = lib.fit_sticky_by_id_condition(df_m, "Animal_Name", "prob_Condition", ["90-10", "80-20"])
    fits_m.to_csv("rl_fits_marmoset_9010_8020.csv", index=False)
    print(f"Marmoset RL fits done in {time.time()-t0:.1f}s -> rl_fits_marmoset_9010_8020.csv")
    print(fits_m.round(4).to_string(index=False))

    t0 = time.time()
    fits_mo = lib.fit_sticky_by_id_condition(df_mo, "Mouse", "Condition", ["90-10", "80-20"])
    fits_mo.to_csv("rl_fits_mouse_9010_8020.csv", index=False)
    print(f"Mouse RL fits done in {time.time()-t0:.1f}s -> rl_fits_mouse_9010_8020.csv")
    print(fits_mo.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
