"""Fit the Beron-style history logistic regression to every real (mouse,
condition) for 80-20 and 90-10, and record the real mice's own
80-20 -> 90-10 parameter step. Cached outputs the notebook reloads:
    theta_real_by_mouse_condition.csv   (long: mouse, condition, param, value, se, n, converged)
    theta_real_step_test.csv            (paired tests across mice on each parameter's 90-10 minus 80-20 delta)
    theta_real_step_deltas.csv          (the per-mouse deltas behind that test)
Fast (<1 s); kept as a script so every downstream file traces to one
explicit, re-runnable fit rather than an in-notebook side effect.
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    df_real = lib.load_real_mouse()
    theta_long = lib.fit_theta_by_id_condition(df_real)
    theta_long.to_csv(os.path.join(HERE, "theta_real_by_mouse_condition.csv"), index=False)
    print(f"{len(df_real):,} real trials; all fits converged: {theta_long['converged'].all()}")
    print(lib.theta_wide(theta_long).round(3).to_string(index=False))

    _, delta_df, test_df = lib.lr_step(df_real, directions=None)
    delta_df.to_csv(os.path.join(HERE, "theta_real_step_deltas.csv"), index=False)
    test_df.to_csv(os.path.join(HERE, "theta_real_step_test.csv"), index=False)
    print("\nREAL mice, LR parameter step 80-20 -> 90-10 (paired across mice):")
    print(test_df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
