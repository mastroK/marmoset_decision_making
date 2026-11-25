"""RA16 panel: learning rate (alpha) by schedule, animals vs the Q-learning refit of their frozen strategy."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .style import clean_axes, NULL_GREY
from ..io.source_data import record


def plot_ra16(real_alpha, sim_summary, schedules, fits_at, config, out_path):
    """real_alpha: animals x schedules; sim_summary: rows (fit_at, schedule, Animal_Name, alpha_mean)."""
    p = config["plotting"]; fs = p["fontsize"]; lw = p["line_width"]; ac = p["animal_colors"]
    real_alpha = real_alpha.rename_axis("Animal_Name")
    labels = [s.replace("-", "/") for s in schedules]
    fig, axes = plt.subplots(1, len(fits_at), figsize=(2.3 * len(fits_at), 2.0), sharey=True)
    axes = np.atleast_1d(axes)
    x = np.arange(len(schedules))
    rows = []
    for ax, fa in zip(axes, fits_at):
        for a in real_alpha.index:
            ax.plot(x, real_alpha.loc[a, schedules].values, "-o", color=ac.get(a, "#888"), ms=3, lw=0.8, alpha=0.8, zorder=3)
        ax.plot(x, real_alpha[schedules].mean().values, "-", color="black", lw=1.6, zorder=4, label="animals (mean)")
        s = sim_summary[sim_summary.fit_at == fa].pivot(index="Animal_Name", columns="schedule", values="alpha_mean")[schedules]
        m, se = s.mean(), s.sem()
        ax.fill_between(x, (m - 1.96 * se).values, (m + 1.96 * se).values, color=NULL_GREY, alpha=0.6, lw=0, zorder=1)
        ax.plot(x, m.values, "--D", color="#7a7a7a", ms=3.5, mfc="white", lw=1, zorder=2, label="frozen strategy, refitted")
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=fs - 1)
        ax.set_title(f"strategy fitted at {fa.replace('-', '/')}", fontsize=fs)
        ax.set_ylim(0.4, 1.05)
        clean_axes(ax); ax.tick_params(labelsize=fs - 1, length=p["tick_length"])
        rows.append(s.reset_index().melt(id_vars="Animal_Name", var_name="schedule", value_name="alpha_refit_mean").assign(fit_at=fa))
    axes[0].set_ylabel("learning rate (α)", fontsize=fs)
    axes[-1].legend(fontsize=fs - 2, frameon=False, loc="lower left")
    real_long = real_alpha[schedules].reset_index().melt(id_vars="Animal_Name", var_name="schedule", value_name="alpha_animal")
    record(out_path, pd.concat(rows, ignore_index=True).merge(real_long, on=["Animal_Name", "schedule"]),
           note="Learning rate of the sticky Q-learning model by schedule: alpha_animal = the animal's own fit (S7); "
                "alpha_refit_mean = mean over simulations of the refit to the animal's frozen history strategy (fitted at "
                "fit_at), simulated on the animal's own sessions at that schedule")
    fig.tight_layout(); fig.savefig(out_path, dpi=300, bbox_inches="tight"); plt.close(fig)
