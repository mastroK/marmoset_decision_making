"""RA10 plots: state persistence and the Q-value split against null pipelines."""
import numpy as np
import matplotlib.pyplot as plt

from .style import clean_axes, jitter, mean_with_error

NULL_STYLE = {"shuffle": ("#bdbdbd", "within-session shuffle"), "sticky": ("#8c8c8c", "Q-learning agent (fixed)"),
              "history": ("#4d4d4d", "history agent (frozen)")}


def plot_real_vs_nulls(real_long, null_summaries, value_col, states, colors, ylabel, title, out, ref=None, seed=0,
                       figsize=(3.4, 2.2)):
    """Per state: each null's across-animal mean (95% range over simulated data
    sets) as a grey bar, the animals' values as points and their mean +- SEM."""
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(figsize=figsize)
    nulls = [k for k in NULL_STYLE if k in null_summaries]
    off = np.linspace(-0.3, 0.05, len(nulls))
    for i, s in enumerate(states):
        for o, k in zip(off, nulls):
            row = null_summaries[k].set_index("state").loc[s]
            c, lab = NULL_STYLE[k]
            ax.plot([i + o, i + o], [row["null_lo95"], row["null_hi95"]], color=c, lw=3, solid_capstyle="butt",
                    label=lab if i == 0 else None)
            ax.plot(i + o, row["null_mean"], "o", color="white", mec=c, ms=2.5, mew=0.8)
        v = real_long.loc[real_long["state"] == s, value_col].dropna().to_numpy()
        ax.scatter(i + 0.25 + jitter(rng, len(v), 0.05), v, s=7, color=colors[s], alpha=0.7, lw=0, zorder=5)
        mean_with_error(ax, [i + 0.25], [v.mean()], [v.std(ddof=1) / np.sqrt(len(v))], colors=colors[s], width=0.18)
    if ref is not None:
        ax.axhline(ref, color="k", lw=0.5, ls=":")
    ax.set_xticks(range(len(states))); ax.set_xticklabels(states)
    ax.set_ylabel(ylabel); ax.set_title(title, fontsize=7)
    ax.legend(frameon=False, fontsize=5.5, loc="best")
    clean_axes(ax); fig.tight_layout(); fig.savefig(out); plt.close(fig)
    return out


def plot_psychometric(curve, states, colors, out, figsize=(2.3, 2.1)):
    """P(right) against Q_right - Q_left by previous-window state: mean +- SEM
    across animals per bin (bins with data from every animal)."""
    fig, ax = plt.subplots(figsize=figsize)
    n_an = curve["Animal_Name"].nunique()
    for s in states:
        c = curve[curve["state"] == s]
        g = c.groupby("qbin").agg(q=("q_mean", "mean"), m=("p_right", "mean"), se=("p_right", "sem"), n=("p_right", "size"))
        g = g[g["n"] == n_an]
        ax.errorbar(g["q"], g["m"], yerr=g["se"], color=colors[s], marker="o", ms=2.5, lw=0.9, capsize=0, label=s)
    ax.axhline(0.5, color="k", lw=0.4, ls=":"); ax.axvline(0, color="k", lw=0.4, ls=":")
    ax.set_xlabel(r"$Q_{right} - Q_{left}$"); ax.set_ylabel("P(right)"); ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=5.5, loc="upper left")
    clean_axes(ax); fig.tight_layout(); fig.savefig(out); plt.close(fig)
    return out


def plot_gap(real_gap, null_gap_by_kind, out, figsize=(1.9, 2.1), seed=0):
    """Exploitation minus Exploration slope: animals vs each null's 95% range."""
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(figsize=figsize)
    kinds = [k for k in NULL_STYLE if k in null_gap_by_kind and k != "shuffle"]
    for i, k in enumerate(kinds):
        v = null_gap_by_kind[k]
        c, lab = NULL_STYLE[k]
        lo, hi = np.nanpercentile(v, [2.5, 97.5])
        ax.plot([i, i], [lo, hi], color=c, lw=3, solid_capstyle="butt")
        ax.plot(i, np.nanmean(v), "o", color="white", mec=c, ms=2.5, mew=0.8)
    x = len(kinds)
    ax.scatter(x + jitter(rng, len(real_gap), 0.06), real_gap, s=7, color="k", alpha=0.7, lw=0, zorder=5)
    mean_with_error(ax, [x], [np.mean(real_gap)], [np.std(real_gap, ddof=1) / np.sqrt(len(real_gap))], colors="k", width=0.3)
    ax.axhline(0, color="k", lw=0.4, ls=":")
    ax.set_xticks(range(x + 1)); ax.set_xticklabels([k for k in kinds] + ["animals"], rotation=30, ha="right")
    ax.set_ylabel("slope gap\n(Exploitation - Exploration)")
    clean_axes(ax); fig.tight_layout(); fig.savefig(out); plt.close(fig)
    return out
