"""Section 3, point 3 -- aging fingerprints vs serum biology (thyroid / inflammation ELISA, 37 mice).

Summary first, grid second (the user has asked for test counts to be stated up front):
  PRIMARY (3 tests, Holm): PC1 of the fingerprint (z-scored age slopes of the 12 most reliable measures) vs
      log2 Hr, the inflammation score and the thyroid-target score, as partial Spearman correlations adjusted
      for age at blood collection and sex.
  SECONDARY (exploratory, FDR-BH): 12 measure slopes x 7 markers, same partial Spearman.
Figure S3_17: PC1 loadings | PC1 vs each primary marker | secondary grid.
"""
from __future__ import annotations
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import poster_style as ps
ps.apply()
SEC = HERE / "section3_lifespan"; FIG, CACHE = SEC / "figures", SEC / "cache"
THY = Path("/Users/kevinmastro/Documents/Github/thyroid_aging_behavior")

slopes = pd.read_csv(CACHE / "individual_slopes_per_mouse.csv").set_index("Mouse")
screen = pd.read_csv(CACHE / "individual_measure_screen.csv")
HEAT = screen.loc[screen.selected, "measure"].tolist()[:12]
at = pd.read_csv(THY / "data/processed/animal_table.csv")
MARKERS = ["Hr", "Thrsp", "Il1b", "Tnf", "Dio1", "fT3", "fT4"]
at = at.set_index("animal")[["sex", "age_at_collection_wk", "collection_batch", "cohort", "inflammation_score", "th_target_score"] + [f"log2_{m}" for m in MARKERS]]
Z = slopes[HEAT].dropna()
Zs = (Z - Z.mean()) / Z.std()
# PCA on all fingerprinted mice (64), then restrict to the ELISA mice
U, S, Vt = np.linalg.svd(Zs.to_numpy() - 0, full_matrices=False)
load = pd.Series(Vt[0], index=HEAT); scores = pd.Series(U[:, 0] * S[0], index=Zs.index, name="PC1")
if load["accuracy"] < 0: load, scores = -load, -scores   # orient so PC1 = "accuracy rises with age"
var1 = S[0] ** 2 / (S ** 2).sum()
d = pd.concat([scores, Zs], axis=1).join(at, how="inner")
d = d.dropna(subset=["age_at_collection_wk", "sex"])
print(f"fingerprint mice {len(Zs)}, with ELISA {len(d)} ({d.sex.value_counts().to_dict()}, cohorts {d.cohort.value_counts().to_dict()}); PC1 var {var1:.2f}")
print("PC1 loadings:", load.round(2).to_dict())

def partial_spearman(x, y, cov):
    ok = x.notna() & y.notna() & cov.notna().all(axis=1)
    if ok.sum() < 8: return np.nan, np.nan, int(ok.sum())
    X = np.column_stack([np.ones(ok.sum()), cov[ok].to_numpy(float)])
    rx = x[ok] - X @ np.linalg.lstsq(X, x[ok], rcond=None)[0]; ry = y[ok] - X @ np.linalg.lstsq(X, y[ok], rcond=None)[0]
    rho, p = stats.spearmanr(rx, ry); return rho, p, int(ok.sum())

cov = pd.DataFrame({"age": d.age_at_collection_wk, "male": (d.sex == "M").astype(float)})
PRIMARY = [("log2_Hr", "Hr (log2)"), ("inflammation_score", "inflammation score"), ("th_target_score", "thyroid-target score")]
prim = []
for col, lab in PRIMARY:
    rho, p, n = partial_spearman(d["PC1"], d[col], cov); prim.append({"marker": lab, "rho": rho, "p": p, "n": n})
P = pd.DataFrame(prim); P["p_holm"] = multipletests(P.p.fillna(1), method="holm")[1]
print(P.round(3).to_string(index=False))
sec = []
for m in HEAT:
    for mk in MARKERS:
        rho, p, n = partial_spearman(d[m], d[f"log2_{mk}"], cov); sec.append({"measure": m, "marker": mk, "rho": rho, "p": p, "n": n})
Sg = pd.DataFrame(sec); Sg["q_fdr"] = multipletests(Sg.p.fillna(1), method="fdr_bh")[1]
P.to_csv(CACHE / "fingerprint_biology_primary.csv", index=False); Sg.to_csv(CACHE / "fingerprint_biology_secondary_grid.csv", index=False)
print("secondary grid: tests", len(Sg), "| min q", round(Sg.q_fdr.min(), 3), "| nominal p<0.05:", int((Sg.p < 0.05).sum()), "(expected by chance ~", round(0.05 * len(Sg), 1), ")")
print(Sg.sort_values("p").head(6).round(3).to_string(index=False))

fig = plt.figure(figsize=(15, 7.6)); gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 0.9, 1.5], wspace=0.75)
ax = fig.add_subplot(gs[0]); ll = load.sort_values(); yy = np.arange(len(ll))
ax.barh(yy, ll.values, color=[ps.SPECIES_COLORS["mouse"] if v > 0 else ps.SEX_COLORS["F"] for v in ll.values])
ax.set_yticks(yy); ax.set_yticklabels(ll.index, fontsize=ps.FS_TICK - 2); ax.axvline(0, color=ps.DARK, lw=1)
ax.set_xlabel("PC1 loading"); ax.set_title(f"PC1 loadings ({var1:.0%} var.)", fontsize=ps.FS_LABEL - 2, pad=8)
ax = fig.add_subplot(gs[1])
for sx in ["M", "F"]:
    g = d[d.sex == sx]; ax.scatter(g["log2_Hr"], g["PC1"], s=70, color=ps.SEX_COLORS[sx], alpha=0.8, linewidths=0)
r0 = P.iloc[0]; ax.text(0.97, 0.03, f"n = {int(r0.n)}", transform=ax.transAxes, va="bottom", ha="right", fontsize=ps.FS_ANNOT - 3)
ax.set_xlabel("serum Hr (log2)"); ax.set_ylabel("fingerprint PC1 score"); ax.set_title(f"PC1 vs Hr (primary)\npartial ρ = {r0.rho:+.2f}, p = {r0.p:.2f}", fontsize=ps.FS_LABEL - 2, pad=8)
ax.legend(handles=[Line2D([], [], marker="o", ls="none", ms=9, color=ps.SEX_COLORS[s], label={"M": "Male", "F": "Female"}[s]) for s in ["M", "F"]], loc="upper right", bbox_to_anchor=(1.0, 1.0), fontsize=ps.FS_TICK - 3, handlelength=1.0)
ax = fig.add_subplot(gs[2]); G = Sg.pivot(index="measure", columns="marker", values="rho").loc[HEAT, MARKERS]
im = ax.imshow(G.to_numpy(), cmap="RdBu_r", vmin=-0.6, vmax=0.6, aspect="auto")
ax.set_xticks(range(len(MARKERS))); ax.set_xticklabels(MARKERS, rotation=45, ha="right", fontsize=ps.FS_TICK - 2)
ax.yaxis.tick_right(); ax.set_yticks(range(len(HEAT))); ax.set_yticklabels(HEAT, fontsize=ps.FS_TICK - 3)
for i, m in enumerate(HEAT):
    for j, mk in enumerate(MARKERS):
        row = Sg[(Sg.measure == m) & (Sg.marker == mk)].iloc[0]
        if row.q_fdr < 0.1: ax.text(j, i, "*", ha="center", va="center", fontsize=22, color="black")
cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02, location="left"); cb.set_label("partial Spearman ρ", fontsize=ps.FS_TICK)
ax.set_title(f"Exploratory grid\n({len(Sg)} tests, * FDR q < 0.1)", fontsize=ps.FS_LABEL - 2, pad=8)
fig.suptitle(f"Aging fingerprints vs serum markers ({len(d)} mice with ELISA; adjusted for age at collection and sex)", y=1.0, fontsize=ps.FS_TITLE - 2)
fig.tight_layout(rect=[0, 0, 1, 0.95])
p17 = ps.save(fig, FIG / "S3_17_fingerprint_vs_biology.svg"); plt.close(fig); ps.assert_text_is_text(p17); print("saved", p17.name)
man = {"scripts": [str(HERE / "build_section3_fingerprint_biology.py")], "not_built": [], "notes": "fingerprint x biology",
       "figures": [{"id": "S3_17", "file": str(p17), "title": "Aging fingerprints vs serum biology", "size_in": "13 x 7.4",
                    "description": "PC1 of the fingerprint (z-scored age slopes, 12 measures) with loadings; PC1 vs serum Hr (primary); exploratory grid of measure slopes x log2 markers, partial Spearman adjusted for age at collection and sex.",
                    "data_sources": [str(CACHE / "individual_slopes_per_mouse.csv"), str(THY / "data/processed/animal_table.csv")],
                    "key_numbers": [f"{r.marker}: partial rho {r.rho:+.2f}, p {r.p:.3f}, Holm {r.p_holm:.3f}, n {int(r.n)}" for _, r in P.iterrows()] +
                                   [f"secondary grid {len(Sg)} tests, min FDR q {Sg.q_fdr.min():.2f}, {int((Sg.p < 0.05).sum())} nominal p<0.05"],
                    "caveats": ["ELISA markers were measured at the end of life, after the behaviour; collection batch is confounded with sex/cohort (thyroid repo decisions.md).",
                                "n is small (ELISA mice with >= 3 re-exposure blocks); treat as hypothesis-generating."]}]}
(SEC / "manifest_biology.json").write_text(json.dumps(man, indent=1, default=str))
