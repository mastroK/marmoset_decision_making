"""Wireframe of the 48 x 36 in poster: real figure previews placed at planned positions.

Edit LAYOUT (column -> rows -> figure ids) and HEADLINES, then run; prints column heights so overflow is obvious.
Output: POSTER_MOCKUP.png (not an SVG on purpose: it embeds rasters and is a planning aid, not a poster asset).
"""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

HERE = Path(__file__).resolve().parent
W_IN, H_IN, DPI = 48.0, 36.0, 40
MARGIN, GUTTER, GAP = 1.0, 0.67, 0.45
TITLE_H = 4.3                      # title band height (in)
HEAD_H = 1.1                       # section header bar height
CAP_H = 0.9                        # headline sentence above each panel
MARMOSET, MOUSE, LIFE, DARK, GREY = "#5B2C6F", "#0E6655", "#1F618D", "#2C3E50", "#7f8c8d"

PNG = {"_".join(p.stem.split("_")[:2]): p for p in HERE.glob("section*/figures/S*.png")}
ASPECT = {k: Image.open(v).size[0] / Image.open(v).size[1] for k, v in PNG.items()}

HEADLINES = {
    "S1_01": "Marmosets progress from visual discrimination to a probabilistic two-armed bandit",
    "S1_03": "One session cycles through exploitation, exploration and side-bias states",
    "S1_04": "States are defined from rolling accuracy, switching and side preference",
    "S1_07a": "Win-stay / lose-switch differ by state",
    "S1_08": "State transitions are structured",
    "S1_10": "Uncertainty pulls marmosets out of Exploitation into exploration",
    "S2_02": "The identical classifier labels mouse sessions",
    "S2_03": "K-means recovers the same five states in mice",
    "S2_04": "Both species exploit less as reward probability falls",
    "S2_05": "Exploitation falls at every uncertainty step, in every arm",
    "S3_01": "155 mice followed across the lifespan",
    "S3_02": "The same mouse, young and old",
    "S3_03": "Population-average state occupancy is flat across age ...",
    "S3_13": "... because age and practice cancel. At fixed exposure, older mice are less accurate, more biased and follow reward less",
    "S3_15": "The state shifts are the accuracy loss relabeled; the policy change is real",
    "S3_14": "Matched exposure isolates age; matched age isolates practice",
    "S3_10": "Each mouse's age slope is reproducible (odd vs even blocks)",
    "S3_11": "Every mouse has its own aging fingerprint; fingerprints cluster by cohort, not sex",
}

LAYOUT = [
    dict(title="1  Five strategic states in marmosets", color=MARMOSET,
         rows=[["S1_01"], ["S1_03"],
               dict(text="States from 5-trial rolling windows: Exploitation (accurate, no switching); Directed and Random "
                         "Exploration (switching after losses vs regardless of outcome); Left / Right Bias (one side, any outcome).", h=2.0),
               ["S1_07a", "S1_08"], ["S1_10"]]),
    dict(title="2  The same classifier in mice", color=MOUSE,
         rows=[["S2_02"], ["S2_04"], ["S2_05"],
               dict(text="What transfers: the five states, their k-means structure (S2_03, not shown) and the loss of "
                         "Exploitation with uncertainty.\nWhat does not: where the lost Exploitation goes (marmosets explore, mice go "
                         "biased) depends on the classifier and is left off.", h=3.0)]),
    dict(title="3  Mouse lifespan: age and practice cancel", color=LIFE,
         rows=[["S3_01", "S3_02"], ["S3_03"], ["S3_13"], ["S3_15"]]),
    dict(title="4  Each mouse ages on its own path", color=LIFE,
         rows=[["S3_14"], ["S3_10"], ["S3_11"],
               dict(text="Take-home\n"
                         "1. One classifier, five states, two species.\n"
                         "2. Lifespan averages are flat because aging (less accurate, more biased, weaker reward-following, "
                         "less win-stay) is offset by practice.\n"
                         "3. Aging is a policy change, not a state change: it survives accuracy adjustment and a frozen "
                         "young policy shows no age trend.\n"
                         "4. Individual trajectories are reliable and cluster by cohort, not sex or start age.\n"
                         "5. Predictions for the next cohorts are pre-registered.", h=5.4)]),
]

n_col = len(LAYOUT)
COL_W = (W_IN - 2 * MARGIN - GUTTER * (n_col - 1)) / n_col

fig = plt.figure(figsize=(W_IN, H_IN), dpi=DPI)
fig.patch.set_facecolor("white")
ax0 = fig.add_axes([0, 0, 1, 1]); ax0.set_xlim(0, W_IN); ax0.set_ylim(H_IN, 0); ax0.axis("off")

# title band
ax0.add_patch(Rectangle((0, 0), W_IN, TITLE_H, color=DARK))
ax0.text(MARGIN, 1.55, "One classifier, two species, one lifespan: behavioural states in marmoset and mouse\n"
         "bandit play and what changes as a mouse ages", color="white", fontsize=60, weight="bold", va="center")
ax0.text(MARGIN, 3.4, "Authors / affiliations here", color="#D5DBDB", fontsize=30, va="center")
ax0.text(W_IN - MARGIN, 3.4, "48 x 36 in wireframe, figure previews at planned size", color="#D5DBDB",
         fontsize=22, va="center", ha="right")


def place_image(fid, x, y, w, h):
    ax = fig.add_axes([x / W_IN, 1 - (y + h) / H_IN, w / W_IN, h / H_IN])
    ax.imshow(Image.open(PNG[fid])); ax.axis("off")
    for s in ax.spines.values():
        s.set_visible(False)
    ax0.add_patch(Rectangle((x, y), w, h, fill=False, lw=1.2, ec="#BDC3C7"))
    ax0.text(x + w - 0.08, y + h - 0.1, fid, fontsize=16, color=GREY, ha="right", va="bottom",
             bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))


def wrap(s, width):
    out, line = [], ""
    for word in s.split():
        if len(line) + len(word) + 1 > width and line:
            out.append(line); line = word
        else:
            line = f"{line} {word}".strip()
    return "\n".join(out + [line])


def layout_column(col, ci, scale, draw):
    """Stack one column; image rows are shrunk by `scale` (<= 1) and centred. Returns the bottom y."""
    x0 = MARGIN + ci * (COL_W + GUTTER)
    y = TITLE_H + 0.6
    if draw:
        ax0.add_patch(Rectangle((x0, y), COL_W, HEAD_H, color=col["color"]))
        ax0.text(x0 + 0.25, y + HEAD_H / 2, col["title"], color="white", fontsize=30, weight="bold", va="center")
    y += HEAD_H + GAP
    for row in col["rows"]:
        if isinstance(row, dict):
            if draw:
                ax0.add_patch(Rectangle((x0, y), COL_W, row["h"], color="#F4F6F7", ec="#D5DBDB", lw=1.2))
                body = "\n".join(wrap(par, 78) for par in row["text"].split("\n"))
                ax0.text(x0 + 0.25, y + 0.25, body, fontsize=20, color=DARK, va="top", linespacing=1.3)
            y += row["h"] + GAP
            continue
        n = len(row)
        aspects = [ASPECT[f] for f in row]
        avail = (COL_W - GAP * (n - 1)) * scale
        row_h = avail / sum(aspects)               # equal-height packing
        widths = [a * row_h for a in aspects]
        x = x0 + (COL_W - (sum(widths) + GAP * (n - 1))) / 2
        caps = [wrap(HEADLINES[f], int(40 * w / COL_W) + 6) for f, w in zip(row, widths)]
        cap_h = CAP_H * max(c.count("\n") + 1 for c in caps) * 0.75 + 0.2
        for f, w, cap in zip(row, widths, caps):
            if draw:
                ax0.text(x + 0.05, y + 0.05, cap, fontsize=23, weight="bold", color=DARK, va="top", linespacing=1.15)
                place_image(f, x, y + cap_h, w, row_h)
            x += w + GAP
        y += cap_h + row_h + GAP
    return y - GAP


for ci, col in enumerate(LAYOUT):
    scale = 1.0
    while layout_column(col, ci, scale, draw=False) > H_IN - MARGIN and scale > 0.4:
        scale -= 0.01
    bottom = layout_column(col, ci, scale, draw=True)
    widest = COL_W * scale
    print(f"column {ci + 1}: figures scaled to {scale:.2f} (full-width panel = {widest:4.1f} in), bottom at {bottom:4.1f} in")

out = HERE / "POSTER_MOCKUP.png"
fig.savefig(out, dpi=DPI, facecolor="white")
print("wrote", out)
