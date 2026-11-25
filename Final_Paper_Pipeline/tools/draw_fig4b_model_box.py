"""Figure 4b: the Q-learning model with a choice kernel, as vector art (25 Nov 2026).

Replaces the 300-dpi crop of the submitted box (Fig4b_model_from_submitted.png, kept). The equations follow the
revised Results (per-action form, letter v5 reply to Reviewer 1 methods comment 6) and the fitted model in
src/behavior_metrics/rl_model_comparison.py: logit P(right) = beta*(Q_right - Q_left) + kappa*stick, stick = +1 after
a right choice and -1 after a left choice. Same size as the submitted box (3.40 x 3.38 in).

Usage (from Final_Paper_Pipeline/): python tools/draw_fig4b_model_box.py
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = os.path.join(os.path.dirname(__file__), "..", "outputs", "figures", "Fig4", "Fig4b_model_box.svg")
W, H = 3.40, 3.38
plt.rcParams.update({"svg.fonttype": "none", "font.family": "Arial"})

LINES = [  # (text, kind)
    ("Q-Learning Model with Choice Kernel", "title"),
    ("Value update (chosen action a):", "head"),
    ("Q(a, t+1) = Q(a, t) + α · [R(t) − Q(a, t)]", "eq"),
    ("Q(unchosen, t+1) = Q(unchosen, t)", "eq"),
    ("Choice kernel:", "head"),
    ("C(a, t) = 1 if a was chosen on trial t − 1, else 0", "eq"),
    ("Decision variable:", "head"),
    ("V(a, t) = β · Q(a, t) + κ · C(a, t)", "eq"),
    ("Choice probability (softmax):", "head"),
    ("P(a, t) = exp V(a, t) / [exp V(left, t) + exp V(right, t)]", "eq"),
    ("logit P(right, t) = β · [Q(right, t) − Q(left, t)] ± κ", "eq"),
    ("(+κ after a right choice, −κ after a left choice)", "note"),
    ("Parameters:", "head"),
    ("α = learning rate", "eq"),
    ("β = inverse temperature", "eq"),
    ("κ = choice-kernel weight (> 0 repeat, < 0 alternate)", "eq"),
]
STYLE = {"title": dict(size=8.5, weight="bold", x=W / 2, ha="center", gap=0.30),
         "head": dict(size=8.0, weight="normal", x=0.18, ha="left", gap=0.20),
         "eq": dict(size=7.3, weight="normal", x=0.30, ha="left", gap=0.158),
         "note": dict(size=6.8, weight="normal", x=0.30, ha="left", gap=0.158, color="0.35")}

fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
ax.add_patch(FancyBboxPatch((0.05, 0.05), W - 0.10, H - 0.10, boxstyle="round,pad=0,rounding_size=0.16",
                            facecolor="#FBF4E8", edgecolor="#B5B5B5", linewidth=1.0))
y = H - 0.30
prev = None
for text, kind in LINES:
    s = STYLE[kind]
    if prev is not None:
        y -= s["gap"] + (0.05 if kind == "head" else 0.0)
    ax.text(s["x"], y, text, fontsize=s["size"], fontweight=s["weight"], ha=s["ha"], va="center",
            color=s.get("color", "black"))
    prev = kind
assert y > 0.12, f"text runs past the box ({y:.2f} in)"
fig.savefig(OUT, transparent=True)
print(OUT, f"lowest line at {y:.2f} in")
