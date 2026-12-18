#!/usr/bin/env python3
"""SB-A figure: RMST by product count, both learners side by side."""
import os, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = os.path.expanduser("~/Documents/rl/results_SBA")
SC = json.load(open(os.path.join(RES, "scores_SBA.json")))
CR = SC["cross_learner"]
INK, MUTED = "#1a1f29", "#7a8294"
GCOL = {2: "#1baf7a", 4: "#d9a520", 12: "#2a78d6"}
ORDER = ["E6-P", "E6-0", "E6-0-ReLU", "E1-5", "E1-0", "E1-0-ReLU", "E1-D", "E1-P"]
NAME = {"E6-P": "sixth harmonic, invariance imposed", "E6-0": "sixth harmonic",
        "E6-0-ReLU": "sixth harmonic (ReLU)", "E1-5": "fifth harmonic",
        "E1-0": "raw encoding", "E1-0-ReLU": "raw encoding (ReLU)",
        "E1-D": "raw, duplicated channels", "E1-P": "raw, invariance imposed"}

fig, ax = plt.subplots(figsize=(9.2, 5.6))
ys = list(range(len(ORDER)))[::-1]
for y, a in zip(ys, ORDER):
    o = SC["arms"][a]; c = GCOL[o["n_products"]]
    lo, hi = o["rmst_ci"]
    ax.plot([lo, hi], [y + 0.16, y + 0.16], color=c, lw=3.0, solid_capstyle="round")
    ax.plot([o["rmst"]], [y + 0.16], "o", color=c, ms=7.5)
    if a in CR:                      # the program-SAC counterpart, same arm
        p = CR[a]["prog_rmst"]
        ax.plot([p], [y - 0.16], "s", color=c, ms=6.5, mfc="none", mew=1.8)
        nm = CR[a]["prog_mastered"]
        if nm < 10:
            ax.text(p - 900, y - 0.16, f"{10-nm}/10 censored", va="center",
                    ha="right", fontsize=7.8, color=MUTED)
ax.set_yticks(ys); ax.set_yticklabels([NAME[a] for a in ORDER], fontsize=9.5)
ax.set_xlabel("restricted mean time to mastery (environment steps)", fontsize=10.5)
ax.set_xlim(0, 67000)
ax.axvline(60000, color="#c9cfd8", lw=1.0, ls=(0, (3, 3)))
ax.text(60700, len(ORDER) - 0.75, "budget", ha="left", fontsize=8, color=MUTED)
for n, lab in [(2, "2 products"), (4, "4 products"), (12, "12 products")]:
    ax.plot([], [], color=GCOL[n], lw=3.0, label=lab)
ax.plot([], [], "o", color=INK, ms=7, label="Stable-Baselines3 SAC")
ax.plot([], [], "s", color=INK, ms=6.5, mfc="none", mew=1.8, label="the program's SAC")
ax.legend(fontsize=9, frameon=False, loc="lower center", ncol=3,
          bbox_to_anchor=(0.42, -0.36))
ax.grid(color="#eef0f4", axis="x"); ax.set_axisbelow(True)
ax.tick_params(labelsize=9)
for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
fig.subplots_adjust(left=0.285, right=0.985, top=0.97, bottom=0.30)
fig.savefig(os.path.join(RES, "figure_rmst_two_learners.png"), dpi=175)
print("[fig] figure_rmst_two_learners.png")
