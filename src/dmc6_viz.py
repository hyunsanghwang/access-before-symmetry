#!/usr/bin/env python3
"""DM-C6 figure: success against practice, mean with 95% band, per arm."""
import os, csv, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = os.path.expanduser("~/Documents/rl/results_DMC6")
CFG = json.load(open(os.path.join(RES, "declared_DMC6.json")))
SC = json.load(open(os.path.join(RES, "scores_DMC6.json")))
TAU, SNAP, SEEDS = CFG["budget"], CFG["snapshot_every"], CFG["seeds"]
STEPS = np.arange(SNAP, TAU + 1, SNAP); EP = 150; X = STEPS / EP
INK, MUTED = "#1a1f29", "#7a8294"
ORDER = ["E6-0", "E6-P", "E1-0", "E1-D", "E1-P"]
NAME = {"E6-0": "told: the nut repeats every 60°",
        "E6-P": "told, and made to ignore which face",
        "E1-0": "standard observations",
        "E1-D": "standard, channels duplicated",
        "E1-P": "made to ignore which face, not told"}
COL = {"E6-0": "#1baf7a", "E6-P": "#8a63d2", "E1-0": "#2a78d6",
       "E1-D": "#d9a520", "E1-P": "#eb6834"}
DASH = {"E1-D": (0, (5, 3))}

def curves(arm):
    tag = arm.replace("-", "_")
    return np.array([[float(x["success"]) for x in csv.DictReader(
        open(os.path.join(RES, f"snaps_{tag}_s{s}.csv")))] for s in SEEDS])

rng = np.random.default_rng(99)
idx = rng.integers(0, len(SEEDS), size=(10000, len(SEEDS)))
fig, ax = plt.subplots(figsize=(8.6, 5.9))
for a in ORDER:
    S = curves(a); b = S[idx].mean(1)
    ax.fill_between(X, np.percentile(b, 2.5, 0), np.percentile(b, 97.5, 0),
                    color=COL[a], alpha=0.15, lw=0)
    ax.plot(X, S.mean(0), color=COL[a], lw=2.4, label=NAME[a], ls=DASH.get(a, "solid"))
ax.axhline(1/6, color=MUTED, lw=1.1, ls=(0, (4, 3)))
ax.text(TAU / EP, 1/6 + 0.012, "best a robot that ignores the nut's angle can do ",
        ha="right", va="bottom", fontsize=8.5, color=MUTED)
ax.set_xlabel("practice episodes", fontsize=11, color=INK)
ax.set_ylabel("how often it gets there AND lines up", fontsize=11, color=INK)
ax.set_xlim(0, TAU / EP); ax.set_ylim(-0.03, 1.02)
ax.set_yticks([0, 0.167, 0.25, 0.5, 0.75, 1.0])
ax.set_yticklabels(["never", "1 in 6", "1 in 4", "half", "3 in 4", "always"], fontsize=9)
ax.set_title("A simulated arm and a hex nut: eight training runs per version",
             fontsize=12.5, color=INK)
ax.legend(fontsize=9.5, frameon=False, loc="lower center", ncol=2,
          bbox_to_anchor=(0.5, -0.38))
ax.grid(color="#eef0f4"); ax.set_axisbelow(True)
ax.tick_params(colors=MUTED, labelsize=9)
for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
for sp in ax.spines.values(): sp.set_color("#d8dce4")
fig.subplots_adjust(left=0.115, right=0.975, top=0.925, bottom=0.29)
fig.savefig(os.path.join(RES, "figure_success_bands.png"), dpi=170)
print("[fig] figure_success_bands.png")
