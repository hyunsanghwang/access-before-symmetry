"""The channel-curve figure: the critic mix intervention at w=1.

Reads results/DMC10/figure_channel_curve.csv (one row per run: lambda,
seed, reach, success, W1, return) and writes channel_curve.pdf next to
this script: per-run final reach with cell means (left) and critic yaw
content W_1 on a log scale with cell medians (right), against the mix
lambda.
"""
import csv
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "..", "results", "DMC10", "figure_channel_curve.csv")
OUT = os.path.join(HERE, "channel_curve.pdf")

rows = list(csv.DictReader(open(CSV)))
lam = np.array([float(r["lambda"]) for r in rows])
reach = np.array([float(r["reach"]) for r in rows])
w1 = np.array([float(r["W1"]) for r in rows])
L = sorted(set(lam))
rmean = [reach[lam == l].mean() for l in L]
wmed = [np.median(w1[lam == l]) for l in L]
print("cell mean reach:", [round(v, 3) for v in rmean])
print("cell median W1:", ["%.3g" % v for v in wmed])

BLUE, GRAY, INK = "#2456a8", "#9aa2ad", "#30363d"
plt.rcParams.update({
    "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5, "axes.edgecolor": INK, "axes.linewidth": 0.6,
    "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK,
    "font.family": "serif", "mathtext.fontset": "cm",
})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.3, 1.55))
rng = np.random.default_rng(0)
for ax, y, m, lab in ((a1, reach, rmean, "final reach"),
                      (a2, w1, wmed, "critic yaw content $W_1$")):
    jx = lam + rng.uniform(-0.018, 0.018, len(lam))
    ax.scatter(jx, y, s=7, color=GRAY, edgecolors="none", zorder=2)
    ax.plot(L, m, "-o", color=BLUE, lw=1.4, ms=3.2, zorder=3)
    ax.set_xlabel(r"$\lambda$")
    ax.set_ylabel(lab)
    ax.set_xticks(L)
    ax.set_xticklabels(["0", ".25", ".5", ".75", "1"])
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e4e7ea", lw=0.5, zorder=0)
a1.set_ylim(0, 1.02)
a2.set_yscale("log")
a2.set_ylim(1e-11, 5e3)
fig.tight_layout(pad=0.4)
fig.savefig(OUT)
print("wrote", OUT)
