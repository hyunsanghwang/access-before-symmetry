#!/usr/bin/env python3
"""DM-C7 Part A: the lift x imposition interaction. Read-only; nothing is
trained and nothing is re-run.

Interaction = (E6-P - E6-0) - (E1-P - E1-0). On the arm it is measured on
final success and on AUC (higher is better). On the torus it is measured on
RMST (LOWER is better), so a negative interaction there means the same thing
as a positive one on the arm: imposition helps more when lifted.
"""
import os, csv, json
import numpy as np

R = os.path.expanduser("~/Documents/rl")
OUT = os.path.join(R, "results_DMC7")
os.makedirs(OUT, exist_ok=True)
NB, GEN = 10000, 20261018
ARMS = ["E1-0", "E6-0", "E1-P", "E6-P"]


def ci(v):
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


# ---------------- the arm (DM-C6) ----------------
C6 = json.load(open(os.path.join(R, "results_DMC6/scores_DMC6.json")))
rng = np.random.default_rng(GEN)
arm = {}
for metric in ["final_success", "auc_success"]:
    per = {a: np.array(C6["arms"][a][metric]["per_seed"]) for a in ARMS}
    n = len(per["E1-0"])
    B = {a: per[a][rng.integers(0, n, size=(NB, n))].mean(1) for a in ARMS}
    inter = (B["E6-P"] - B["E6-0"]) - (B["E1-P"] - B["E1-0"])
    pt = ((per["E6-P"].mean() - per["E6-0"].mean())
          - (per["E1-P"].mean() - per["E1-0"].mean()))
    arm[metric] = dict(interaction=float(pt), ci=ci(inter),
                       simple_lifted=float(per["E6-P"].mean() - per["E6-0"].mean()),
                       simple_raw=float(per["E1-P"].mean() - per["E1-0"].mean()),
                       excludes_0=bool(ci(inter)[0] > 0 or ci(inter)[1] < 0))

# ---------------- the torus, RMST, both learners ----------------
TAU, SNAP, NS = 60000, 500, 10
STEPS = np.arange(SNAP, TAU + 1, SNAP)
SRC = {"learner A (SB3)": (os.path.join(R, "results_SBA"),
                           {a: a.replace("-", "_") for a in ARMS}),
       "learner B (program SAC)": (None,
                                   {"E1-0": (os.path.join(R, "results_DMA2"), "E1_0"),
                                    "E6-0": (os.path.join(R, "results_DMA2"), "E6_0"),
                                    "E1-P": (os.path.join(R, "results_DMA2"), "E1_P"),
                                    "E6-P": (os.path.join(R, "results_DMA2"), "E6_P")})}


def times(d, tag):
    T, C_ = [], []
    for s in range(NS):
        r = list(csv.DictReader(open(os.path.join(d, f"snaps_{tag}_s{s}.csv"))))
        st = np.array([int(float(x["step"])) for x in r])
        v = np.array([float(x["success"]) for x in r])
        h = np.flatnonzero(v >= 0.90)
        T.append(st[h[0]] if h.size else TAU); C_.append(0 if h.size else 1)
    return np.array(T), np.array(C_)


def rmst(T, C_):
    s, out, n = 1.0, [], len(T)
    for t in STEPS:
        d = int(np.sum((T == t) & (C_ == 0)))
        if n > 0 and d > 0:
            s *= 1 - d / n
        out.append(s); n -= int(np.sum(T == t))
    S = np.array(out)
    return float(np.sum(np.concatenate([[1.0], S[:-1]]) * SNAP))


torus = {}
for name, (base, m) in SRC.items():
    TT = {}
    for a in ARMS:
        d, tag = (base, m[a]) if base else m[a]
        TT[a] = times(d, tag)
    rng2 = np.random.default_rng(GEN)
    IDX = {a: rng2.integers(0, NS, size=(NB, NS)) for a in ARMS}
    B = {a: np.array([rmst(TT[a][0][i], TT[a][1][i]) for i in IDX[a]]) for a in ARMS}
    P = {a: rmst(*TT[a]) for a in ARMS}
    inter = (B["E6-P"] - B["E6-0"]) - (B["E1-P"] - B["E1-0"])
    pt = (P["E6-P"] - P["E6-0"]) - (P["E1-P"] - P["E1-0"])
    torus[name] = dict(rmst={a: P[a] for a in ARMS}, interaction=float(pt),
                       ci=ci(inter),
                       simple_lifted=float(P["E6-P"] - P["E6-0"]),
                       simple_raw=float(P["E1-P"] - P["E1-0"]),
                       excludes_0=bool(ci(inter)[0] > 0 or ci(inter)[1] < 0),
                       note="RMST: lower is better, so a NEGATIVE interaction "
                            "means imposition helps more when lifted")

rec = dict(definition="(E6-P - E6-0) - (E1-P - E1-0)",
           bootstrap=dict(resamples=NB, unit="seed", seed=GEN,
                          note="arms resampled independently"),
           arm_DMC6=arm, torus=torus)
json.dump(rec, open(os.path.join(OUT, "partA_interaction.json"), "w"), indent=1)

print("ARM (DM-C6), higher is better:")
for k, v in arm.items():
    print(f"  {k:14} interaction {v['interaction']:+.4f}  CI [{v['ci'][0]:+.4f},{v['ci'][1]:+.4f}]"
          f"   (lifted {v['simple_lifted']:+.4f}, raw {v['simple_raw']:+.4f})")
print("\nTORUS, RMST steps, LOWER is better:")
for k, v in torus.items():
    print(f"  {k:24} interaction {v['interaction']:+.0f}  CI [{v['ci'][0]:+.0f},{v['ci'][1]:+.0f}]"
          f"   (lifted {v['simple_lifted']:+.0f}, raw {v['simple_raw']:+.0f})")
