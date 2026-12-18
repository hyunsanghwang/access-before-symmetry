#!/usr/bin/env python3
"""DM-C9 inference. Metrics and bootstrap settings inherited from DM-C6:
final reach/success = mean of the last 5 snapshots; 10,000 resamples with the
SEED as the unit (each resampled seed contributes all four w values, so the
w-dependence within a seed is preserved); generator seed 20261019."""
import os, csv, json, itertools
import numpy as np
from scipy.stats import spearmanr

RES = os.path.expanduser("~/Documents/rl/results_DMC9")
CFG = json.load(open(os.path.join(RES, "declared_DMC9.json")))
WS, SEEDS, ARMS = CFG["w_values"], CFG["seeds"], CFG["arms"]
NB, GEN, WIN = 10000, CFG["inference"]["generator_seed"], 5


def wtag(w):
    return f"w{str(w).replace('.', 'p')}"


def load(arm, w, seed):
    tag = f"{arm.replace('-', '_')}_{wtag(w)}_s{seed}"
    r = list(csv.DictReader(open(os.path.join(RES, f"snaps_{tag}.csv"))))
    return (np.array([float(x["reach_success"]) for x in r]),
            np.array([float(x["success"]) for x in r]),
            np.array([float(x["base_return"]) for x in r]),
            np.array([float(x["W1_Z6"]) for x in r]))


D = {(a, w, s): load(a, w, s) for a in ARMS for w in WS for s in SEEDS}
fin = {k: dict(reach=v[0][-WIN:].mean(), success=v[1][-WIN:].mean(),
               ret=v[2][-WIN:].mean(), W1=v[3][-WIN:].mean())
       for k, v in D.items()}

rng = np.random.default_rng(GEN)
IDX = rng.integers(0, len(SEEDS), size=(NB, len(SEEDS)))


def ci(v):
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def rho_arm(arm, seeds):
    x = [w for s in seeds for w in WS]
    y = [fin[(arm, w, SEEDS[s])]["reach"] for s in seeds for w in WS]
    return spearmanr(x, y).statistic


def slope_arm(arm, seeds):
    x = np.array([w for s in seeds for w in WS], float)
    y = np.array([fin[(arm, w, SEEDS[s])]["reach"] for s in seeds for w in WS])
    return float(np.polyfit(x, y, 1)[0])


out = dict(n_runs=len(D), w_values=WS, seeds=SEEDS,
           bootstrap=dict(resamples=NB, unit="seed", seed=GEN), cells={}, scores={})
for a in ARMS:
    for w in WS:
        r = [fin[(a, w, s)]["reach"] for s in SEEDS]
        su = [fin[(a, w, s)]["success"] for s in SEEDS]
        w1 = [fin[(a, w, s)]["W1"] for s in SEEDS]
        out["cells"][f"{a}|{w}"] = dict(
            reach_mean=float(np.mean(r)), reach_per_seed=[float(x) for x in r],
            success_mean=float(np.mean(su)), W1_mean=float(np.mean(w1)))

# ---- I-1: reach decreases with w, per unconstrained arm ----
i1 = {}
for a in ["E1-0", "E6-0"]:
    pt = rho_arm(a, range(len(SEEDS)))
    bs = np.array([rho_arm(a, idx) for idx in IDX])
    i1[a] = dict(spearman=float(pt), ci=ci(bs),
                 passed=bool(pt < 0 and ci(bs)[1] < 0))
out["scores"]["I-1"] = dict(**i1, passed=bool(all(v["passed"] for v in i1.values())),
                            criterion="Spearman(reach, w) < 0 with CI excluding 0, "
                                      "for E1-0 and E6-0")

# ---- I-2: E6-P's slope flatter than E6-0's ----
s_p, s_0 = slope_arm("E6-P", range(len(SEEDS))), slope_arm("E6-0", range(len(SEEDS)))
bs = np.array([slope_arm("E6-P", i) - slope_arm("E6-0", i) for i in IDX])
out["scores"]["I-2"] = dict(slope_E6_P=s_p, slope_E6_0=s_0, diff=float(s_p - s_0),
                            ci=ci(bs), passed=bool(ci(bs)[0] > 0 or ci(bs)[1] < 0),
                            criterion="bootstrap CI of (slope E6-P - slope E6-0) "
                                      "excluding 0")

# ---- I-3: pooled W1 vs reach, unconstrained runs, all snapshots ----
xs, ys, by_seed = [], [], {s: ([], []) for s in SEEDS}
for a in ["E1-0", "E6-0"]:
    for w in WS:
        for s in SEEDS:
            rr, _, _, w1 = D[(a, w, s)]
            xs += list(w1); ys += list(rr)
            by_seed[s][0].extend(w1); by_seed[s][1].extend(rr)
pt = spearmanr(xs, ys).statistic
bs = []
for idx in IDX:
    X = [v for i in idx for v in by_seed[SEEDS[i]][0]]
    Y = [v for i in idx for v in by_seed[SEEDS[i]][1]]
    bs.append(spearmanr(X, Y).statistic)
bs = np.array(bs)
out["scores"]["I-3"] = dict(spearman=float(pt), n=len(xs), ci=ci(bs),
                            passed=bool(pt < 0 and ci(bs)[1] < 0),
                            criterion="pooled Spearman(W1, reach) < 0, CI excluding 0")

# ---- I-4: anchor at w = 0 ----
anc = {a: float(np.mean([fin[(a, 0.0, s)]["reach"] for s in SEEDS])) for a in ARMS}
out["scores"]["I-4"] = dict(reach_at_w0=anc,
                            passed=bool(all(v >= 0.80 for v in anc.values())),
                            criterion="all three arms reach >= 0.80 at w = 0")

json.dump(out, open(os.path.join(RES, "scores_DMC9.json"), "w"), indent=1)

print(f"{'arm':6}" + "".join(f"{('w=' + str(w)):>16}" for w in WS))
for a in ARMS:
    print(f"{a:6}" + "".join(
        f"{out['cells'][f'{a}|{w}']['reach_mean']:16.3f}" for w in WS))
print("\n(success)")
for a in ARMS:
    print(f"{a:6}" + "".join(
        f"{out['cells'][f'{a}|{w}']['success_mean']:16.3f}" for w in WS))
print("\nregistered:")
for k in ["I-1", "I-2", "I-3", "I-4"]:
    print(f"  {k}: {out['scores'][k]['passed']}   {json.dumps({x: y for x, y in out['scores'][k].items() if x not in ('criterion','passed')})[:200]}")
