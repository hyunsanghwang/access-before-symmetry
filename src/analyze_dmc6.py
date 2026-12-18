#!/usr/bin/env python3
"""DM-C6 inference: fixed-budget comparison on the simulated arm.

No time-to-mastery analysis is possible (DM-C5 showed no arm reaches the
mastery bar in 300k), so the declared primary metrics are final success,
final return, and the normalised area under the success curve. Bootstrap:
10,000 resamples, unit = seed, percentile intervals, generator seed 20261017.
"""
import os, csv, json
import numpy as np

RES = os.path.expanduser("~/Documents/rl/results_DMC6")
CFG = json.load(open(os.path.join(RES, "declared_DMC6.json")))
TAU, SNAP = CFG["budget"], CFG["snapshot_every"]
SEEDS, NB = CFG["seeds"], CFG["inference"]["bootstrap_resamples"]
ARMS = CFG["arms"]
WIN = 5                                   # last 5 snapshots
STEPS = np.arange(SNAP, TAU + 1, SNAP)


def load(arm):
    tag = arm.replace("-", "_")
    S, Rc, Rt = [], [], []
    for s in SEEDS:
        r = list(csv.DictReader(open(os.path.join(RES, f"snaps_{tag}_s{s}.csv"))))
        st = np.array([int(float(x["step"])) for x in r])
        assert np.array_equal(st, STEPS), (arm, s, st[:3], st[-1])
        S.append([float(x["success"]) for x in r])
        Rc.append([float(x["reach_success"]) for x in r])
        Rt.append([float(x["base_return"]) for x in r])
    return np.array(S), np.array(Rc), np.array(Rt)


def auc(curve):
    """Normalised area under the curve: the time-average over the run."""
    return np.trapezoid(curve, STEPS, axis=-1) / (STEPS[-1] - STEPS[0])


DATA = {a: load(a) for a in ARMS}
M = {}
for a in ARMS:
    S, Rc, Rt = DATA[a]
    M[a] = dict(final_success=S[:, -WIN:].mean(1),
                final_return=Rt[:, -WIN:].mean(1),
                final_reach=Rc[:, -WIN:].mean(1),
                auc_success=auc(S))

rng = np.random.default_rng(CFG["inference"]["generator_seed"])
n = len(SEEDS)
IDX = {a: rng.integers(0, n, size=(NB, n)) for a in ARMS}   # independent per arm


def ci(v):
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def boot(a, key):
    return M[a][key][IDX[a]].mean(1)


def diff(a, b, key):
    d = boot(a, key) - boot(b, key)
    return dict(delta=float(M[a][key].mean() - M[b][key].mean()), ci=ci(d))


out = dict(budget=TAU, seeds=SEEDS, window=WIN,
           bootstrap=dict(resamples=NB, unit="seed",
                          seed=CFG["inference"]["generator_seed"]),
           arms={}, differences={}, scores={})
for a in ARMS:
    out["arms"][a] = {k: dict(mean=float(M[a][k].mean()), ci=ci(boot(a, k)),
                              per_seed=[float(x) for x in M[a][k]])
                      for k in M[a]}

for pair in [("E6-0", "E1-0"), ("E1-D", "E1-0"), ("E6-0", "E1-D"),
             ("E1-P", "E1-0"), ("E6-P", "E6-0")]:
    for key in ["final_success", "auc_success", "final_reach", "final_return"]:
        out["differences"][f"{pair[0]}-{pair[1]}:{key}"] = diff(*pair, key)

d1s = out["differences"]["E6-0-E1-0:final_success"]
d1a = out["differences"]["E6-0-E1-0:auc_success"]
out["scores"]["F-1"] = dict(final_success=d1s, auc=d1a,
    passed=bool(d1s["delta"] > 0 and d1s["ci"][0] > 0
                and d1a["delta"] > 0 and d1a["ci"][0] > 0),
    criterion="E6-0 - E1-0 > 0 with CI excluding 0, in final success AND AUC")
dD = out["differences"]["E1-D-E1-0:final_success"]
d6D = out["differences"]["E6-0-E1-D:final_success"]
out["scores"]["F-2"] = dict(E1_D_minus_E1_0=dD, E6_0_minus_E1_D=d6D,
    includes_0=bool(dD["ci"][0] <= 0 <= dD["ci"][1]),
    excludes_0=bool(d6D["ci"][0] > 0 or d6D["ci"][1] < 0),
    passed=bool(dD["ci"][0] <= 0 <= dD["ci"][1]
                and (d6D["ci"][0] > 0 or d6D["ci"][1] < 0)),
    criterion="E1-D - E1-0 CI includes 0 AND E6-0 - E1-D CI excludes 0")
dP = out["differences"]["E1-P-E1-0:final_success"]
out["scores"]["F-3"] = dict(diff=dP, passed=bool(dP["delta"] <= 0),
    criterion="E1-P final success <= E1-0's (direction only)")
dPP = out["differences"]["E6-P-E6-0:final_success"]
out["scores"]["F-4"] = dict(diff=dPP,
    passed=bool(dPP["ci"][0] <= 0 <= dPP["ci"][1] or dPP["delta"] > 0),
    criterion="E6-P - E6-0 CI includes 0 or favours E6-P")
dR = out["differences"]["E6-0-E1-0:final_reach"]
out["scores"]["F-5"] = dict(diff=dR, passed=bool(dR["ci"][1] > 0),
    criterion="E6-0 - E1-0 in final reach-success not negative (CI upper bound > 0)")

json.dump(out, open(os.path.join(RES, "scores_DMC6.json"), "w"), indent=1)

print(f"{'arm':6} {'final success':>22} {'AUC success':>22} {'final reach':>22} {'final return':>20}")
for a in ARMS:
    o = out["arms"][a]
    def f(k, w=3): 
        v = o[k]; return f"{v['mean']:.{w}f} [{v['ci'][0]:.{w}f},{v['ci'][1]:.{w}f}]"
    print(f"{a:6} {f('final_success'):>22} {f('auc_success'):>22} "
          f"{f('final_reach'):>22} {f('final_return',1):>20}")
print("\ndifferences (95% bootstrap CI):")
for k, v in out["differences"].items():
    if k.endswith("final_success") or k.endswith("auc_success") or k.endswith("final_reach"):
        print(f"  {k:34} {v['delta']:+.4f}  [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}]")
print("\nregistered:")
for k in ["F-1", "F-2", "F-3", "F-4", "F-5"]:
    print(f"  {k}: {out['scores'][k]['passed']}")
