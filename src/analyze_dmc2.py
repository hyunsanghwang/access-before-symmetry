#!/usr/bin/env python3
"""DM-C2 inference: Kaplan-Meier and RMST for BOTH criteria, registered scores.

Mastery      : success       >= 0.80   (reach within 2 cm AND aligned within 5 deg)
Reach-mastery: reach-success >= 0.80   (the distance criterion alone)

Censoring is administrative (every run goes the full budget), so RMST over
[0, budget] equals the mean of min(T, budget); the identity is asserted, not
assumed. Bootstrap: 10,000 resamples, unit = seed, percentile intervals.
"""
import os, csv, json
import numpy as np

RES = os.path.expanduser("~/Documents/rl/results_DMC2")
CFG = json.load(open(os.path.join(RES, "declared_DMC.json")))
TAU = CFG["budget"]
SNAP = TAU // 100
NB = 10000
NSEED = 8
BLIND = CFG["phi_blind_bound"]
ARMS = ["E1-0", "E6-0", "E1-D", "E1-N", "E1-P", "E6-P"]
STEPS = np.arange(SNAP, TAU + 1, SNAP)


def load(arm):
    tag = arm.replace("-", "_")
    S, Rc, T, Cc, Tr, Cr = [], [], [], [], [], []
    for sd in range(NSEED):
        r = list(csv.DictReader(open(os.path.join(RES, f"snaps_{tag}_s{sd}.csv"))))
        st = np.array([int(float(x["step"])) for x in r])
        assert np.array_equal(st, STEPS), (arm, sd)
        su = np.array([float(x["success"]) for x in r])
        rs = np.array([float(x["reach_success"]) for x in r])
        S.append(su); Rc.append(rs)
        for v, T_, C_ in [(su, T, Cc), (rs, Tr, Cr)]:
            h = np.flatnonzero(v >= 0.80)
            T_.append(st[h[0]] if h.size else TAU); C_.append(0 if h.size else 1)
    return (np.array(S), np.array(Rc), np.array(T), np.array(Cc),
            np.array(Tr), np.array(Cr))


def km(T, C_):
    s, out, n = 1.0, [], len(T)
    for t in STEPS:
        d = int(np.sum((T == t) & (C_ == 0)))
        if n > 0 and d > 0:
            s *= 1 - d / n
        out.append(s)
        n -= int(np.sum(T == t))
    return np.array(out)


def rmst(T, C_):
    S = km(T, C_)
    return float(np.sum(np.concatenate([[1.0], S[:-1]]) * SNAP))


DATA = {a: load(a) for a in ARMS}
rng = np.random.default_rng(20261014)
IDX = rng.integers(0, NSEED, size=(NB, NSEED))

point, BOOT = {}, {}
for crit, ti, ci in [("master", 2, 3), ("reach", 4, 5)]:
    point[crit], BOOT[crit] = {}, {}
    for a in ARMS:
        T, C_ = DATA[a][ti], DATA[a][ci]
        point[crit][a] = rmst(T, C_)
        assert abs(point[crit][a] - np.minimum(T, TAU).mean()) < 1e-6, (crit, a)
        BOOT[crit][a] = np.array([rmst(T[i], C_[i]) for i in IDX])


def ci(v):
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def ratio(crit, num, den):
    r = BOOT[crit][num] / BOOT[crit][den]
    return dict(point=point[crit][num] / point[crit][den], ci=ci(r))


out = dict(budget=TAU, snap=SNAP, seeds=NSEED, phi_blind_bound=BLIND,
           bootstrap=dict(resamples=NB, unit="seed", seed=20261014), arms={})
for a in ARMS:
    S, Rc, T, Cc, Tr, Cr = DATA[a]
    out["arms"][a] = dict(
        rmst_master=point["master"][a], rmst_master_ci=ci(BOOT["master"][a]),
        rmst_reach=point["reach"][a], rmst_reach_ci=ci(BOOT["reach"][a]),
        time_to_mastery=[int(x) for x in T], censored_master=int(Cc.sum()),
        time_to_reach=[int(x) for x in Tr], censored_reach=int(Cr.sum()),
        final_success=[float(x) for x in S[:, -1]],
        final_reach=[float(x) for x in Rc[:, -1]],
        km_master=[float(x) for x in km(T, Cc)],
        km_reach=[float(x) for x in km(Tr, Cr)])

R = {}
for crit in ["master", "reach"]:
    for num, den in [("E1-0", "E6-0"), ("E1-0", "E1-D"), ("E1-D", "E6-0"),
                     ("E1-0", "E1-N"), ("E1-N", "E6-0"), ("E1-D", "E1-N"),
                     ("E6-P", "E6-0"), ("E1-P", "E1-0")]:
        R[f"{crit}:{num}/{den}"] = ratio(crit, num, den)
out["rmst_ratios"] = R

sc = {}
r1 = R["master:E1-0/E6-0"]
sc["C-1"] = dict(ratio=r1["point"], ci=r1["ci"],
                 passed=bool(r1["point"] >= 2 and r1["ci"][0] > 1.2),
                 criterion="RMST ratio >= 2 and CI lower bound > 1.2")
a_, b_ = R["master:E1-0/E1-D"], R["master:E1-D/E6-0"]
sc["C-2"] = dict(E1_0_over_E1_D=a_, E1_D_over_E6_0=b_,
                 includes_1=bool(a_["ci"][0] <= 1 <= a_["ci"][1]),
                 excludes_1=bool(b_["ci"][0] > 1),
                 passed=bool(a_["ci"][0] <= 1 <= a_["ci"][1] and b_["ci"][0] > 1),
                 criterion="scored against E1-D: E1-0/E1-D CI includes 1 AND "
                           "E1-D/E6-0 CI excludes 1",
                 unregistered_E1_N=dict(E1_0_over_E1_N=R["master:E1-0/E1-N"],
                                        E1_N_over_E6_0=R["master:E1-N/E6-0"],
                                        E1_D_over_E1_N=R["master:E1-D/E1-N"]))
r3 = R["reach:E1-0/E6-0"]
sc["C-3"] = dict(ratio=r3["point"], ci=r3["ci"],
                 passed=bool(r3["ci"][0] <= 1 <= r3["ci"][1]),
                 criterion="reach-mastery RMST ratio CI includes 1")
fp = np.array(out["arms"]["E1-P"]["final_success"])
fr = np.array(out["arms"]["E1-P"]["final_reach"])
sc["C-4"] = dict(bar=BLIND + 0.05, final_success=[float(x) for x in fp],
                 n_at_or_below=int((fp <= BLIND + 0.05).sum()),
                 final_reach=[float(x) for x in fr],
                 reach_mean=float(fr.mean()),
                 E1_0_final_reach_mean=float(np.mean(out["arms"]["E1-0"]["final_reach"])),
                 passed=bool((fp <= BLIND + 0.05).sum() >= 6),
                 criterion="final success <= %.3f in >= 6/8 seeds; reach reported"
                           % (BLIND + 0.05))
r5 = R["master:E6-P/E6-0"]
sc["C-5"] = dict(ratio=r5["point"], ci=r5["ci"],
                 passed=bool(r5["ci"][0] <= 1 <= r5["ci"][1] or r5["ci"][1] < 1),
                 criterion="CI includes 1, or excludes 1 below (favours E6-P)")
out["scores"] = sc

w1 = {}
for a in ARMS:
    tag = a.replace("-", "_")
    w1[a] = [float(list(csv.DictReader(open(os.path.join(
        RES, f"snaps_{tag}_s{sd}.csv"))))[0]["W1"]) for sd in range(NSEED)]
out["W1_first_snapshot"] = dict(values=w1,
    projected_max=float(max(max(v) for a, v in w1.items() if a.endswith("-P"))),
    plain_min=float(min(min(v) for a, v in w1.items() if not a.endswith("-P"))))

json.dump(out, open(os.path.join(RES, "scores_DMC.json"), "w"), indent=1)

print(f"budget {TAU}, snapshot {SNAP}, {NSEED} seeds; phi-blind bound {BLIND:.3f}\n")
hdr = f"{'arm':6} {'RMST master':>12} {'95% CI':>20} {'cens':>4} | {'RMST reach':>11} {'95% CI':>20} {'cens':>4} | final succ / reach"
print(hdr)
for a in ARMS:
    o = out["arms"][a]
    fs = np.array(o["final_success"]); frr = np.array(o["final_reach"])
    print(f"{a:6} {o['rmst_master']:12.0f} [{o['rmst_master_ci'][0]:8.0f},{o['rmst_master_ci'][1]:8.0f}] "
          f"{o['censored_master']:4d} | {o['rmst_reach']:11.0f} "
          f"[{o['rmst_reach_ci'][0]:8.0f},{o['rmst_reach_ci'][1]:8.0f}] {o['censored_reach']:4d} | "
          f"{fs.mean():.3f} [{fs.min():.3f},{fs.max():.3f}] / {frr.mean():.3f}")
print("\nRMST ratios:")
for k, v in R.items():
    print(f"  {k:22} {v['point']:7.3f}  CI [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}]")
print("\nregistered:")
for k in ["C-1", "C-2", "C-3", "C-4", "C-5"]:
    print(f"  {k}: {sc[k]['passed']}")
