#!/usr/bin/env python3
"""DM-C7 Parts B and C. Metrics and bootstrap settings inherited from DM-C6:
final success = mean of the last 5 snapshots; 10,000 resamples, unit = seed,
arms resampled independently; generator seed 20261018."""
import os, csv, json
import numpy as np

R = os.path.expanduser("~/Documents/rl")
RES = os.path.join(R, "results_DMC7")
CFG = json.load(open(os.path.join(RES, "declared_DMC7.json")))
NB, GEN, WIN = 10000, 20261018, 5


def load(d, tag, seeds):
    S, Rc, Rt = [], [], []
    for s in seeds:
        r = list(csv.DictReader(open(os.path.join(d, f"snaps_{tag}_s{s}.csv"))))
        S.append([float(x["success"]) for x in r])
        Rc.append([float(x["reach_success"]) for x in r])
        Rt.append([float(x["base_return"]) for x in r])
    return np.array(S), np.array(Rc), np.array(Rt)


def ci(v):
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


rng = np.random.default_rng(GEN)
out = {}

# ---------------- Part B ----------------
W = load(RES, "E6_W", CFG["partB"]["seeds"])
C6 = os.path.join(R, "results_DMC6")
P = load(C6, "E6_P", list(range(2, 10)))
Z = load(C6, "E6_0", list(range(2, 10)))
fin = {"E6-W": W[0][:, -WIN:].mean(1), "E6-P": P[0][:, -WIN:].mean(1),
       "E6-0": Z[0][:, -WIN:].mean(1)}
rch = {"E6-W": W[1][:, -WIN:].mean(1), "E6-P": P[1][:, -WIN:].mean(1),
       "E6-0": Z[1][:, -WIN:].mean(1)}
B = {k: v[rng.integers(0, len(v), size=(NB, len(v)))].mean(1) for k, v in fin.items()}
dWP = B["E6-W"] - B["E6-P"]
dWZ = B["E6-W"] - B["E6-0"]
out["partB"] = dict(
    final_success={k: dict(mean=float(v.mean()), ci=ci(B[k]),
                           per_seed=[float(x) for x in v]) for k, v in fin.items()},
    final_reach={k: float(v.mean()) for k, v in rch.items()},
    W_minus_P=dict(delta=float(fin["E6-W"].mean() - fin["E6-P"].mean()), ci=ci(dWP)),
    W_minus_0=dict(delta=float(fin["E6-W"].mean() - fin["E6-0"].mean()), ci=ci(dWZ)))
out["partB"]["B-1"] = dict(
    passed=bool(out["partB"]["W_minus_P"]["delta"] < 0
                and out["partB"]["W_minus_P"]["ci"][1] < 0),
    criterion="E6-W final success < E6-P's, CI of the difference excluding 0")
out["partB"]["B-2"] = dict(
    passed=bool(out["partB"]["W_minus_0"]["delta"] <= 0),
    criterion="E6-W <= E6-0 (direction only)")
# the two W1 columns: which group did the critic actually acquire?
w1 = {}
for tag, seeds, d in [("E6_W", CFG["partB"]["seeds"], RES),
                      ("E6_P", list(range(2, 10)), C6)]:
    z6, z8 = [], []
    for s in seeds:
        r = list(csv.DictReader(open(os.path.join(d, f"snaps_{tag}_s{s}.csv"))))
        if "W1_Z6" in r[0]:
            z6.append(float(r[0]["W1_Z6"])); z8.append(float(r[0]["W1_Z8"]))
        else:
            z6.append(float(r[0]["W1"])); z8.append(float("nan"))
    w1[tag] = dict(W1_Z6_first=[float(x) for x in z6], W1_Z8_first=[float(x) for x in z8])
out["partB"]["W1_first_snapshot"] = w1

# ---------------- Part C ----------------
cs = CFG["partC"]["seeds"]
L0 = load(RES, "E6_0L", cs); LP = load(RES, "E6_PL", cs)
steps = np.array([int(float(x["step"])) for x in
                  csv.DictReader(open(os.path.join(RES, f"snaps_E6_0L_s{cs[0]}.csv")))])
finC = {"E6-0 @900k": L0[0][:, -WIN:].mean(1), "E6-P @900k": LP[0][:, -WIN:].mean(1)}
BC = {k: v[rng.integers(0, len(v), size=(NB, len(v)))].mean(1) for k, v in finC.items()}
dC = BC["E6-0 @900k"] - BC["E6-P @900k"]
# where each arm stood near 300k, for the speed-up/ceiling read. The 900k
# runs snapshot every 9k, and 300000 is not a multiple of 9k, so the nearest
# snapshot is used and its actual step reported.
i300 = int(np.argmin(np.abs(steps - 300000)))
out["partC"] = dict(
    steps_first_last=[int(steps[0]), int(steps[-1])],
    final_success={k: dict(mean=float(v.mean()), ci=ci(BC[k]),
                           per_seed=[float(x) for x in v]) for k, v in finC.items()},
    at_300k={"step": int(steps[i300]),
             "E6-0": float(L0[0][:, i300].mean()),
             "E6-P": float(LP[0][:, i300].mean())},
    E60_minus_E6P=dict(delta=float(finC["E6-0 @900k"].mean() - finC["E6-P @900k"].mean()),
                       ci=ci(dC)),
    DMC6_300k_reference={"E6-0": 0.258, "E6-P": 0.906},
    curves={k: [[int(s), float(v)] for s, v in zip(steps, arr.mean(0))]
            for k, arr in [("E6-0", L0[0]), ("E6-P", LP[0])]})

json.dump(out, open(os.path.join(RES, "scores_DMC7.json"), "w"), indent=1)

b = out["partB"]
print("PART B — specificity of the imposed group")
for k in ["E6-0", "E6-P", "E6-W"]:
    v = b["final_success"][k]
    print(f"  {k:5} final success {v['mean']:.3f} [{v['ci'][0]:.3f},{v['ci'][1]:.3f}]"
          f"   reach {b['final_reach'][k]:.3f}")
print(f"  E6-W - E6-P  {b['W_minus_P']['delta']:+.4f}  CI [{b['W_minus_P']['ci'][0]:+.4f},{b['W_minus_P']['ci'][1]:+.4f}]")
print(f"  E6-W - E6-0  {b['W_minus_0']['delta']:+.4f}  CI [{b['W_minus_0']['ci'][0]:+.4f},{b['W_minus_0']['ci'][1]:+.4f}]")
print(f"  B-1 {b['B-1']['passed']}   B-2 {b['B-2']['passed']}")
print(f"  W1 at first snapshot — E6-W: Z/8 max {max(w1['E6_W']['W1_Z8_first']):.1e}, "
      f"Z/6 min {min(w1['E6_W']['W1_Z6_first']):.1e}")
c = out["partC"]
print("\nPART C — 900k budget")
for k, v in c["final_success"].items():
    print(f"  {k:12} {v['mean']:.3f} [{v['ci'][0]:.3f},{v['ci'][1]:.3f}]  per seed {[round(x,3) for x in v['per_seed']]}")
print(f"  at step {c['at_300k']['step']} within these runs: "
      f"E6-0 {c['at_300k']['E6-0']:.3f}, E6-P {c['at_300k']['E6-P']:.3f}")
print(f"  E6-0 - E6-P at 900k: {c['E60_minus_E6P']['delta']:+.4f} "
      f"CI [{c['E60_minus_E6P']['ci'][0]:+.4f},{c['E60_minus_E6P']['ci'][1]:+.4f}]")
