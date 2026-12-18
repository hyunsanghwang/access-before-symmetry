#!/usr/bin/env python3
"""DM-D1 scoring. Metrics as DM-C6/DM-C9: final values = mean of the last 5
snapshots; bootstrap 10,000 resamples, unit = seed, arms independent,
generator seed 20261020. DM-C9's comparison points are READ FROM
results_DMC9/ here, at analysis time, as the protocol requires."""
import os, csv, json
import numpy as np

R = os.path.expanduser("~/Documents/rl")
RES = os.path.join(R, "results_DMD1")
CFG = json.load(open(os.path.join(RES, "declared_DMD1.json")))
NB, GEN, WIN = 10000, CFG["inference"]["generator_seed"], CFG["final_window"]
BLIND = CFG["blind_analytic"]
CELLS = {tuple(k.split("|")): v for k, v in CFG["cells"].items()}


def wtag(w):
    return f"w{w.replace('.', 'p')}" if isinstance(w, str) else f"w{str(w).replace('.', 'p')}"


def load(arm, w, seed):
    tag = f"{arm.replace('-', '_')}_{wtag(w)}_s{seed}"
    r = list(csv.DictReader(open(os.path.join(RES, f"snaps_{tag}.csv"))))
    f = lambda k: np.array([float(x[k]) for x in r])
    return dict(success=f("success"), reach=f("reach_success"),
                ret=f("base_return"), W1_Z12=f("W1_Z12"), W1_Z6=f("W1_Z6"))


D = {(a, w, s): load(a, w, s) for (a, w), seeds in CELLS.items() for s in seeds}
fin = {k: {m: float(v[m][-WIN:].mean()) for m in v} for k, v in D.items()}
rng = np.random.default_rng(GEN)


def cell_vals(arm, w, metric):
    return np.array([fin[(arm, w, s)][metric] for s in CELLS[(arm, w)]])


def boot_mean(vals):
    idx = rng.integers(0, len(vals), size=(NB, len(vals)))
    return vals[idx].mean(1)


def ci(v):
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


out = dict(blind_analytic=BLIND, window=WIN,
           bootstrap=dict(resamples=NB, unit="seed", seed=GEN), cells={}, scores={})
B = {}
for (a, w), seeds in CELLS.items():
    for m in ["success", "reach", "W1_Z12", "W1_Z6", "ret"]:
        v = cell_vals(a, w, m)
        B[(a, w, m)] = boot_mean(v)
        out["cells"].setdefault(f"{a}|{w}", {})[m] = dict(
            mean=float(v.mean()), ci=ci(B[(a, w, m)]),
            per_seed=[float(x) for x in v])

# ---- D-1: the 2x2 interaction at w=0.25 ----
I = (B[("E12-P12", "0.25", "success")] - B[("E1-P12", "0.25", "success")]) \
    - (B[("E12-0", "0.25", "success")] - B[("E1-0", "0.25", "success")])
pt = ((cell_vals("E12-P12", "0.25", "success").mean()
       - cell_vals("E1-P12", "0.25", "success").mean())
      - (cell_vals("E12-0", "0.25", "success").mean()
         - cell_vals("E1-0", "0.25", "success").mean()))
means25 = {a: cell_vals(a, "0.25", "success").mean()
           for a in ["E1-0", "E1-P12", "E12-0", "E12-P12", "E12-W6"]}
top = all(means25["E12-P12"] > v for k, v in means25.items() if k != "E12-P12")
out["scores"]["D-1"] = dict(interaction=float(pt), ci=ci(I),
                            arm_means={k: float(v) for k, v in means25.items()},
                            E12P12_exceeds_all=bool(top),
                            passed=bool(pt > 0 and ci(I)[0] > 0 and top))

# ---- D-2: anchor at w=0 ----
d2 = {}
for a in ["E1-0", "E12-0", "E12-P12"]:
    r_ = cell_vals(a, "0.0", "reach"); s_ = cell_vals(a, "0.0", "success")
    d2[a] = dict(reach=[float(x) for x in r_], success=[float(x) for x in s_],
                 reach_ok=bool((r_ >= 0.95).all()),
                 blind_ok=bool((np.abs(s_ - BLIND) <= 0.03).all()))
out["scores"]["D-2"] = dict(**d2, passed=bool(all(v["reach_ok"] and v["blind_ok"]
                                                  for v in d2.values())))

# ---- DM-C9 comparison points, read now ----
c9 = json.load(open(os.path.join(R, "results_DMC9/scores_DMC9.json")))
c9_s25 = np.array(c9["cells"]["E6-0|0.25"]["reach_per_seed"]) * 0 \
    + np.array([0.0])                      # placeholder guard; replaced below
c9_succ25 = c9["cells"]["E6-0|0.25"]["success_mean"]
c9_succ25_seeds = None
# per-seed success is not stored in c9 cells; recompute from its snaps
def c9_cell(wv, metric):
    vals = []
    for s in [22, 23, 24, 25]:
        p = os.path.join(R, f"results_DMC9/snaps_E6_0_w{wv}_s{s}.csv")
        r = list(csv.DictReader(open(p)))
        vals.append(float(np.mean([float(x[metric]) for x in r[-WIN:]])))
    return np.array(vals)
c9s = c9_cell("0p25", "success")
c9r = c9_cell("1p0", "reach_success")
assert abs(c9s.mean() - c9_succ25) < 1e-9, (c9s.mean(), c9_succ25)

# ---- floor check, then D-3 / D-4 ----
def width(v):
    lo, hi = ci(boot_mean(v)); return hi - lo
d3_ours = cell_vals("E12-0", "0.25", "success")
d3_floor = dict(ours=float(width(d3_ours)), c9=float(width(c9s)))
d3_ok = d3_floor["ours"] > 0.02 and d3_floor["c9"] > 0.02
out["scores"]["D-3"] = dict(
    E12_0_success=float(d3_ours.mean()), per_seed=[float(x) for x in d3_ours],
    c9_E6_0_success=float(c9s.mean()), c9_per_seed=[float(x) for x in c9s],
    threshold=float(c9s.mean() - 0.10), floor_widths=d3_floor,
    cross_session=True,
    passed=(bool(d3_ours.mean() < c9s.mean() - 0.10) if d3_ok else None),
    note=None if d3_ok else "CANNOT-SCORE: floor check failed")
d4_ours = cell_vals("E12-0", "1.0", "reach")
d4_floor = dict(ours=float(width(d4_ours)), c9=float(width(c9r)))
d4_ok = d4_floor["ours"] > 0.02 and d4_floor["c9"] > 0.02
out["scores"]["D-4"] = dict(
    E12_0_reach_w1=float(d4_ours.mean()), per_seed=[float(x) for x in d4_ours],
    c9_E6_0_reach_w1=float(c9r.mean()), c9_per_seed=[float(x) for x in c9r],
    threshold=float(c9r.mean() + 0.10), floor_widths=d4_floor,
    cross_session=True,
    passed=(bool(d4_ours.mean() <= c9r.mean() + 0.10) if d4_ok else None),
    note=None if d4_ok else "CANNOT-SCORE: floor check failed")

# ---- D-5 ----
d5 = cell_vals("E12-P12", "0.25", "success")
out["scores"]["D-5"] = dict(mean=float(d5.mean()), per_seed=[float(x) for x in d5],
                            passed=bool(d5.mean() >= 0.80))

# ---- D-6: the subgroup prediction ----
dW0 = B[("E12-W6", "0.25", "success")] - B[("E12-0", "0.25", "success")]
dPW = B[("E12-P12", "0.25", "success")] - B[("E12-W6", "0.25", "success")]
w1s = {a: cell_vals(a, "0.25", "W1_Z12") for a in ["E12-0", "E12-W6", "E12-P12"]}
w1_inter = bool(w1s["E12-P12"].mean() < w1s["E12-W6"].mean() < w1s["E12-0"].mean())
out["scores"]["D-6"] = dict(
    W6_minus_0=dict(delta=float(means25["E12-W6"] - means25["E12-0"]), ci=ci(dW0)),
    P12_minus_W6=dict(delta=float(means25["E12-P12"] - means25["E12-W6"]), ci=ci(dPW)),
    W1_Z12_means={k: float(v.mean()) for k, v in w1s.items()},
    W1_intermediate=w1_inter,
    passed=bool(means25["E12-0"] < means25["E12-W6"] < means25["E12-P12"]
                and ci(dW0)[0] > 0 and ci(dPW)[0] > 0 and w1_inter))

json.dump(out, open(os.path.join(RES, "scores_DMD1.json"), "w"), indent=1)

print(f"w=0.25 cells (success):")
for a, v in means25.items():
    c = out["cells"][f"{a}|0.25"]["success"]
    print(f"  {a:8} {v:.3f} [{c['ci'][0]:.3f},{c['ci'][1]:.3f}]  seeds {[round(x,3) for x in c['per_seed']]}")
print("\nregistered:")
for k in ["D-1", "D-2", "D-3", "D-4", "D-5", "D-6"]:
    print(f"  {k}: {out['scores'][k]['passed']}")
