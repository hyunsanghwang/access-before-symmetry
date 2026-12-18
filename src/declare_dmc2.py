#!/usr/bin/env python3
"""Write declared_DMC2.json from the DM-C2 pilot.

G-learn passes only if E6-0 reaches 80% success in BOTH pilot seeds. The
budget then satisfies the DM-C rule for both of them: budget >= 3 * max(T80),
rounded up to the next multiple of 10,000.
"""
import os, sys, json, csv, math
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dmc2_env as E
import dmc_env as V

RES = V.RES
PILOT_STEPS = 200000
FB = bool(os.environ.get("DMC2_FALLBACK"))
PRE = "fb_" if FB else ""


def curve(arm, seed):
    r = list(csv.DictReader(open(os.path.join(RES, f"snaps_pilot_{PRE}{arm}_s{seed}.csv"))))
    return (np.array([int(float(x["step"])) for x in r]),
            np.array([float(x["success"]) for x in r]),
            np.array([float(x["reach_success"]) for x in r]))


curves, t80 = {}, {}
for arm in ["E1-0", "E6-0"]:
    for sd in [0, 1]:
        st, su, rc = curve(arm, sd)
        h = np.flatnonzero(su >= 0.80)
        t80[f"{arm}_s{sd}"] = int(st[h[0]]) if h.size else None
        curves[f"{arm}_s{sd}"] = dict(step=[int(x) for x in st],
                                      success=[float(x) for x in su],
                                      reach=[float(x) for x in rc],
                                      final_success=float(su[-1]),
                                      final_reach=float(rc[-1]),
                                      max_success=float(su.max()))
e6 = [t80["E6-0_s0"], t80["E6-0_s1"]]
passed = all(x is not None for x in e6)
rec = dict(pilot_steps=PILOT_STEPS, fallback=FB, t80=t80, G_learn_pass=bool(passed),
           rule="E6-0 reaches 80% success in BOTH seeds", curves=curves)
json.dump(rec, open(os.path.join(RES, f"pilot_DMC2{'_fallback' if FB else ''}.json"), "w"), indent=1)
for k in sorted(curves):
    c = curves[k]
    print(f"  {k}: T80 {t80[k]}  final success {c['final_success']:.3f} "
          f"reach {c['final_reach']:.3f}  max success {c['max_success']:.3f}")
if not passed:
    print("[G-learn] FAILED: E6-0 did not reach 80% in both seeds."
          + (" The fallback has already been used: STOP and report."
             if FB else " The declared fallback (position-target actuators) is next."),
          flush=True)
    raise SystemExit(2)

budget = int(math.ceil(3 * max(e6) / 10000.0) * 10000)
snaps = [int(round(budget * f / 100.0) * 100) for f in (20, 40, 60, 80, 100)]
gate = json.load(open(os.path.join(RES, "gate_sym_DMC2.json")))
feas = json.load(open(os.path.join(RES, "feasibility_DMC2.json")))
import dmc2
cfg = dict(
    inherits="DM-C (src/dmc_env.py, src/dmc.py); see REPORT_DMC.md",
    actuators=("joint POSITION targets, ctrl = q + 0.3*a (the protocol's single "
               "declared fallback; see fallback_actuator_DMC2.json)" if FB
               else "torque, as DM-C"),
    changes={k: {"DM-C": a, "DM-C2": b} for k, (a, b) in E.CHANGES.items()},
    change_motivation="REPORT_DMC.md section 5",
    unchanged=E.UNCHANGED,
    success="||ee - nut|| < %.2f AND |misalignment mod 60deg| < 5 deg" % V.D_TOL,
    reach_success="||ee - nut|| < %.2f" % V.D_TOL,
    phi_blind_bound=V.BLIND_BOUND,
    phi_blind_note="unchanged from DM-C: the 5-degree window is 10 of every 60 "
                   "degrees, so success <= 1/6 = 0.167; analytic, no gate run",
    order_note="Under E1, E1-D and E1-N the alignment content (6,-6) in "
               "(alpha, phi) needs order-12 synthesis; under E6 it is a single "
               "product.",
    observations={"E1": 17, "E6": 21, "E1-D": 21, "E1-N": 21},
    duplication_check=dmc2.check_duplication(),
    arms=["E1-0", "E6-0", "E1-D", "E1-N", "E1-P", "E6-P"], seeds=8,
    target_entropy=-3.0,
    hyperparams="RC1 SAC (batch 256, replay 100000, tau 0.005, lr 3e-4->3e-6, "
                "warmup 2000), cosine LR over the run",
    pilot=dict(steps=PILOT_STEPS, t80_E6_0=e6,
               rule="budget >= 3 * max(T80 over both seeds), rounded up to 10,000"),
    budget=budget, snapshot_every=budget // 100, actor_snapshots=snaps,
    event="success >= 0.80 (and reach-success >= 0.80 for the second criterion); "
          "censoring at the budget",
    analysis=dict(kaplan_meier=True, rmst_horizon=budget,
                  bootstrap_resamples=10000, bootstrap_level=0.95,
                  bootstrap_unit="seed"),
    registered={
        "C-1": "RMST(E1-0)/RMST(E6-0) >= 2 with 95% CI lower bound > 1.2",
        "C-2": "scored against E1-D (the inert control): E1-0/E1-D RMST-ratio CI "
               "includes 1 AND E6-0 beats E1-D (CI excludes 1). E1-N is reported, "
               "unregistered.",
        "C-3": "time-to-REACH-mastery E1-0/E6-0 ratio CI includes 1",
        "C-4": "E1-P final success <= 0.167 + 0.05 in >= 6/8 seeds; its "
               "reach-success reported alongside",
        "C-5": "E6-P/E6-0 RMST ratio CI includes 1 or favours E6-P"},
    gates=dict(G_sym=gate["gate"], G_learn=dict(t80=t80, budget=budget),
               feasibility=feas))
json.dump(cfg, open(os.path.join(RES, "declared_DMC2.json"), "w"), indent=1)
print(f"[G-learn] PASS. E6-0 T80 = {e6}; budget {budget} "
      f"(max T80 is {max(e6)/budget:.3f} of it); snapshot every {budget//100}")
