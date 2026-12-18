#!/usr/bin/env python3
"""DM-E3: the matched-structure Panda test.

DM-C6's task has near-trivial reaching -- narrow starts -- so its 2x2 was
always measured on the ALIGNMENT problem. DM-E1 placed the end-effector at
HOME, ~0.72 m away, adding a long-horizon reaching problem the original claim
never involved; DM-E1c and DM-E2 then showed that reaching is exactly what
collapses under the alignment weight. DM-E3 removes the added problem and
tests the 2x2 on the alignment problem proper.

Carried from DM-E1c unchanged: asset, frame-skip 40, control scheme,
encodings, reward, tolerances, w=0.25, 500k budget, snapshot interval 5000,
house rules. Changed: the start distribution and EP_LEN (see dme3_env).

One session, hard stop: no successor is proposed whatever the outcome.
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dme1_env as E

G0 = json.load(open(os.path.expanduser(
    "~/Documents/rl/results_DME1b/gate_g0.json")))
FRAME_SKIP = G0["chosen_frame_skip"]
assert FRAME_SKIP == 40 and G0["passed"]
E.FRAME_SKIP = FRAME_SKIP
RES = os.path.expanduser("~/Documents/rl/results_DME3")
os.makedirs(RES, exist_ok=True)
E.RES = RES

import dme3_env as E3          # patches geometry in place: EP_LEN 100, near starts
import dme1 as M
M.RES = RES
STEPS, SNAP = 500000, 5000
M.STEPS, M.SNAP = STEPS, SNAP
M.ACTOR_STEPS = [100000, 200000, 300000, 400000, 500000]
FIRST_SEED_OF_CELL = 40
SEEDS = list(range(40, 46))
ARMS = ["E1-0", "E1-P", "E6-0", "E6-P"]
W = 0.25


def phase1_specs():
    return [f"{a}:{W}:{s}" for s in SEEDS for a in ARMS]


def declare():
    p = os.path.join(RES, "declared_DME3.json")
    if os.path.exists(p):
        return json.load(open(p))
    import hashlib
    ev = E.VecPanda(128, seed=777); ev.reset()
    q = np.array([d.qpos.copy() for d in ev.d])
    blob = np.concatenate([q.ravel(), ev.nut.ravel(), ev.phi.ravel()]).astype(np.float64)
    dd, _ = ev.metrics()
    rec = dict(
        inherits="DM-E1c, except the start distribution and EP_LEN",
        changed=dict(
            start_distribution="end-effector IK-placed 0.10-0.18 m from the "
                               "nut, approach direction uniform on a 60-deg "
                               "cone from vertical, gripper yaw uniform; nut "
                               "placement and yaw unchanged",
            EP_LEN=[150, E.EP_LEN]),
        budget=STEPS, snapshot_every=SNAP, actor_steps=M.ACTOR_STEPS,
        frame_skip=FRAME_SKIP,
        eval_starts_md5=hashlib.md5(blob.tobytes()).hexdigest(),
        eval_starts_note="NEW starts, built from the new distribution by "
                         "VecPanda(128, seed=777).reset(); the digest is "
                         "written here because REPORT_DME2 section 8 found "
                         "DM-E1b had declared none",
        eval_start_distance=dict(
            n=128, min=float(dd.min()), max=float(dd.max()),
            mean=float(dd.mean()), median=float(np.median(dd))),
        ik_rejections_during_eval_build=int(getattr(ev, "n_reject", 0)),
        asset="shared from results_DME1/asset/ (Menagerie cda5236f)",
        gates=["G-1 symmetry", "G-2 blind rate", "G-4 invariance smoke",
               "G-6 stability pilot (replaces G-3's role)"],
        registered=dict(
            S1="G-6: E1-0 at w=0, seeds 40-45 -- mean reach >= 0.90 AND "
               ">= 5/6 seeds >= 0.80 AND no seed's final-five W1 > 10 "
               "(the DM-E2 collapse signature). Failure halts the session.",
            T1="interaction (E6P-E1P)-(E60-E10) on success positive, CI "
               "excluding 0",
            T2="E6-P success >= 0.70 and E6-P - E6-0 positive, CI excluding 0",
            T3="averaged arms' final W1 < 1e-8; unconstrained arms' > 0.1",
            T4="reach >= 0.80 in ALL four arms",
            floor_rule="success comparisons only where both arms' reach "
                       ">= 0.30 (expected moot here, by design)"),
        bootstrap=dict(resamples=10000, unit="seed", interval="percentile"),
        final_value="mean of the last five snapshots",
        hard_stop="one session; no successor proposed whatever the outcome")
    json.dump(rec, open(p, "w"), indent=1)
    return rec


def g6(seeds):
    """Stability pilot: E1-0 at w=0. Registers S-1."""
    ev = M.EvalSet()
    out = {}
    for sd in seeds:
        rows = M.run("E1-0", 0.0, sd, ev, steps=STEPS, snap=SNAP,
                     save_first=(sd == FIRST_SEED_OF_CELL), tag="g6_")
        f = lambda c: float(np.mean([r[c] for r in rows[-5:]]))
        rc = np.array([r["reach_success"] for r in rows])
        out[f"seed{sd}"] = dict(
            final_reach=f("reach_success"), final_success=f("success"),
            final_W1=f("W1_Z6"), max_reach=float(rc.max()),
            last10_minus_prev10=float(rc[-10:].mean() - rc[-20:-10].mean()))
    json.dump(out, open(os.path.join(
        RES, f"gate_g6_{'_'.join(map(str, seeds))}.json"), "w"), indent=1)
    print(json.dumps(out, indent=1), flush=True)


def main():
    declare()
    a = sys.argv[1:]
    if a[0] == "listspecs":
        print(" ".join(phase1_specs())); return
    if a[0] == "g6":
        g6([int(x) for x in a[1:]] or SEEDS); return
    ev = M.EvalSet()
    for spec in a:
        arm, w, seed = spec.split(":")
        M.run(arm, float(w), int(seed), ev, steps=STEPS, snap=SNAP,
              save_first=(int(seed) == FIRST_SEED_OF_CELL))
    print(f"[done] {a}", flush=True)


if __name__ == "__main__":
    main()
