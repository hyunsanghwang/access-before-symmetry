#!/usr/bin/env python3
"""DM-E2: close DM-E1c's confound and sweep the alignment dose on the Panda.

Everything is DM-E1c's unless amended: vendored asset, frame-skip 40 (G-0's
choice, asserted), control scheme, tolerances, encodings, 500k budget,
snapshot interval 5000, the 128 fixed eval starts (md5-checked).

Runs:
  A  E1-0  w=0.00  seeds 40-45   (6)  -- the confound control, launches ALONE
  B  E6-P  w=0.05, 0.10 seeds 40-45  (12)
  C  E6-0  w=0.05, 0.10 seeds 40-45  (12)
  +  E6-P  w=0.00  seeds 40-41   (2)  -- see below

B and C launch only if P-1 passes, as the protocol gates them.

The two extra E6-P runs are the amendment the protocol offers: P-2 asks
whether E6-P's reach is monotone in w over {0, 0.05, 0.10, 0.25}, but its
w=0 point comes from A, which is E1-0 -- a different arm AND a different
encoding. Reading an E1-0 number as E6-P's w=0 reach would confound the
encoding with the dose at exactly the end of the curve that anchors
monotonicity, so the protocol's offered fix is taken: 2 seeds of E6-P at
w=0, declared here and flagged in the report.

E6-P and E6-0 at w=0.25 are READ from results_DME1c/, never re-run.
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
RES = os.path.expanduser("~/Documents/rl/results_DME2")
os.makedirs(RES, exist_ok=True)
E.RES = RES

import dme1 as M
M.RES = RES
STEPS, SNAP = 500000, 5000
M.STEPS, M.SNAP = STEPS, SNAP
M.ACTOR_STEPS = [100000, 200000, 300000, 400000, 500000]
FIRST_SEED_OF_CELL = 40        # actor snapshots for this seed only
SEEDS = list(range(40, 46))

CELLS_A = [("E1-0", 0.0, SEEDS)]
CELLS_BC = [("E6-P", 0.05, SEEDS), ("E6-P", 0.10, SEEDS),
            ("E6-0", 0.05, SEEDS), ("E6-0", 0.10, SEEDS),
            ("E6-P", 0.0, [40, 41])]


def specs(cells):
    return [f"{a}:{w}:{s}" for a, w, sds in cells for s in sds]


def declare():
    p = os.path.join(RES, "declared_DME2.json")
    if os.path.exists(p):
        return
    import hashlib
    ev = E.VecPanda(128, seed=777); ev.reset()
    q = np.array([d.qpos.copy() for d in ev.d])
    blob = np.concatenate([q.ravel(), ev.nut.ravel(), ev.phi.ravel()]).astype(np.float64)
    json.dump(dict(
        inherits="DM-E1c exactly; only the arms, weights and seeds differ",
        budget=STEPS, snapshot_every=SNAP, actor_steps=M.ACTOR_STEPS,
        frame_skip=FRAME_SKIP,
        eval_starts_md5=hashlib.md5(blob.tobytes()).hexdigest(),
        eval_starts_note="VecPanda(128, seed=777).reset(); md5-checked "
                         "identical to DM-E1b/DM-E1c's",
        asset="shared from results_DME1/asset/ (Menagerie cda5236f)",
        wave_A=dict(specs=specs(CELLS_A), n=len(specs(CELLS_A)),
                    gate="P-1 gates the launch of B and C"),
        wave_BC=dict(specs=specs(CELLS_BC), n=len(specs(CELLS_BC))),
        read_not_rerun=["E6-P w=0.25 (results_DME1c)",
                        "E6-0 w=0.25 (results_DME1c)"],
        amendment_E6P_w0=dict(
            seeds=[40, 41],
            reason="P-2's w=0 anchor would otherwise be E1-0, a different "
                   "arm and encoding; the protocol offers these 2 seeds and "
                   "they are taken"),
        actor_policy="first seed of every cell (40) at 5 evenly spaced steps; "
                     "6 cells x 5 = 30 files; critic checkpoints 0",
        registered=dict(
            P1="E1-0 at w=0 on seeds 40-45 reaches >= 0.80 in mean with "
               ">= 4/6 seeds >= 0.80; failure ends the session",
            P2="E6-P reach monotone non-increasing in w over "
               "{0, 0.05, 0.10, 0.25}",
            P3="at the best swept dose, E6-P success >= 0.70 with reach >= 0.80",
            P4="at each swept w, E6-P - E6-0 on reach positive, CI excluding 0",
            floor_rule="NEW, replaces DM-E1c's CI-width check: no success "
                       "comparison is interpreted unless both arms' reach "
                       ">= 0.30; below that the cell is reported as "
                       "reach-floored"),
        bootstrap=dict(resamples=10000, unit="seed", interval="percentile"),
        final_value="mean of the last five snapshots",
        note="final Panda session; no successor proposals that extend the arc"),
        open(p, "w"), indent=1)


def main():
    declare()
    a = sys.argv[1:]
    if a[0] == "listspecs":
        print(" ".join(specs(CELLS_A if a[1] == "A" else CELLS_BC)))
        return
    ev = M.EvalSet()
    for spec in a:
        arm, w, seed = spec.split(":")
        M.run(arm, float(w), int(seed), ev, steps=STEPS, snap=SNAP,
              save_first=(int(seed) == FIRST_SEED_OF_CELL))
    print(f"[done] {a}", flush=True)


if __name__ == "__main__":
    main()
