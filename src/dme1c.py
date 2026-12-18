#!/usr/bin/env python3
"""DM-E1c: DM-E1b resumed with the training budget raised to 500k steps.

That is the ONLY change: frame-skip stays 40 (G-0's choice), action scale,
gains, annulus, tolerances, encodings, evaluation starts and registrations are
DM-E1/E1b's. The vendored Panda asset is shared from results_DME1/asset/.

One deliberate difference from DM-E1b's pilot: the G-3 run SAVES its actor.
DM-E1b ran it with save_first=False, which is why E-5 nearly became
unscoreable and why G-5 had nothing to render.
"""
import os, sys, json, csv, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dme1_env as E

G0 = json.load(open(os.path.expanduser(
    "~/Documents/rl/results_DME1b/gate_g0.json")))
FRAME_SKIP = G0["chosen_frame_skip"]
assert FRAME_SKIP == 40 and G0["passed"]
E.FRAME_SKIP = FRAME_SKIP
RES = os.path.expanduser("~/Documents/rl/results_DME1c")
os.makedirs(RES, exist_ok=True)
E.RES = RES

import dme1 as M
M.RES = RES
STEPS, SNAP = 500000, 5000                      # 100 snapshots, as before
M.STEPS, M.SNAP = STEPS, SNAP
M.ACTOR_STEPS = [100000, 200000, 300000, 400000, 500000]   # 5 evenly spaced
FIRST_SEED_OF_CELL = 40          # DM-E1: actor snapshots for this seed only


def declare():
    p = os.path.join(RES, "declared_DME1c.json")
    if os.path.exists(p):
        return
    import hashlib
    ev = E.VecPanda(128, seed=777); ev.reset()
    q = np.array([d.qpos.copy() for d in ev.d])
    blob = np.concatenate([q.ravel(), ev.nut.ravel(), ev.phi.ravel()]).astype(np.float64)
    json.dump(dict(
        inherits="DM-E1 / DM-E1b exactly; the ONLY change is the budget",
        budget=STEPS, snapshot_every=SNAP, actor_steps=M.ACTOR_STEPS,
        frame_skip=FRAME_SKIP, g0=G0,
        eval_starts_md5=hashlib.md5(blob.tobytes()).hexdigest(),
        eval_starts_note="VecPanda(128, seed=777).reset(); deterministic, "
                         "md5-checked, identical to DM-E1b's",
        asset="shared from results_DME1/asset/ (Menagerie cda5236f)",
        g3=dict(seeds=[80, 81], bar=0.80, saves_actor=True),
        contingency="if G-3 fails at 500k, halt either way: plateaued means a "
                    "real asymptote (frame-skip 60 is then the author's "
                    "question); still rising means do not raise the budget "
                    "unasked",
        dme1b_extrapolation=dict(seed80_total=315000, seed81_total=385000,
                                 note="on record as a calibration check only"),
        phase1=dict(arms=["E1-0", "E1-P", "E6-0", "E6-P"], w=0.25,
                    seeds=list(range(40, 46)), runs=24),
        registered="E-1..E-4 as in DM-E1; E-5 already passed in DM-E1b "
                   "(results_DME1b/score_E5.json), carried forward"),
        open(p, "w"), indent=1)


def g3(seeds):
    ev = M.EvalSet()
    out = {}
    for sd in seeds:
        rows = M.run("E1-0", 0.0, sd, ev, steps=STEPS, snap=SNAP,
                     save_first=True, tag="g3_")
        rc = np.array([r["reach_success"] for r in rows])
        st = np.array([r["step"] for r in rows])
        cross = st[np.flatnonzero(rc >= 0.80)[0]] if (rc >= 0.80).any() else None
        out[f"seed{sd}"] = dict(
            final_reach=float(rc[-5:].mean()), final_success=float(
                np.mean([r["success"] for r in rows[-5:]])),
            max_reach=float(rc.max()),
            first_cross_080=(int(cross) if cross is not None else None),
            last10_minus_prev10=float(rc[-10:].mean() - rc[-20:-10].mean()),
            plateaued=bool(rc[-10:].mean() - rc[-20:-10].mean() < 0.02))
    out["passed"] = bool(all(v["final_reach"] >= 0.80
                             for v in out.values() if isinstance(v, dict)))
    out["both_plateaued"] = bool(all(v["plateaued"] for v in out.values()
                                     if isinstance(v, dict)))
    tag = "_".join(str(x) for x in seeds)
    json.dump(out, open(os.path.join(RES, f"gate_g3_{tag}.json"), "w"), indent=1)
    print(json.dumps(out, indent=1), flush=True)


def main():
    declare()
    a = sys.argv[1:]
    if a[0] == "g3":
        g3([int(x) for x in a[1:]] or [80, 81])
    else:
        # Phase 1, actor snapshots exactly as DM-E1 registered them:
        # "Actor-only snapshots for the first seed of every cell at 5 evenly
        # spaced steps (declared exception)". First seed of every cell is 40,
        # so seed 40 saves M.ACTOR_STEPS (5 points over the 500k budget) and
        # seeds 41-45 save nothing: 4 cells x 5 = 20 actor files.
        # Critic checkpoints: none, ever.
        ev = M.EvalSet()
        for spec in a:
            arm, w, seed = spec.split(":")
            M.run(arm, float(w), int(seed), ev, steps=STEPS, snap=SNAP,
                  save_first=(int(seed) == FIRST_SEED_OF_CELL))
        print(f"[done] {a}", flush=True)


if __name__ == "__main__":
    main()
