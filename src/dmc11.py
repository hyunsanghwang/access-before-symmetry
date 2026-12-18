#!/usr/bin/env python3
"""DM-C11: complete the d=6 2x2 at the matched dose w=0.25.

The v2 draft flags that the d=6 interaction (+0.644) and the d=12
interaction (+0.184) were measured at different doses -- w=1 and w=0.25 --
so the ceiling account for the compression is one of two uncontrolled
explanations. DM-C9 already holds E1-0, E6-0 and E6-P at w=0.25 on seeds
22-25; the missing cell is E1-P. This runs it, which makes the d=6
interaction computable at the same dose as d=12.

Setup is DM-C9's exactly: this module IMPORTS dmc9 and overrides only the
output directory and the arm table, so the environment, eval starts,
extractor, orbit averaging, budget, snapshot cadence and run loop are the
same code objects. The invariance assert in dmc9.run fires for any
projected arm, and E1-P is projected, so it is active in every run here.
"""
import os, sys, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dmc9
import dmc5

# dmc5.install() is MANDATORY and is NOT called by importing dmc5 or dmc9 --
# dmc9 calls it inside main(), which this module never invokes. Without it
# the eval starts are a different distribution (digest 30fd1d4c..., and
# replaying DM-C9 actors fails to reproduce their records). Verified by the
# replay check before any run.
KP = dmc5.install()
import dmc_env as V
import dmc as D

RES = os.path.expanduser("~/Documents/rl/results_DMC11")
os.makedirs(RES, exist_ok=True)

W = 0.25
SEEDS = [22, 23, 24, 25]
ARM = "E1-P"

# --- override dmc9's module state; dmc9.run reads these at call time ---
dmc9.RES = RES
dmc9.ARMS = dict(dmc9.ARMS)
dmc9.ARMS[ARM] = ("E1", True)    # as in dmc5.ARMS
assert dmc9.STEPS == 300000 and dmc9.SNAP == 3000
assert dmc9.SEEDS == SEEDS


def declare():
    import hashlib
    p = os.path.join(RES, "declared_DMC11.json")
    if os.path.exists(p):
        return json.load(open(p))
    ev = D.EvalSet()
    blob = np.concatenate([ev.qpos.ravel(), ev.qvel.ravel(), ev.nut.ravel(),
                           ev.phi.ravel(), ev.chi.ravel()]).astype(np.float64)
    md5 = hashlib.md5(blob.tobytes()).hexdigest()
    rec = dict(
        question="what is the d=6 interaction at the matched dose w=0.25?",
        inherits="DM-C9 exactly (module imported, not copied); only the "
                 "output dir and the arm table differ",
        install=dict(kp=KP, narrow_starts=True,
                     note="dmc5.install() called explicitly at import; "
                          "importing dmc9 does NOT call it"),
        missing_cell=ARM, w=W, seeds=SEEDS, n_runs=len(SEEDS),
        budget=dmc9.STEPS, snapshot_every=dmc9.SNAP,
        read_not_rerun=["E1-0 w=0.25 seeds 22-25 (results_DMC9)",
                        "E6-0 w=0.25 seeds 22-25 (results_DMC9)",
                        "E6-P w=0.25 seeds 22-25 (results_DMC9)"],
        eval_starts=dict(n=ev.n, seed=777, md5=md5,
                         expected="da0dc74932a2dbc3a3599bf1af6c3f47",
                         verified_by="replaying results_DMC9 actors against "
                                     "their recorded reach/success/return"),
        registered=dict(
            N1="the d=6 interaction at w=0.25, (E6P-E1P)-(E60-E10) on "
               "success, is positive with CI excluding 0 (seed bootstrap "
               "over the four matched seeds, 10,000 resamples)"),
        descriptive="compare with DM-D1's +0.184 at the same dose, read from "
                    "results_DMD1/ at analysis time; 4 seeds here against 8 "
                    "there, labelled cross-session",
        floor_rule="no success comparison unless both arms' reach >= 0.30",
        actor_policy="dmc9's: first seed of the cell (22) at 5 evenly spaced "
                     "steps; critic checkpoints 0",
        final_value="mean of the last five snapshots")
    json.dump(rec, open(p, "w"), indent=1)
    return rec


def main():
    declare()
    a = sys.argv[1:]
    if a and a[0] == "listseeds":
        print(" ".join(str(s) for s in SEEDS)); return
    ev = D.EvalSet()
    for sd in (int(x) for x in a) if a else SEEDS:
        dmc9.run(ARM, W, sd, ev)
    print(f"[done] {a or SEEDS}", flush=True)


if __name__ == "__main__":
    main()
