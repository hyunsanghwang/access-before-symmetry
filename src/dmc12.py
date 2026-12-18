#!/usr/bin/env python3
"""DM-C12: register the interior dose optimum.

DM-C9 observed, unregistered and on four seeds, that success peaks at
w=0.25 rather than at the full dose. DM-C12 registers that: arms E6-0 and
E6-P at w in {0.10, 0.25, 0.50}, fresh seeds 70-77, 48 runs.

Setup is DM-C9's exactly: this module IMPORTS dmc9 and overrides only the
output directory and the seed block, so environment, eval starts,
extractor, orbit averaging, budget, snapshot cadence and run loop are the
same code objects.

dmc5.install() is MANDATORY and is NOT called by importing dmc5 or dmc9 --
dmc9 calls it inside main(), which this module never invokes. Without it
the eval starts are a different distribution. Called explicitly below and
checked by the replay verification before any run.
"""
import os, sys, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dmc9
import dmc5
import dmc_env as V
import dmc as D

KP = dmc5.install()

RES = os.path.expanduser("~/Documents/rl/results_DMC12")
os.makedirs(RES, exist_ok=True)

WS = [0.10, 0.25, 0.50]
SEEDS = list(range(70, 78))
ARMS = ["E6-0", "E6-P"]

dmc9.RES = RES
dmc9.SEEDS = SEEDS
dmc9.ACTOR_SEED = SEEDS[0]          # first seed per cell = 70
assert dmc9.STEPS == 300000 and dmc9.SNAP == 3000
assert all(a in dmc9.ARMS for a in ARMS)


def specs():
    return [f"{a}:{w}:{s}" for s in SEEDS for w in WS for a in ARMS]


def declare():
    import hashlib
    p = os.path.join(RES, "declared_DMC12.json")
    if os.path.exists(p):
        return json.load(open(p))
    ev = D.EvalSet()
    blob = np.concatenate([ev.qpos.ravel(), ev.qvel.ravel(), ev.nut.ravel(),
                           ev.phi.ravel(), ev.chi.ravel()]).astype(np.float64)
    rec = dict(
        question="is the dose optimum interior, and does the 2x2 gap persist "
                 "across the useful dose range?",
        inherits="DM-C9 exactly (module imported, not copied); only the "
                 "output dir and the seed block differ",
        install=dict(kp=KP, narrow_starts=True,
                     note="dmc5.install() called explicitly at import; "
                          "importing dmc9 does NOT call it"),
        swept=dict(arms=ARMS, w=WS, seeds=SEEDS, n_runs=len(specs())),
        budget=dmc9.STEPS, snapshot_every=dmc9.SNAP,
        endpoints_read_not_rerun=dict(
            w0="analytic blind rate 1/6, plus DM-C9's w=0 cells (seeds 22-25)",
            w1="DM-C9's w=1.0 cells (seeds 22-25)",
            source="results_DMC9/scores_DMC9.json, read at analysis time"),
        eval_starts=dict(n=ev.n, seed=777,
                         md5=hashlib.md5(blob.tobytes()).hexdigest(),
                         expected="da0dc74932a2dbc3a3599bf1af6c3f47"),
        registered=dict(
            Q1="for EACH arm, the best mean success over {0.10,0.25,0.50} "
               "exceeds its w=1.0 value with CI excluding 0 (cross-session, "
               "labelled: 8 fresh seeds against DM-C9's 4)",
            Q2="the profile has an interior maximum: for each arm the best "
               "interior cell exceeds BOTH its w=0.10 and w=0.50 cells; if "
               "the peak sits at an endpoint of the swept set, report that "
               "as the finding and do not force an interior reading",
            Q3="at every swept w, E6-P - E6-0 on success is positive with CI "
               "excluding 0 (paired by seed)"),
        floor_rule="no success comparison unless both arms' reach >= 0.30",
        reporting="fresh-seed and DM-C9-seed values side by side, NEVER pooled",
        bootstrap=dict(resamples=10000, unit="seed", interval="percentile"),
        final_value="mean of the last five snapshots",
        actor_policy="dmc9's: first seed of each cell (70) at 5 evenly spaced "
                     "steps; critic checkpoints 0")
    json.dump(rec, open(p, "w"), indent=1)
    return rec


def main():
    declare()
    a = sys.argv[1:]
    if a and a[0] == "listspecs":
        print(" ".join(specs())); return
    ev = D.EvalSet()
    for spec in a:
        arm, w, seed = spec.split(":")
        dmc9.run(arm, float(w), int(seed), ev)
    print(f"[done] {a}", flush=True)


if __name__ == "__main__":
    main()
