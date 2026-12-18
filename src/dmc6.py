#!/usr/bin/env python3
"""DM-C6: the registered fixed-budget comparison on the simulated arm.

Environment, learner and architecture are DM-C5's exactly; only the seeds and
the analysis differ. DM-C5's pilot seeds 0-1 are excluded from scoring, so
this session uses seeds 2-9 (eight new seeds per arm).

Budget 300k steps, declared from the pilot and not tuned. Snapshots every 3k
on the same 128 fixed starts: success, reach-success, return.
"""
import os, sys, csv, json, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dmc5                           # environment, extractor, run(), guard
import dmc_env as V
import dmc as D

RES = os.path.expanduser("~/Documents/rl/results_DMC6")
os.makedirs(RES, exist_ok=True)
STEPS, SNAP = 300000, 3000
SEEDS = list(range(2, 10))            # 8 new seeds; pilot used 0 and 1
ACTOR_SEED = SEEDS[0]                 # "seed 0 of each arm" -> the first SCORED
ACTOR_STEPS = [60000, 120000, 180000, 240000, 300000]
ARMS = ["E1-0", "E6-0", "E1-D", "E1-P", "E6-P"]


def declare():
    p = os.path.join(RES, "declared_DMC6.json")
    if os.path.exists(p):
        return
    cfg = dict(
        inherits="DM-C5 exactly (src/dmc5.py): environment, learner, architecture",
        environment="DM-C3 config (b) with the FULL reward; sigma %.2f, tolerance "
                    "%.2f, %d-step episodes, position targets, narrow starts"
                    % (V.SIGMA, V.D_TOL, V.EP_LEN),
        learner="SB3 SAC, custom features extractor 256-256-64 GELU, "
                "share_features_extractor=False, SB3 defaults otherwise, "
                "gamma=%.2f from the task" % V.GAMMA,
        budget=STEPS, snapshot_every=SNAP, seeds=SEEDS,
        seeds_note="DM-C5's pilot seeds 0-1 are excluded from scoring",
        actor_snapshots=dict(seed=ACTOR_SEED, steps=ACTOR_STEPS,
                             note="the protocol says 'seed 0 of each arm'; seeds "
                                  "0-1 are excluded here, so the first SCORED "
                                  "seed is used and the choice is declared"),
        arms=ARMS,
        projection_guard=dict(threshold=1e-4,
                              production_float32={e: dmc5.check_projection(e) for e in ("E1", "E6", "D")},
                              float64_replica={e: dmc5.check_projection(e, f64=True) for e in ("E1", "E6", "D")},
                              note="a genuine mismatch is O(1) (encoding D); E1/E6 "
                                   "residuals are float32 precision"),
        primary_metrics=dict(
            final_success="mean success over the last 5 snapshots",
            final_return="mean return over the same window",
            auc="area under the success curve, normalised by the budget, i.e. the "
                "time-average success over the run (dimensionless, in [0,1])"),
        inference=dict(bootstrap_resamples=10000, unit="seed",
                       generator_seed=20261017, interval="percentile 2.5/97.5"),
        registered={
            "F-1": "E6-0 - E1-0 in final success > 0 with CI excluding 0; same for AUC",
            "F-2": "E1-D - E1-0 final-success CI includes 0, AND E6-0 - E1-D CI excludes 0",
            "F-3": "E1-P final success <= E1-0's (direction only)",
            "F-4": "E6-P - E6-0 final-success CI includes 0 or favours E6-P",
            "F-5": "E6-0 - E1-0 in final REACH-success: CI reported; registered in "
                   "direction only as not negative (upper bound > 0)"})
    json.dump(cfg, open(p, "w"), indent=1)


def main():
    """Arguments are arm:seed pairs, e.g. `E1-0:2 E6-0:2`, so the 40 runs can be
    sharded freely; per-arm CSVs are assembled at analysis time."""
    dmc5.install()
    declare()
    ev = D.EvalSet()
    jobs = [(a.split(":")[0], int(a.split(":")[1])) for a in sys.argv[1:]]
    print(f"[DMC6] {len(jobs)} runs: {jobs}", flush=True)
    for arm, seed in jobs:
        enc, proj = dmc5.ARMS[arm]
        save = ACTOR_STEPS if seed == ACTOR_SEED else ()
        dmc5.RES = RES; V.RES = RES; D.RES = RES
        dmc5.run(f"{arm.replace('-','_')}_s{seed}", enc, proj, seed, STEPS, SNAP,
                 ev, save)
        open(os.path.join(RES, f"DONE_{arm.replace('-','_')}_s{seed}"),
             "w").write(time.strftime("%F %T"))
    print(f"[done] {jobs}", flush=True)


if __name__ == "__main__":
    main()
