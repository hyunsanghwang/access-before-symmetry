#!/usr/bin/env python3
"""DM-C13: locate the imposition threshold, and test the compensation account.

DM-C10 found the benefit of orbit-averaging the critic is THRESHOLD-like:
reach runs 0.436, 0.357, 0.373, 0.736, 0.901 over lambda = 0, .25, .5, .75,
1, so the step sits somewhere in (0.5, 0.75). It also offered a labelled
account: for lambda < 1 the mixture is a REPARAMETERIZATION rather than a
constraint -- the critic can offset the averaged component by amplifying the
surviving one -- and the rising emergent W1 is that compensation measured.

Phase A locates the threshold. Phase B tests the account: anything taxing
weight growth should make the compensation costlier and move the threshold
DOWN, so critic-only weight decay should RAISE reach at a sub-threshold
lambda and LOWER the emergent W1 there.

Setup is DM-C10's exactly: this module IMPORTS dmc10 and overrides only the
output directory and the seed block. dmc10 calls dmc5.install() at import,
so the eval starts are the installed ones; verified by replay before launch.
Weight decay is applied by REPLACING the critic's optimizer with AdamW after
construction, at the learning rate SB3 built it with, over exactly the
parameters SB3 gave it. The actor's and entropy optimizers are untouched.
"""
import os, sys, json
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dmc10
import dmc5
import dmc_env as V
import dmc as D

RES = os.path.expanduser("~/Documents/rl/results_DMC13")
os.makedirs(RES, exist_ok=True)

LAMS_A = [0.5, 0.55, 0.625, 0.70, 0.75]     # 0.5 and 0.75 are re-anchors
SEEDS = list(range(80, 86))
WDS = [1e-4, 1e-3]

dmc10.RES = RES
dmc10.ACTOR_SEED = SEEDS[0]
assert dmc10.STEPS == 300000 and dmc10.SNAP == 3000
assert dmc10.W_FIXED == 1.0

_WD = None                       # set by the phase-B driver
_orig_build = dmc10.build


def _build(seed, lam, w=dmc10.W_FIXED):
    m = _orig_build(seed, lam, w)
    if _WD is not None:
        lr = m.lr_schedule(1)
        m.policy.critic.optimizer = torch.optim.AdamW(
            m.policy.critic.parameters(), lr=lr, weight_decay=float(_WD))
        # actor and entropy optimizers deliberately untouched
        assert not isinstance(m.policy.actor.optimizer, torch.optim.AdamW)
    return m


dmc10.build = _build


def wdtag(wd):
    return "wd" + f"{wd:.0e}".replace("-", "m").replace("+", "")


def specs_a():
    return [f"{l}:{s}" for s in SEEDS for l in LAMS_A]


def specs_b(lams):
    return [f"{l}:{wd}:{s}" for s in SEEDS for l in lams for wd in WDS]


def declare():
    import hashlib
    p = os.path.join(RES, "declared_DMC13.json")
    if os.path.exists(p):
        return json.load(open(p))
    ev = D.EvalSet()
    blob = np.concatenate([ev.qpos.ravel(), ev.qvel.ravel(), ev.nut.ravel(),
                           ev.phi.ravel(), ev.chi.ravel()]).astype(np.float64)
    rec = dict(
        question="where is the imposition threshold, and does taxing weight "
                 "growth move it down?",
        inherits="DM-C10 exactly (module imported, not copied); only the "
                 "output dir and seed block differ",
        install=dict(kp=dmc10.KP, note="dmc10 calls dmc5.install() at import"),
        eval_starts=dict(n=ev.n, seed=777,
                         md5=hashlib.md5(blob.tobytes()).hexdigest(),
                         expected="da0dc74932a2dbc3a3599bf1af6c3f47"),
        phaseA=dict(lams=LAMS_A, seeds=SEEDS, n_runs=len(specs_a()),
                    note="0.5 and 0.75 are re-anchors on a fresh seed block"),
        phaseB=dict(weight_decay=WDS, seeds=SEEDS, n_runs=len(SEEDS)*2*2,
                    lams="the two values straddling measured lambda*",
                    how="critic optimizer REPLACED with AdamW at SB3's own lr "
                        "over SB3's own critic parameter set; actor and "
                        "entropy optimizers untouched"),
        budget=dmc10.STEPS, snapshot_every=dmc10.SNAP, w=dmc10.W_FIXED,
        registered=dict(
            U1="reach is monotone non-decreasing in cell means across "
               "{0.5,0.55,0.625,0.70,0.75}; the largest single step "
               "localises lambda* to one interval",
            U2="at the sub-threshold lambda, weight decay increases reach "
               "(CI excluding 0)",
            U3="at the same cells, final emergent W1 decreases with weight "
               "decay (CI excluding 0)",
            note="a failed U-2/U-3 refutes the compensation account and is "
                 "the headline"),
        floor_rule="no success comparison unless both arms' reach >= 0.30",
        bootstrap=dict(resamples=10000, unit="seed", interval="percentile"),
        final_value="mean of the last five snapshots",
        actor_policy="dmc10's: first seed of each cell (80) at 5 evenly "
                     "spaced steps; critic checkpoints 0")
    json.dump(rec, open(p, "w"), indent=1)
    return rec


def main():
    global _WD
    declare()
    a = sys.argv[1:]
    if a[0] == "listA":
        print(" ".join(specs_a())); return
    if a[0] == "listB":
        print(" ".join(specs_b([float(x) for x in a[1:]]))); return
    ev = D.EvalSet()
    for spec in a:
        parts = spec.split(":")
        if len(parts) == 2:                       # phase A: lam:seed
            lam, sd = float(parts[0]), int(parts[1])
            _WD = None
            dmc10.run(lam, sd, ev)
        else:                                     # phase B: lam:wd:seed
            lam, wd, sd = float(parts[0]), float(parts[1]), int(parts[2])
            _WD = wd
            dmc10.run(lam, sd, ev, tag=f"{wdtag(wd)}_")
            _WD = None
    print(f"[done] {a}", flush=True)


if __name__ == "__main__":
    main()
