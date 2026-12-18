#!/usr/bin/env python3
"""DM-C9: does the alignment term's yaw-dependent content cost the
unconstrained critic its reaching?

Setup is DM-C6's exactly -- SB3 SAC, matched GELU extractor,
share_features_extractor=False, full environment, 300k steps, the 128 fixed
starts -- except that the alignment weight w varies over {0, 0.25, 0.5, 1.0}.
Arms E1-0, E6-0, E6-P; 4 new seeds per cell (22-25); 48 runs.

Every snapshot logs reach-success, success, return and the critic's orbit
variance under Z/6. For E6-P that is ~0 by construction and is asserted.
"""
import os, sys, csv, json, time
import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dmc5
import dmc_env as V
import dmc as D

RES = os.path.expanduser("~/Documents/rl/results_DMC9")
os.makedirs(RES, exist_ok=True)
STEPS, SNAP = 300000, 3000
SEEDS = [22, 23, 24, 25]
ACTOR_SEED = SEEDS[0]
ACTOR_STEPS = [60000, 120000, 180000, 240000, 300000]
WS = [0.0, 0.25, 0.5, 1.0]
ARMS = {"E1-0": ("E1", False), "E6-0": ("E6", False), "E6-P": ("E6", True)}


def wtag(w):
    return f"w{str(w).replace('.', 'p')}"


def run(arm, w, seed, ev):
    enc, project = ARMS[arm]
    name = f"{arm.replace('-', '_')}_{wtag(w)}_s{seed}"
    V.W_ALIGN = float(w)                      # read at call time by V.reward
    t0 = time.time()
    model = SAC("MlpPolicy", dmc5.ArmEnv(enc, seed=5000 + seed), seed=seed,
                gamma=V.GAMMA, device=dmc5.DEV, verbose=0,
                policy_kwargs=dict(features_extractor_class=dmc5.Encoder,
                                   features_extractor_kwargs=dict(activation="gelu"),
                                   share_features_extractor=False))
    if project:
        model.policy.critic.features_extractor.project = True
        model.policy.critic_target.features_extractor.project = True
        assert model.policy.actor.features_extractor.project is False
    save = set(ACTOR_STEPS) if seed == ACTOR_SEED else set()
    rows = []

    class Snap(BaseCallback):
        def _on_step(self):
            t = self.num_timesteps
            if t % SNAP == 0:
                ret, suc, reach = dmc5.evaluate(self.model, enc, ev)
                row = dict(step=int(t), base_return=ret, success=suc,
                           reach_success=reach, W1_Z6=dmc5.w1(self.model, enc))
                rows.append(row)
                if len(rows) == 1 and project:
                    assert row["W1_Z6"] < 1e-8, f"{name}: critic not invariant"
            if t in save:
                torch.save({"actor": self.model.policy.actor.state_dict(),
                            "enc": enc, "project": project, "w": float(w)},
                           os.path.join(RES, f"actor_{name}_{t}.pt"))
            return True

    model.learn(total_timesteps=STEPS, callback=Snap(), log_interval=10000)
    with open(os.path.join(RES, f"snaps_{name}.csv"), "w", newline="") as f:
        w_ = csv.DictWriter(f, list(rows[0].keys())); w_.writeheader(); w_.writerows(rows)
    L = rows[-1]
    print(f"[DMC9] {name}: reach {L['reach_success']:.3f} succ {L['success']:.3f} "
          f"ret {L['base_return']:.2f} W1 {L['W1_Z6']:.1e} "
          f"({time.time()-t0:.0f}s)", flush=True)
    open(os.path.join(RES, f"DONE_{name}"), "w").write(time.strftime("%F %T"))


def declare():
    p = os.path.join(RES, "declared_DMC9.json")
    if os.path.exists(p):
        return
    json.dump(dict(
        inherits="DM-C6 exactly (src/dmc6.py, src/dmc5.py) except the alignment weight",
        w_values=WS, arms=list(ARMS), seeds=SEEDS, budget=STEPS, snapshot_every=SNAP,
        n_runs=len(WS) * len(ARMS) * len(SEEDS),
        actor_snapshots=dict(seed=ACTOR_SEED, steps=ACTOR_STEPS,
                             note="the protocol says 'seed 0 of every cell'; the "
                                  "seeds here are 22-25, so the first seed of each "
                                  "cell is used and the choice declared. DM-C7 "
                                  "omitted these; DM-C8 could not evaluate E6-W "
                                  "as a result."),
        logged_per_snapshot=["reach_success", "success", "base_return", "W1_Z6"],
        registered={
            "I-1": "for E1-0 and E6-0, final reach-success decreases with w "
                   "(Spearman over the 16 runs per arm < 0, CI excluding 0)",
            "I-2": "for E6-P the reach-vs-w slope is flatter than E6-0's "
                   "(bootstrap CI of the slope difference excluding 0)",
            "I-3": "across all unconstrained runs and snapshots, critic W1 "
                   "correlates negatively with reach-success (pooled Spearman "
                   "< 0, CI excluding 0)",
            "I-4": "anchor: at w = 0 all three arms reach >= 0.80"},
        refutation="if I-1 fails the interference account is refuted; that is "
                   "the headline",
        inference=dict(bootstrap_resamples=10000, unit="seed",
                       generator_seed=20261019)),
        open(p, "w"), indent=1)


def main():
    dmc5.install()
    dmc5.RES = RES; V.RES = RES; D.RES = RES
    declare()
    ev = D.EvalSet()
    for spec in sys.argv[1:]:
        arm, w, seed = spec.split(":")
        run(arm, float(w), int(seed), ev)
    print(f"[done] {sys.argv[1:]}", flush=True)


if __name__ == "__main__":
    main()
