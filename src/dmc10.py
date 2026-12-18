#!/usr/bin/env python3
"""DM-C10: is the critic the channel? The lambda-mixed critic at fixed dose.

DM-C9 showed the alignment term's yaw content costs reaching, and that the
constraint shields it, but could not show the critic's representation is the
CHANNEL: its I-3 passed only pooled and decomposed into the dose gradient.
DM-C10 holds the dose fixed at w=1.0 -- where DM-C9 measured the largest
unconstrained deficit -- and intervenes on the critic directly.

Environment: DM-C6's stylized reacher exactly (dmc_env/dmc/dmc5, narrow
starts, tuned actuator), learner SB3 SAC as DM-C9, E6 encoding throughout.

DECLARED DEVIATION FROM THE WRITTEN FORMULA, and why.
The protocol writes the intervention on Q:
    Q_lam(s,a) = (1-lam) Q(s,a) + lam * (1/6) sum_k Q(g_k s, a)
and separately requires lam=0 to be bit-compatible with E6-0's code path and
lam=1 with E6-P's. Those two requirements are incompatible. DM-C6 applies its
averaging at the FEATURES extractor -- `Encoder.forward` averages the 64-d
features over the six rotations and the Q head then acts on that average --
so E6-P's critic is head(mean_k f(g_k s)), whereas the written formula's
lam=1 endpoint is mean_k head(f(g_k s)). The head is a nonlinear MLP, so
these are different functions; both are Z/6-invariant, but only the first is
E6-P.

The bit-compatibility requirement is the checkable one, and C-3 anchors both
endpoints to DM-C9's E6-0 and E6-P numbers, so the mixing is applied where
DM-C6's averaging lives:
    f_lam(s) = (1-lam) f(s) + lam * (1/6) sum_k f(g_k s)
giving f_lam = f exactly at lam=0 and f_lam = E6-P's features exactly at
lam=1, both verified by a 1k-step diff before launch.

This does not weaken C-2's licence: lam still varies only the critic's
function space, at fixed reward, encoding, dose, learner and actor (the
actor's extractor stays at lam=0). It does mean "the critic's non-invariant
content" is being removed in feature space rather than in value space, which
is how DM-C6 and every prior session defined it.
"""
import os, sys, csv, json, time
import numpy as np
import torch
import torch.nn as nn
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dmc5
import dmc_env as V
import dmc as D

KP = dmc5.install()
G = dmc5.G
PHI_SLOTS = dmc5.PHI_SLOTS

RES = os.path.expanduser("~/Documents/rl/results_DMC10")
os.makedirs(RES, exist_ok=True)
STEPS, SNAP = 300000, 3000
SEEDS = list(range(60, 66))
ACTOR_SEED = SEEDS[0]
ACTOR_STEPS = [60000, 120000, 180000, 240000, 300000]
LAMBDAS = [0.0, 0.25, 0.5, 0.75, 1.0]
W_FIXED = 1.0
ENC = "E6"


class MixEncoder(BaseFeaturesExtractor):
    """DM-C6's Encoder with a mixing weight on the orbit average.

    lam=0 reproduces Encoder(project=False) and lam=1 reproduces
    Encoder(project=True), operation for operation -- the rotation loop below
    is copied from dmc5.Encoder.forward so the arithmetic is identical.
    """

    def __init__(self, observation_space, activation="gelu"):
        super().__init__(observation_space, features_dim=64)
        act = nn.GELU if activation == "gelu" else nn.ReLU
        self.net = nn.Sequential(nn.Linear(observation_space.shape[0], 256), act(),
                                 nn.Linear(256, 256), act(), nn.Linear(256, 64))
        self.lam = 0.0

    def _orbit_mean(self, x):
        c, s = x[:, PHI_SLOTS[0]], x[:, PHI_SLOTS[1]]
        outs = []
        for j in range(V.NSYM):
            cg, sg = float(np.cos(j * G)), float(np.sin(j * G))
            xr = x.clone()
            xr[:, PHI_SLOTS[0]] = c * cg - s * sg
            xr[:, PHI_SLOTS[1]] = s * cg + c * sg
            outs.append(self.net(xr))
        return torch.stack(outs, 0).mean(0)

    def forward(self, x):
        if self.lam == 0.0:
            return self.net(x)
        if self.lam == 1.0:
            return self._orbit_mean(x)
        return (1.0 - self.lam) * self.net(x) + self.lam * self._orbit_mean(x)


def ltag(lam):
    return f"lam{str(lam).replace('.', 'p')}"


def build(seed, lam, w=W_FIXED):
    V.W_ALIGN = float(w)
    model = SAC("MlpPolicy", dmc5.ArmEnv(ENC, seed=5000 + seed), seed=seed,
                gamma=V.GAMMA, device=dmc5.DEV, verbose=0,
                policy_kwargs=dict(features_extractor_class=MixEncoder,
                                   features_extractor_kwargs=dict(activation="gelu"),
                                   share_features_extractor=False))
    model.policy.critic.features_extractor.lam = float(lam)
    model.policy.critic_target.features_extractor.lam = float(lam)
    assert model.policy.actor.features_extractor.lam == 0.0
    return model


def run(lam, seed, ev, steps=STEPS, snap=SNAP, tag="", save=True):
    name = f"{tag}{ltag(lam)}_s{seed}"
    t0 = time.time()
    model = build(seed, lam)
    saves = set(ACTOR_STEPS) if (save and seed == ACTOR_SEED) else set()
    rows = []

    class Snap(BaseCallback):
        def _on_step(self):
            t = self.num_timesteps
            if t % snap == 0:
                ret, suc, reach = dmc5.evaluate(self.model, ENC, ev)
                rows.append(dict(step=int(t), base_return=ret, success=suc,
                                 reach_success=reach,
                                 W1_Z6=dmc5.w1(self.model, ENC)))
                if len(rows) == 1 and lam == 1.0:
                    assert rows[0]["W1_Z6"] < 1e-8, f"{name}: not invariant"
            if t in saves:
                torch.save({"actor": self.model.policy.actor.state_dict(),
                            "enc": ENC, "lam": float(lam), "w": float(W_FIXED)},
                           os.path.join(RES, f"actor_{name}_{t}.pt"))
            return True

    model.learn(total_timesteps=steps, callback=Snap(), log_interval=10000)
    if lam == 1.0:
        fin = float(np.mean([r["W1_Z6"] for r in rows[-5:]]))
        assert fin < 1e-8, f"{name}: final-window W1={fin:.1e}"
    with open(os.path.join(RES, f"snaps_{name}.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    L = rows[-1]
    print(f"[DMC10] {name}: reach {L['reach_success']:.3f} succ {L['success']:.3f} "
          f"ret {L['base_return']:.2f} W1 {L['W1_Z6']:.1e} "
          f"({time.time()-t0:.0f}s)", flush=True)
    open(os.path.join(RES, f"DONE_{name}"), "w").write(time.strftime("%F %T"))
    return rows


def declare():
    import hashlib
    p = os.path.join(RES, "declared_DMC10.json")
    if os.path.exists(p):
        return json.load(open(p))
    ev = D.EvalSet()
    blob = np.concatenate([ev.qpos.ravel(), ev.qvel.ravel(), ev.nut.ravel(),
                           ev.phi.ravel(), ev.chi.ravel()]).astype(np.float64)
    json.dump(dict(
        question="is the critic's non-invariant content the channel?",
        environment="DM-C6's stylized reacher, unchanged", learner="SB3 SAC",
        encoding=ENC, w_fixed=W_FIXED,
        install=dict(kp=KP, narrow_starts=True),
        eval_starts=dict(n=ev.n, seed=777,
                         md5=hashlib.md5(blob.tobytes()).hexdigest()),
        lambdas=LAMBDAS, seeds=SEEDS, n_runs=len(LAMBDAS)*len(SEEDS),
        budget=STEPS, snapshot_every=SNAP,
        deviation=dict(
            written="Q_lam = (1-lam) Q + lam * mean_k Q(g_k s, a)",
            implemented="f_lam = (1-lam) f + lam * mean_k f(g_k s), at the "
                        "features extractor",
            reason="DM-C6 averages features, not Q values, so the written "
                   "formula's lam=1 endpoint is mean_k head(f(g_k s)) which "
                   "is NOT E6-P = head(mean_k f(g_k s)); the protocol's own "
                   "bit-compatibility requirement and C-3's anchoring to "
                   "DM-C9's endpoints are satisfiable only at the features "
                   "level",
            effect_on_C2="none: lam still varies only the critic's function "
                         "space at fixed reward, encoding, dose, learner and "
                         "actor"),
        registered=dict(
            C1="Spearman(final W1, lam) over 30 runs < 0, CI excluding 0; "
               "and lam=1 cell's W1 < 1e-8 every seed",
            C2="Spearman(final reach, lam) over 30 runs > 0, CI excluding 0",
            C3="lam=0 reach within +-0.15 of DM-C9 E6-0 at w=1; lam=1 within "
               "+-0.15 of DM-C9 E6-P at w=1 (cross-session, labelled)",
            C4="reach-vs-lam profile monotone non-decreasing cell-to-cell in "
               "means; a mid-lam dip or plateau is a finding, not smoothed",
            floor_rule="no success comparison unless both arms' reach >= 0.30"),
        bootstrap=dict(resamples=10000, unit="seed", interval="percentile"),
        final_value="mean of the last five snapshots",
        actor_policy="first seed per cell (60) at 5 evenly spaced steps "
                     "(declared exception); critic checkpoints 0"),
        open(p, "w"), indent=1)
    return json.load(open(p))


def main():
    declare()
    a = sys.argv[1:]
    if a[0] == "listspecs":
        print(" ".join(f"{l}:{s}" for s in SEEDS for l in LAMBDAS)); return
    ev = D.EvalSet()
    for spec in a:
        lam, seed = spec.split(":")
        run(float(lam), int(seed), ev)
    print(f"[done] {a}", flush=True)


if __name__ == "__main__":
    main()
