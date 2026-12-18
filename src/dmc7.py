#!/usr/bin/env python3
"""DM-C7 Parts B and C. Everything is inherited from DM-C6 unless stated.

Part B -- E6-W: the E6 encoding with the critic averaged over a WRONG group,
rotations of the nut's yaw by multiples of 45 degrees (8 copies). The nut has
6 faces, so Z/8 is not a symmetry of the reward; if E6-W matches E6-P, the
benefit of imposition is averaging rather than symmetry.

Part C -- E6-0 and E6-P at 900k steps (3x DM-C6's budget), 4 new seeds each:
does the unconstrained lifted arm converge to the constrained one's level
(a speed-up) or plateau below it (a ceiling)?
"""
import os, sys, csv, json, time
import numpy as np
import torch
import torch.nn as nn
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dmc5                           # env, extractor, evaluate, w1, install
import dmc_env as V
import dmc as D

RES = os.path.expanduser("~/Documents/rl/results_DMC7")
os.makedirs(RES, exist_ok=True)
DEV = dmc5.DEV
PHI = dmc5.PHI_SLOTS                  # (15, 16)
H6 = (19, 20)                         # cos 6phi, sin 6phi
NW = 8                                # the WRONG group's order
GW = 2 * np.pi / NW                   # 45 degrees
PART_B_SEEDS, PART_C_SEEDS = list(range(10, 18)), list(range(18, 22))
B_STEPS, B_SNAP = 300000, 3000
C_STEPS, C_SNAP = 900000, 9000


def rot_wrong(x, j):
    """Rotate the observation's phi content by j*45 degrees, consistently:
    (cos phi, sin phi) by j*45 and (cos 6phi, sin 6phi) by j*270, since
    6 * 45 = 270."""
    cg, sg = float(np.cos(j * GW)), float(np.sin(j * GW))
    c6, s6 = float(np.cos(6 * j * GW)), float(np.sin(6 * j * GW))
    xr = x.clone() if torch.is_tensor(x) else x.copy()
    c, s = x[:, PHI[0]], x[:, PHI[1]]
    xr[:, PHI[0]] = c * cg - s * sg
    xr[:, PHI[1]] = s * cg + c * sg
    a, b = x[:, H6[0]], x[:, H6[1]]
    xr[:, H6[0]] = a * c6 - b * s6
    xr[:, H6[1]] = b * c6 + a * s6
    return xr


def check_wrong_rotation():
    """The rotation must equal obs(phi + 45 deg) at production precision."""
    rng = np.random.default_rng(0)
    s = rng.uniform(-2, 2, (512, 11))
    s2 = s.copy(); s2[:, 8] = s[:, 8] + GW
    o = V.obs(s.astype(np.float32), "E6").astype(np.float64)
    o2 = V.obs(s2.astype(np.float32), "E6").astype(np.float64)
    return float(np.abs(rot_wrong(o, 1) - o2).max())


def check_not_a_symmetry(n=4096, seed=5):
    """Z/8 on the nut's yaw must NOT leave the reward unchanged. Reported
    beside the Z/6 deviation, which is ~0 by construction."""
    rng = np.random.default_rng(seed)
    q = rng.uniform(-2.5, 2.5, (n, 3))
    rr = rng.uniform(V.R_IN, V.R_OUT, n); th = rng.uniform(-np.pi, np.pi, n)
    nut = np.stack([rr * np.cos(th), rr * np.sin(th)], 1)
    phi = rng.uniform(-np.pi, np.pi, n)
    u = rng.uniform(-1, 1, (n, 3))
    base, _, _ = V.reward(q, nut, phi, u)
    w8, _, _ = V.reward(q, nut, phi + GW, u)
    w6, _, _ = V.reward(q, nut, phi + 2 * np.pi / V.NSYM, u)
    return dict(max_dev_under_45deg=float(np.abs(w8 - base).max()),
                max_dev_under_60deg=float(np.abs(w6 - base).max()),
                reward_range=[float(base.min()), float(base.max())])


class WrongEncoder(BaseFeaturesExtractor):
    """DM-C5's encoder, averaging over the WRONG group when projecting."""

    def __init__(self, observation_space, activation="gelu"):
        super().__init__(observation_space, features_dim=64)
        act = nn.GELU if activation == "gelu" else nn.ReLU
        self.net = nn.Sequential(nn.Linear(observation_space.shape[0], 256), act(),
                                 nn.Linear(256, 256), act(), nn.Linear(256, 64))
        self.project = False

    def forward(self, x):
        if not self.project:
            return self.net(x)
        return torch.stack([self.net(rot_wrong(x, j)) for j in range(NW)], 0).mean(0)


def w1_group(model, enc, order, n=512, seed=123):
    """Orbit variance of the critic's Q under rotations of order `order`."""
    rng = np.random.default_rng(seed)
    s = np.zeros((n, 11), np.float32)
    s[:, :3] = rng.uniform(-2.5, 2.5, (n, 3)); s[:, 3:6] = rng.uniform(-2, 2, (n, 3))
    rr = rng.uniform(V.R_IN, V.R_OUT, n); th = rng.uniform(-np.pi, np.pi, n)
    s[:, 6] = rr * np.cos(th); s[:, 7] = rr * np.sin(th)
    s[:, 8] = rng.uniform(-np.pi, np.pi, n)
    a = torch.from_numpy(rng.uniform(-1, 1, (n, 3)).astype(np.float32)).to(DEV)
    qs = []
    with torch.no_grad():
        for j in range(order):
            sj = s.copy(); sj[:, 8] += j * 2 * np.pi / order
            o = torch.from_numpy(V.obs(sj, enc)).to(DEV)
            qs.append(torch.min(*model.policy.critic(o, a)).cpu().numpy())
    return float(np.stack(qs).var(0).mean())


def run(name, enc, mode, seed, steps, snap, ev):
    """mode: '0' plain, 'P' right group (DM-C5's extractor), 'W' wrong group."""
    t0 = time.time()
    cls = WrongEncoder if mode == "W" else dmc5.Encoder
    model = SAC("MlpPolicy", dmc5.ArmEnv(enc, seed=5000 + seed), seed=seed,
                gamma=V.GAMMA, device=DEV, verbose=0,
                policy_kwargs=dict(features_extractor_class=cls,
                                   features_extractor_kwargs=dict(activation="gelu"),
                                   share_features_extractor=False))
    if mode in ("P", "W"):
        model.policy.critic.features_extractor.project = True
        model.policy.critic_target.features_extractor.project = True
        assert model.policy.actor.features_extractor.project is False
    rows = []

    class Snap(BaseCallback):
        def _on_step(self):
            t = self.num_timesteps
            if t % snap == 0:
                ret, suc, reach = dmc5.evaluate(self.model, enc, ev)
                row = dict(step=int(t), base_return=ret, success=suc,
                           reach_success=reach,
                           W1_Z6=w1_group(self.model, enc, 6),
                           W1_Z8=w1_group(self.model, enc, 8))
                rows.append(row)
                if len(rows) == 1:
                    if mode == "P":
                        assert row["W1_Z6"] < 1e-8, f"{name}: Z/6 not imposed"
                    if mode == "W":
                        assert row["W1_Z8"] < 1e-8, f"{name}: Z/8 not imposed"
            return True

    model.learn(total_timesteps=steps, callback=Snap(), log_interval=10000)
    with open(os.path.join(RES, f"snaps_{name}.csv"), "w", newline="") as f:
        w_ = csv.DictWriter(f, list(rows[0].keys())); w_.writeheader(); w_.writerows(rows)
    L = rows[-1]
    print(f"[DMC7] {name}: succ {L['success']:.3f} reach {L['reach_success']:.3f} "
          f"ret {L['base_return']:.2f} W1_Z6 {L['W1_Z6']:.1e} W1_Z8 {L['W1_Z8']:.1e} "
          f"({time.time()-t0:.0f}s)", flush=True)
    open(os.path.join(RES, f"DONE_{name}"), "w").write(time.strftime("%F %T"))


def declare():
    p = os.path.join(RES, "declared_DMC7.json")
    if os.path.exists(p):
        return
    json.dump(dict(
        inherits="DM-C6 exactly (src/dmc6.py, src/dmc5.py)",
        partB=dict(arm="E6-W", seeds=PART_B_SEEDS, steps=B_STEPS, snap=B_SNAP,
                   wrong_group="Z/8 on the nut's yaw (45-degree rotations)",
                   rotation="(cos phi, sin phi) by j*45 deg and (cos 6phi, "
                            "sin 6phi) by j*270 deg, since 6*45 = 270",
                   rotation_check_vs_obs_phi_plus_45=check_wrong_rotation(),
                   rotation_threshold=1e-4,
                   not_a_symmetry=check_not_a_symmetry(),
                   registered={"B-1": "E6-W final success < E6-P's, CI of the "
                                      "difference excluding 0",
                               "B-2": "E6-W <= E6-0 (direction only)"}),
        partC=dict(arms=["E6-0", "E6-P"], seeds=PART_C_SEEDS, steps=C_STEPS,
                   snap=C_SNAP, registered="none; reported",
                   question="speed-up (E6-0 converges to E6-P) or ceiling "
                            "(E6-0 plateaus below)"),
        inference=dict(bootstrap_resamples=10000, unit="seed",
                       generator_seed=20261018)),
        open(p, "w"), indent=1)


def main():
    dmc5.install()
    dmc5.RES = RES; V.RES = RES; D.RES = RES
    declare()
    ev = D.EvalSet()
    for spec in sys.argv[1:]:
        kind, seed = spec.split(":"); seed = int(seed)
        if kind == "E6-W":
            run(f"E6_W_s{seed}", "E6", "W", seed, B_STEPS, B_SNAP, ev)
        elif kind == "E6-0L":
            run(f"E6_0L_s{seed}", "E6", "0", seed, C_STEPS, C_SNAP, ev)
        elif kind == "E6-PL":
            run(f"E6_PL_s{seed}", "E6", "P", seed, C_STEPS, C_SNAP, ev)
        else:
            raise SystemExit(f"unknown job {spec}")


if __name__ == "__main__":
    main()
