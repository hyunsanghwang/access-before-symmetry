#!/usr/bin/env python3
"""SB-A: DM-A2/DM-A3's headline replicated under Stable-Baselines3, plus the
accessibility law's activation prediction under RL.

Task, reward, horizon, gamma, budget, evaluation set, event definition and
analysis settings are DM-A2's, imported from dma2_env rather than restated.
The learner is SB3 SAC with the program's encoder as a custom features
extractor (256-256-64, GELU or ReLU) and SB3 defaults for everything else.

Constrained arms average the CRITIC's embedding over the nut's Z/6 orbit by
rotating the (cos phi, sin phi) observation slots by 60 degrees, encoding the
six rotated copies and averaging. The (cos 6phi, sin 6phi) slots are invariant
under that rotation and are left alone. The actor's extractor is plain.
"""
import os, sys, csv, json, time
import numpy as np
import torch
import torch.nn as nn
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dma2_env as V

RES = os.path.expanduser("~/Documents/rl/results_SBA")
os.makedirs(RES, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
STEPS, SNAP = 60000, 500
G = 2 * np.pi / V.D
PHI_SLOTS = (2, 3)                       # cos phi, sin phi in every encoding below

# arm -> (encoding, project, activation)
ARMS = {
    "E1-0":      ("E1", False, "gelu"),
    "E6-0":      ("E6", False, "gelu"),
    "E1-P":      ("E1", True,  "gelu"),
    "E6-P":      ("E6", True,  "gelu"),
    "E1-5":      ("E5", False, "gelu"),
    "E1-D":      ("D",  False, "gelu"),
    "E1-0-ReLU": ("E1", False, "relu"),
    "E6-0-ReLU": ("E6", False, "relu"),
}
OBS_DIM = {"E1": 4, "E6": 8, "E5": 8, "D": 8}


def obs_of(psi, phi, enc):
    """DM-A2's feature map, in numpy. Slots 2,3 are always (cos phi, sin phi)."""
    b = [np.cos(psi), np.sin(psi), np.cos(phi), np.sin(phi)]
    if enc in ("E6", "E5"):
        m = 6 if enc == "E6" else 5
        b += [np.cos(m * psi), np.sin(m * psi), np.cos(m * phi), np.sin(m * phi)]
    elif enc == "D":
        b = b + list(b)
    return np.stack(b, -1).astype(np.float32)


class NutEnv(gym.Env):
    """DM-A2's MDP. The 30-step limit is reported as `truncated`, never
    `terminated`, so the critic bootstraps at the horizon."""

    def __init__(self, enc, seed=0):
        self.enc = enc
        self.observation_space = spaces.Box(-1.0, 1.0, (OBS_DIM[enc],), np.float32)
        self.action_space = spaces.Box(-V.A_MAX, V.A_MAX, (1,), np.float32)
        self.rng = np.random.default_rng(seed)
        self.psi = self.phi = 0.0
        self.t = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.psi, self.phi = self.rng.uniform(0, 2 * np.pi, 2)
        self.t = 0
        return obs_of(self.psi, self.phi, self.enc), {}

    def step(self, a):
        a = float(np.clip(a, -V.A_MAX, V.A_MAX)[0])
        self.psi = self.psi + a
        r = float(V.reward(self.psi, self.phi, a))
        self.t += 1
        return (obs_of(self.psi, self.phi, self.enc), r, False,
                self.t >= V.EP_LEN, {})


class Encoder(BaseFeaturesExtractor):
    """The program's encoder: 256-256-64. `project` is set to True on the
    critic's copy only, after the model is built."""

    def __init__(self, observation_space, activation="gelu"):
        super().__init__(observation_space, features_dim=64)
        act = nn.GELU if activation == "gelu" else nn.ReLU
        din = observation_space.shape[0]
        self.net = nn.Sequential(nn.Linear(din, 256), act(),
                                 nn.Linear(256, 256), act(), nn.Linear(256, 64))
        self.project = False

    def forward(self, x):
        if not self.project:
            return self.net(x)
        B = x.shape[0]
        c, s = x[:, PHI_SLOTS[0]], x[:, PHI_SLOTS[1]]
        outs = []
        for j in range(V.D):
            cg, sg = np.cos(j * G), np.sin(j * G)
            xr = x.clone()
            xr[:, PHI_SLOTS[0]] = c * cg - s * sg      # cos(phi + jg)
            xr[:, PHI_SLOTS[1]] = s * cg + c * sg      # sin(phi + jg)
            outs.append(self.net(xr))
        return torch.stack(outs, 0).mean(0)


EVAL = None


def eval_set(n=256, seed=777):
    rng = np.random.default_rng(seed)
    return rng.uniform(0, 2 * np.pi, (n, 2))


def evaluate(model, enc, starts):
    """DM-A2's evaluation, verbatim: success = fraction of the 256 fixed starts
    whose LAST step has r >= 0.9."""
    psi, phi = starts[:, 0].copy(), starts[:, 1].copy()
    R = np.zeros(len(psi)); last = np.zeros(len(psi))
    for _ in range(V.EP_LEN):
        a, _ = model.predict(obs_of(psi, phi, enc), deterministic=True)
        a = np.clip(a[:, 0], -V.A_MAX, V.A_MAX)
        psi = psi + a
        last = V.reward(psi, phi, a)
        R += last
    return float(R.mean()), float((last >= 0.9).mean())


def w1(model, enc, n=1024, seed=123):
    """Orbit variance of the critic's Q under phi -> phi + 2pi/6."""
    rng = np.random.default_rng(seed)
    psi, phi = rng.uniform(0, 2 * np.pi, n), rng.uniform(0, 2 * np.pi, n)
    a = torch.from_numpy(rng.uniform(-V.A_MAX, V.A_MAX, (n, 1)).astype(np.float32)).to(DEV)
    qs = []
    with torch.no_grad():
        for j in range(V.D):
            o = torch.from_numpy(obs_of(psi, phi + j * G, enc)).to(DEV)
            q = torch.min(*model.policy.critic(o, a)).cpu().numpy()
            qs.append(q)
    return float(np.stack(qs).var(0).mean())


def check_projection(enc):
    """The critic's orbit average rotates slots (2,3) only. That reproduces
    obs(phi + 60 deg) exactly when every OTHER phi-dependent slot is invariant
    under the rotation -- true for E1 and E6, false for E5 and D, whose extra
    slots carry cos 5phi and a duplicate of cos phi. Guard it, so a constrained
    E5 or D arm cannot be added silently and be wrong."""
    rng = np.random.default_rng(0)
    psi, phi = rng.uniform(0, 2 * np.pi, 512), rng.uniform(0, 2 * np.pi, 512)
    o, o2 = obs_of(psi, phi, enc), obs_of(psi, phi + G, enc)
    c, s_ = o[:, PHI_SLOTS[0]].copy(), o[:, PHI_SLOTS[1]].copy()
    cg, sg = np.cos(G), np.sin(G)
    o[:, PHI_SLOTS[0]] = c * cg - s_ * sg
    o[:, PHI_SLOTS[1]] = s_ * cg + c * sg
    return float(np.abs(o - o2).max())


def run(arm, seed, starts):
    enc, project, act = ARMS[arm]
    if project:
        dev = check_projection(enc)
        assert dev < 1e-6, (f"orbit average invalid for encoding {enc}: rotating "
                            f"slots {PHI_SLOTS} misses other phi-dependent slots "
                            f"(max dev {dev:.2e})")
    name = f"{arm.replace('-', '_')}_s{seed}"
    t0 = time.time()
    env = NutEnv(enc, seed=5000 + seed)
    model = SAC("MlpPolicy", env, seed=seed, gamma=V.GAMMA, device=DEV, verbose=0,
                policy_kwargs=dict(features_extractor_class=Encoder,
                                   features_extractor_kwargs=dict(activation=act),
                                   share_features_extractor=False))
    if project:                       # critic only; the actor's extractor is plain
        model.policy.critic.features_extractor.project = True
        model.policy.critic_target.features_extractor.project = True
        assert model.policy.actor.features_extractor.project is False
    rows = []

    class Snap(BaseCallback):
        def _on_step(self):
            if self.num_timesteps % SNAP == 0:
                ret, suc = evaluate(self.model, enc, starts)
                row = dict(step=int(self.num_timesteps), base_return=ret,
                           success=suc, W1=w1(self.model, enc))
                rows.append(row)
                if len(rows) == 1 and project:
                    assert row["W1"] < 1e-8, f"{name}: critic not invariant ({row['W1']:.1e})"
            return True

    model.learn(total_timesteps=STEPS, callback=Snap(), log_interval=10000)
    with open(os.path.join(RES, f"snaps_{name}.csv"), "w", newline="") as f:
        w_ = csv.DictWriter(f, list(rows[0].keys())); w_.writeheader(); w_.writerows(rows)
    su = np.array([x["success"] for x in rows]); st = np.array([x["step"] for x in rows])
    h = np.flatnonzero(su >= 0.90)
    first = int(st[h[0]]) if h.size else None
    L = rows[-1]
    print(f"[SBA] {name}: success {L['success']:.3f} ret {L['base_return']:.2f} "
          f"master {first} W1 {L['W1']:.1e} ({time.time()-t0:.0f}s)", flush=True)
    return dict(run=name, arm=arm, enc=enc, project=project, activation=act, seed=seed,
                success=L["success"], ret=L["base_return"], first90=first,
                censored=int(first is None), W1=L["W1"])


def main():
    which = sys.argv[1:]
    starts = eval_set()
    print(f"[env] device={DEV} arms={which}", flush=True)
    for arm in which:
        rows = [run(arm, s, starts) for s in range(10)]
        tag = arm.replace("-", "_")
        with open(os.path.join(RES, f"runs_{tag}.csv"), "w", newline="") as f:
            w_ = csv.DictWriter(f, list(rows[0].keys())); w_.writeheader(); w_.writerows(rows)
        open(os.path.join(RES, f"DONE_{tag}"), "w").write(time.strftime("%F %T"))
    print(f"[done] {which}", flush=True)


if __name__ == "__main__":
    main()
