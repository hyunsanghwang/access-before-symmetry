#!/usr/bin/env python3
"""DM-E1: the 2x2 on a Franka Emika Panda. SB3 SAC with DM-C6's matched GELU
extractor; critic-only orbit averaging over the nut's Z/6 yaw.

The 128 evaluation starts are drawn once (seed 777) and restored exactly at
every snapshot of every run, as specified.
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
import mujoco

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dme1_env as E

RES = E.RES
DEV = "cuda" if torch.cuda.is_available() else "cpu"
STEPS, SNAP = 300000, 3000
ACTOR_STEPS = [60000, 120000, 180000, 240000, 300000]
ARMS = {"E1-0": ("E1", False), "E1-P": ("E1", True),
        "E6-0": ("E6", False), "E6-P": ("E6", True)}


class PandaEnv(gym.Env):
    """150-step limit reported as `truncated`, never `terminated`."""

    def __init__(self, enc, w, seed=0):
        self.enc, self.w = enc, float(w)
        self.arm = E.VecPanda(1, seed=seed)
        self.observation_space = spaces.Box(-np.inf, np.inf, (E.OBS_DIM[enc],), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (4,), np.float32)
        self.t = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        s = self.arm.reset(); self.t = 0
        return E.obs(s, self.enc)[0], {}

    def step(self, a):
        s = self.arm.step(np.asarray(a)[None])
        dd, mm = self.arm.metrics()
        r = E.reward(dd[0], mm[0], a, w=self.w)
        self.t += 1
        return E.obs(s, self.enc)[0], float(r), False, self.t >= E.EP_LEN, {}


class EvalSet:
    """128 fixed starts, drawn once and restored exactly."""

    def __init__(self, n=128, seed=777):
        self.env = E.VecPanda(n, seed=seed); self.env.reset()
        self.n = n
        self.qpos = np.array([d.qpos.copy() for d in self.env.d])
        self.qvel = np.array([d.qvel.copy() for d in self.env.d])
        self.nut = self.env.nut.copy(); self.phi = self.env.phi.copy()

    def restore(self):
        e = self.env
        for i in range(self.n):
            e.d[i].qpos[:] = self.qpos[i]; e.d[i].qvel[:] = self.qvel[i]
            e.d[i].ctrl[:E.NJ] = self.qpos[i][:E.NJ]
            e.d[i].ctrl[E.NJ] = E.FINGER_CTRL
            e.d[i].mocap_pos[E.NUT_MOCAP] = (self.nut[i, 0], self.nut[i, 1], E.NUT_Z)
            c, s = np.cos(self.phi[i]/2), np.sin(self.phi[i]/2)
            e.d[i].mocap_quat[E.NUT_MOCAP] = (c, 0, 0, s)
            mujoco.mj_forward(e.m, e.d[i])
        e.nut[:] = self.nut; e.phi[:] = self.phi
        return e.state()


def evaluate(model, enc, ev, w):
    s = ev.restore()
    R = np.zeros(ev.n)
    for _ in range(E.EP_LEN):
        a, _ = model.predict(E.obs(s, enc), deterministic=True)
        s = ev.env.step(a)
        dd, mm = ev.env.metrics()
        R += np.array([E.reward(dd[i], mm[i], a[i], w=w) for i in range(ev.n)])
    dd, mm = ev.env.metrics()
    ok = (dd < E.D_TOL) & (np.abs(mm) < E.ANG_TOL)
    return float(R.mean()), float(ok.mean()), float((dd < E.D_TOL).mean())


class Enc(BaseFeaturesExtractor):
    def __init__(self, observation_space, project=False):
        super().__init__(observation_space, features_dim=64)
        self.net = nn.Sequential(nn.Linear(observation_space.shape[0], 256), nn.GELU(),
                                 nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 64))
        self.project = project

    def forward(self, x):
        if not self.project:
            return self.net(x)
        g = 2*np.pi/E.NSYM
        c, s = x[:, E.PHI_SLOTS[0]], x[:, E.PHI_SLOTS[1]]
        outs = []
        for j in range(E.NSYM):
            cg, sg = float(np.cos(j*g)), float(np.sin(j*g))
            xr = x.clone()
            xr[:, E.PHI_SLOTS[0]] = c*cg - s*sg
            xr[:, E.PHI_SLOTS[1]] = s*cg + c*sg
            outs.append(self.net(xr))
        return torch.stack(outs, 0).mean(0)


def w1(model, enc, n=256, seed=123):
    rng = np.random.default_rng(seed)
    s = np.zeros((n, 21), np.float32)
    s[:, :E.NJ] = E.HOME + rng.uniform(-0.5, 0.5, (n, E.NJ))
    s[:, E.NJ:2*E.NJ] = rng.uniform(-0.5, 0.5, (n, E.NJ))
    s[:, 2*E.NJ:2*E.NJ+3] = rng.uniform(-0.5, 0.6, (n, 3))
    s[:, 2*E.NJ+3] = rng.uniform(-np.pi, np.pi, n)
    rr = rng.uniform(E.R_IN, E.R_OUT, n); th = rng.uniform(-np.pi/2, np.pi/2, n)
    s[:, 2*E.NJ+4] = rr*np.cos(th); s[:, 2*E.NJ+5] = rr*np.sin(th)
    s[:, 2*E.NJ+6] = rng.uniform(-np.pi, np.pi, n)
    a = torch.from_numpy(rng.uniform(-1, 1, (n, 4)).astype(np.float32)).to(DEV)
    qs = []
    with torch.no_grad():
        for j in range(E.NSYM):
            sj = s.copy(); sj[:, 2*E.NJ+6] += j*2*np.pi/E.NSYM
            o = torch.from_numpy(E.obs(sj, enc)).to(DEV)
            qs.append(torch.min(*model.policy.critic(o, a)).cpu().numpy())
    return float(np.stack(qs).var(0).mean())


def wtag(w):
    return f"w{str(w).replace('.', 'p')}"


def run(arm, w, seed, ev, steps=STEPS, snap=SNAP, save_first=True, tag=""):
    enc, project = ARMS[arm]
    name = f"{tag}{arm.replace('-', '_')}_{wtag(w)}_s{seed}"
    t0 = time.time()
    model = SAC("MlpPolicy", PandaEnv(enc, w, seed=5000+seed), seed=seed,
                gamma=E.GAMMA, device=DEV, verbose=0,
                policy_kwargs=dict(features_extractor_class=Enc,
                                   features_extractor_kwargs=dict(project=False),
                                   share_features_extractor=False))
    if project:
        model.policy.critic.features_extractor.project = True
        model.policy.critic_target.features_extractor.project = True
        assert model.policy.actor.features_extractor.project is False
    rows = []

    class Snap(BaseCallback):
        def _on_step(self):
            t = self.num_timesteps
            if t % snap == 0:
                ret, suc, reach = evaluate(self.model, enc, ev, w)
                row = dict(step=int(t), base_return=ret, success=suc,
                           reach_success=reach, W1_Z6=w1(self.model, enc))
                rows.append(row)
                if len(rows) == 1 and project:
                    assert row["W1_Z6"] < 1e-8, f"{name}: W1={row['W1_Z6']:.1e}"
            if save_first and t in ACTOR_STEPS:
                torch.save({"actor": self.model.policy.actor.state_dict(),
                            "enc": enc, "project": project, "w": float(w)},
                           os.path.join(RES, f"actor_{name}_{t}.pt"))
            return True

    model.learn(total_timesteps=steps, callback=Snap(), log_interval=10000)
    if project:
        fin = float(np.mean([r["W1_Z6"] for r in rows[-5:]]))
        assert fin < 1e-8, f"{name}: final W1={fin:.1e}"
    with open(os.path.join(RES, f"snaps_{name}.csv"), "w", newline="") as f:
        w_ = csv.DictWriter(f, list(rows[0].keys())); w_.writeheader(); w_.writerows(rows)
    L = rows[-1]
    print(f"[DME1] {name}: succ {L['success']:.3f} reach {L['reach_success']:.3f} "
          f"ret {L['base_return']:.2f} W1 {L['W1_Z6']:.1e} ({time.time()-t0:.0f}s)",
          flush=True)
    open(os.path.join(RES, f"DONE_{name}"), "w").write(time.strftime("%F %T"))
    return rows


def main():
    a = sys.argv[1:]
    ev = EvalSet()
    if a[0] == "g4":                       # 10k smoke of E6-P
        rows = run("E6-P", 0.25, 90, ev, steps=10000, snap=2000,
                   save_first=False, tag="g4_")
        json.dump(dict(first_W1=rows[0]["W1_Z6"], passed=bool(rows[0]["W1_Z6"] < 1e-8),
                       all_W1=[r["W1_Z6"] for r in rows]),
                  open(os.path.join(RES, "gate_g4.json"), "w"), indent=1)
        return
    if a[0] == "g3":                       # reach pilot, w=0; seeds may be given
        out = {}
        seeds = [int(x) for x in a[1:]] or [80, 81]
        for sd in seeds:
            rows = run("E1-0", 0.0, sd, ev, save_first=False, tag="g3_")
            out[f"seed{sd}"] = dict(final_reach=float(np.mean([r["reach_success"] for r in rows[-5:]])),
                                    final_success=float(np.mean([r["success"] for r in rows[-5:]])))
        out["passed"] = bool(all(v["final_reach"] >= 0.80 for v in out.values()
                                 if isinstance(v, dict)))
        tagf = "_".join(str(x) for x in seeds)
        json.dump(out, open(os.path.join(RES, f"gate_g3_{tagf}.json"), "w"), indent=1)
        print(json.dumps(out, indent=1), flush=True)
        return
    for spec in a:                          # phase 1: arm:w:seed
        arm, w, seed = spec.split(":")
        run(arm, float(w), int(seed), ev)


if __name__ == "__main__":
    main()
