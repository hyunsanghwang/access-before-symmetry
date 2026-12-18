#!/usr/bin/env python3
"""DM-C5: DM-C's test on the simulated arm, under Stable-Baselines3.

Environment: DM-C3 config (b) with the FULL reward -- DM-C2's sigma = 0.08,
tolerance 0.04, 150-step episodes, position-target actuators at the tuned
kp, Gymnasium-Reacher-like narrow starts. Nothing about the task changes.

Learner: the architecture SB-A settled on -- SB3 SAC with the program's
encoder as a custom features extractor (256-256-64, GELU; SB-A's gate passed
10/10, so the ReLU fallback is not used), share_features_extractor=False, SB3
defaults otherwise, gamma from the task.

Constrained arms average the CRITIC's embedding over the nut's Z/6 yaw orbit
by rotating the (cos phi, sin phi) observation slots -- here (15, 16) -- and
averaging the six encoded copies. The (cos 6phi, sin 6phi) slots of E6 are
invariant under that rotation and are left alone; the actor's extractor is
plain.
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
import dmc2_env                      # sigma 0.08, D_TOL 0.04, EP_LEN 150
import dmc_env as V
import dmc as D
import dmc2b_env as FB               # position-target actuators
import dmc2                          # the E1-D encoding
import dmc3                          # narrow starts

RES = os.path.expanduser("~/Documents/rl/results_DMC5")
os.makedirs(RES, exist_ok=True)
V.RES = RES; D.RES = RES
DEV = "cuda" if torch.cuda.is_available() else "cpu"
PHI_SLOTS = (15, 16)
G = 2 * np.pi / V.NSYM
PILOT_STEPS = 300000
ARMS = {"E1-0": ("E1", False), "E6-0": ("E6", False), "E1-D": ("D", False),
        "E1-P": ("E1", True), "E6-P": ("E6", True)}


def install():
    kp = json.load(open(os.path.expanduser(
        "~/Documents/rl/results_DMC2/fallback_actuator_DMC2.json")))["kp"]
    FB.install(kp)
    dmc3.set_starts(True)
    V.W_ALIGN = 1.0                  # the FULL reward
    return kp


def _obs64(x, enc):
    """A float64 replica of dmc_env.obs. The production builder casts to
    float32, so the exactness of the rotation identity cannot be seen through
    it; this exists only to separate precision from a real mismatch."""
    q, qd, nut, phi = x[..., :3], x[..., 3:6], x[..., 6:8], x[..., 8]
    a0 = q[..., 0]; a1 = a0 + q[..., 1]; a2 = a1 + q[..., 2]
    ex = V.L[0]*np.cos(a0) + V.L[1]*np.cos(a1) + V.L[2]*np.cos(a2)
    ey = V.L[0]*np.sin(a0) + V.L[1]*np.sin(a1) + V.L[2]*np.sin(a2)
    b = [np.cos(q[..., 0]), np.sin(q[..., 0]), np.cos(q[..., 1]), np.sin(q[..., 1]),
         np.cos(q[..., 2]), np.sin(q[..., 2]),
         qd[..., 0]*V.QD_SCALE, qd[..., 1]*V.QD_SCALE, qd[..., 2]*V.QD_SCALE,
         ex, ey, np.cos(a2), np.sin(a2), nut[..., 0], nut[..., 1],
         np.cos(phi), np.sin(phi)]
    if enc == "E6":
        b += [np.cos(6*a2), np.sin(6*a2), np.cos(6*phi), np.sin(6*phi)]
    elif enc == "D":
        b = b + [b[11], b[12], b[15], b[16]]
    return np.stack(b, -1)


def check_projection(enc, f64=False):
    """Rotating slots (15,16) must reproduce obs(phi + 60 deg).

    A genuine mismatch is O(1): encoding D reads 1.00, because its duplicated
    slots (19,20) also carry phi and the rotation misses them. E1 and E6 are
    exact; their residual is float32 precision in the production builder, and
    is larger for E6 because the 6x angle in its cos 6phi slot amplifies it.
    `f64=True` runs the replica above and shows the identity is exact."""
    rng = np.random.default_rng(0)
    s = rng.uniform(-2, 2, (512, 11))
    s2 = s.copy(); s2[:, 8] = s[:, 8] + G
    if f64:
        o, o2 = _obs64(s, enc), _obs64(s2, enc)
    else:
        o = V.obs(s.astype(np.float32), enc).astype(np.float64)
        o2 = V.obs(s2.astype(np.float32), enc).astype(np.float64)
    c, sn = o[:, PHI_SLOTS[0]].copy(), o[:, PHI_SLOTS[1]].copy()
    cg, sg = np.cos(G), np.sin(G)
    o = o.copy()
    o[:, PHI_SLOTS[0]] = c * cg - sn * sg
    o[:, PHI_SLOTS[1]] = sn * cg + c * sg
    return float(np.abs(o - o2).max())


class ArmEnv(gym.Env):
    """The 150-step limit is reported as `truncated`, never `terminated`."""

    def __init__(self, enc, seed=0):
        self.enc = enc
        self.arm = V.VecArm(1, seed=seed)
        self.observation_space = spaces.Box(-np.inf, np.inf, (V.OBS_DIM[enc],), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (3,), np.float32)
        self.t = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        s = self.arm.reset(); self.t = 0
        return V.obs(s, self.enc)[0], {}

    def step(self, a):
        s, r, dist, al = self.arm.step(np.asarray(a)[None])
        self.t += 1
        return V.obs(s, self.enc)[0], float(r[0]), False, self.t >= V.EP_LEN, {}


class Encoder(BaseFeaturesExtractor):
    def __init__(self, observation_space, activation="gelu"):
        super().__init__(observation_space, features_dim=64)
        act = nn.GELU if activation == "gelu" else nn.ReLU
        self.net = nn.Sequential(nn.Linear(observation_space.shape[0], 256), act(),
                                 nn.Linear(256, 256), act(), nn.Linear(256, 64))
        self.project = False

    def forward(self, x):
        if not self.project:
            return self.net(x)
        c, s = x[:, PHI_SLOTS[0]], x[:, PHI_SLOTS[1]]
        outs = []
        for j in range(V.NSYM):
            cg, sg = float(np.cos(j * G)), float(np.sin(j * G))
            xr = x.clone()
            xr[:, PHI_SLOTS[0]] = c * cg - s * sg
            xr[:, PHI_SLOTS[1]] = s * cg + c * sg
            outs.append(self.net(xr))
        return torch.stack(outs, 0).mean(0)


def evaluate(model, enc, ev):
    s = ev.restore()
    R = np.zeros(ev.n)
    for _ in range(V.EP_LEN):
        a, _ = model.predict(V.obs(s, enc), deterministic=True)
        s, r, dist, al = ev.env.step(a)
        R += r
    ok, reach = V.success(s[:, :3], ev.env.nut, ev.env.phi)
    return float(R.mean()), float(ok.mean()), float(reach.mean())


def w1(model, enc, n=512, seed=123):
    rng = np.random.default_rng(seed)
    s = np.zeros((n, 11), np.float32)
    s[:, :3] = rng.uniform(-2.5, 2.5, (n, 3)); s[:, 3:6] = rng.uniform(-2, 2, (n, 3))
    rr = rng.uniform(V.R_IN, V.R_OUT, n); th = rng.uniform(-np.pi, np.pi, n)
    s[:, 6] = rr * np.cos(th); s[:, 7] = rr * np.sin(th)
    s[:, 8] = rng.uniform(-np.pi, np.pi, n)
    a = torch.from_numpy(rng.uniform(-1, 1, (n, 3)).astype(np.float32)).to(DEV)
    qs = []
    with torch.no_grad():
        for j in range(V.NSYM):
            sj = s.copy(); sj[:, 8] += j * G
            o = torch.from_numpy(V.obs(sj, enc)).to(DEV)
            qs.append(torch.min(*model.policy.critic(o, a)).cpu().numpy())
    return float(np.stack(qs).var(0).mean())


def run(name, enc, project, seed, steps, snap, ev, save_steps=()):
    if project:
        dev = check_projection(enc)              # production (float32) builder
        assert dev < 1e-4, (f"orbit average invalid for {enc}: max dev {dev:.2e} "
                            f"(a real mismatch is O(1); float32 noise is ~1e-6)")
    t0 = time.time()
    model = SAC("MlpPolicy", ArmEnv(enc, seed=5000 + seed), seed=seed,
                gamma=V.GAMMA, device=DEV, verbose=0,
                policy_kwargs=dict(features_extractor_class=Encoder,
                                   features_extractor_kwargs=dict(activation="gelu"),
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
                ret, suc, reach = evaluate(self.model, enc, ev)
                row = dict(step=int(t), base_return=ret, success=suc,
                           reach_success=reach, W1=w1(self.model, enc))
                rows.append(row)
                if len(rows) == 1 and project:
                    assert row["W1"] < 1e-8, f"{name}: critic not invariant ({row['W1']:.1e})"
            if t in save_steps:
                torch.save({"actor": self.model.policy.actor.state_dict(),
                            "enc": enc, "project": project},
                           os.path.join(RES, f"actor_{name}_{t}.pt"))
            return True

    model.learn(total_timesteps=steps, callback=Snap(), log_interval=10000)
    with open(os.path.join(RES, f"snaps_{name}.csv"), "w", newline="") as f:
        w_ = csv.DictWriter(f, list(rows[0].keys())); w_.writeheader(); w_.writerows(rows)
    su = np.array([x["success"] for x in rows]); rc = np.array([x["reach_success"] for x in rows])
    st = np.array([x["step"] for x in rows])
    h, hr = np.flatnonzero(su >= 0.80), np.flatnonzero(rc >= 0.80)
    f80 = int(st[h[0]]) if h.size else None
    fr80 = int(st[hr[0]]) if hr.size else None
    L = rows[-1]
    print(f"[DMC5] {name}: succ {L['success']:.3f} reach {L['reach_success']:.3f} "
          f"ret {L['base_return']:.2f} master {f80} reach_master {fr80} "
          f"W1 {L['W1']:.1e} ({time.time()-t0:.0f}s)", flush=True)
    return dict(run=name, enc=enc, project=project, seed=seed,
                success=L["success"], reach_success=L["reach_success"],
                ret=L["base_return"], first80=f80, first80_reach=fr80,
                censored=int(f80 is None), W1=L["W1"])


def main():
    a = sys.argv[1:]
    kp = install()
    ev = D.EvalSet()
    if a[0] == "pilot":
        arm, seed = a[1], int(a[2])
        enc, proj = ARMS[arm]
        print(f"[pilot] {arm} s{seed}, full reward, kp={kp}", flush=True)
        run(f"pilot_{arm}_s{seed}", enc, proj, seed, PILOT_STEPS, PILOT_STEPS // 100, ev)
        return
    cfg = json.load(open(os.path.join(RES, "declared_DMC5.json")))
    steps = cfg["budget"]; snap = steps // 100
    save = set(cfg["actor_snapshots"])
    print(f"[main] arms={a} budget={steps}", flush=True)
    for arm in a:
        enc, proj = ARMS[arm]
        rows = [run(f"{arm.replace('-','_')}_s{sd}", enc, proj, sd, steps, snap, ev,
                    save if sd == 0 else ()) for sd in range(8)]
        tag = arm.replace("-", "_")
        with open(os.path.join(RES, f"runs_{tag}.csv"), "w", newline="") as f:
            w_ = csv.DictWriter(f, list(rows[0].keys())); w_.writeheader(); w_.writerows(rows)
        open(os.path.join(RES, f"DONE_{tag}"), "w").write(time.strftime("%F %T"))
    print(f"[done] {a}", flush=True)


if __name__ == "__main__":
    main()
