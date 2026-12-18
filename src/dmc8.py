#!/usr/bin/env python3
"""DM-C8: is the learned policy's competence uniform over the nut's yaw?

EVALUATION ONLY -- no training. DM-C6's actor-only snapshots (seed 2, final
step) are replayed on 2,048 starts whose nut yaw phi lies on a uniform grid
over [0, 2pi), every other start variable drawn as in DM-C6 from a fixed
seed and held identical across arms.

ONE SEED per arm. Everything below describes a single training run's policy,
not an arm's distribution.
"""
import os, sys, csv, json
import numpy as np
import torch
import mujoco
from stable_baselines3 import SAC

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dmc5
import dmc_env as V

RES = os.path.expanduser("~/Documents/rl/results_DMC8")
C6 = os.path.expanduser("~/Documents/rl/results_DMC6")
os.makedirs(RES, exist_ok=True)
N = 2048
STEP = 300000
SEED = 2
# requested: E6-0, E6-P, E1-0, E6-W. E6-W has no saved actor (see the report);
# E1-P is included because it is available and bears on the same question.
ARMS = [("E1-0", "E1", False), ("E6-0", "E6", False),
        ("E1-P", "E1", True), ("E6-P", "E6", True)]


def build_starts(seed=4242):
    """2,048 starts: phi on a uniform grid, everything else drawn once and
    shared by every arm."""
    rng = np.random.default_rng(seed)
    q = rng.uniform(-0.1, 0.1, (N, 3))
    qd = rng.uniform(-0.005, 0.005, (N, 3))
    r = rng.uniform(V.R_IN, V.R_OUT, N); th = rng.uniform(-np.pi, np.pi, N)
    nut = np.stack([r * np.cos(th), r * np.sin(th)], 1)
    phi = np.arange(N) * (2 * np.pi / N)          # the uniform yaw grid
    return q, qd, nut, phi


def load_actor(arm, enc, project):
    p = os.path.join(C6, f"actor_{arm.replace('-', '_')}_s{SEED}_{STEP}.pt")
    ck = torch.load(p, map_location=dmc5.DEV, weights_only=False)
    assert ck["enc"] == enc and ck["project"] == project, (arm, ck["enc"], ck["project"])
    model = SAC("MlpPolicy", dmc5.ArmEnv(enc, seed=0), seed=0, gamma=V.GAMMA,
                device=dmc5.DEV, verbose=0,
                policy_kwargs=dict(features_extractor_class=dmc5.Encoder,
                                   features_extractor_kwargs=dict(activation="gelu"),
                                   share_features_extractor=False))
    model.policy.actor.load_state_dict(ck["actor"])
    model.policy.set_training_mode(False)
    return model


def rollout(model, enc, starts):
    q, qd, nut, phi = starts
    env = V.VecArm(N, seed=0)
    for i in range(N):
        mujoco.mj_resetData(env.m, env.d[i])
        env.d[i].qpos[:] = q[i]; env.d[i].qvel[:] = qd[i]
        env.nut[i] = nut[i]; env.phi[i] = phi[i]
        env.d[i].mocap_pos[0] = (nut[i, 0], nut[i, 1], 0.006)
        c, s = np.cos(phi[i] / 2), np.sin(phi[i] / 2)
        env.d[i].mocap_quat[0] = (c, 0, 0, s)
        mujoco.mj_forward(env.m, env.d[i])
    s = env.state()
    for _ in range(V.EP_LEN):
        a, _ = model.predict(V.obs(s, enc), deterministic=True)
        s, r, dist, al = env.step(a)
    ok, reach = V.success(s[:, :3], env.nut, env.phi)
    return ok.astype(float), reach.astype(float)


def binned(phi, v, width_deg, period_deg=360.0):
    x = np.rad2deg(phi) % period_deg
    nb = int(round(period_deg / width_deg))
    idx = np.minimum((x / width_deg).astype(int), nb - 1)
    m = np.array([v[idx == b].mean() if np.any(idx == b) else np.nan
                  for b in range(nb)])
    cnt = np.array([int((idx == b).sum()) for b in range(nb)])
    return m, cnt


def main():
    dmc5.install()
    starts = build_starts()
    phi = starts[3]
    out = dict(n_starts=N, step=STEP, seed=SEED,
               note="ONE training seed per arm; these describe single policies",
               missing=dict(arm="E6-W",
                            reason="DM-C7 saved no actor-only snapshots; its "
                                   "driver did not carry DM-C6's declared "
                                   "exception. Not retrained, because this "
                                   "session is evaluation-only."),
               added=dict(arm="E1-P", reason="available and bears on the same "
                                             "question; not a substitute for E6-W"),
               arms={})
    rows = []
    for arm, enc, proj in ARMS:
        model = load_actor(arm, enc, proj)
        ok, reach = rollout(model, enc, starts)
        s5, c5 = binned(phi, ok, 5.0)
        r5, _ = binned(phi, reach, 5.0)
        s2, c2 = binned(phi, ok, 2.0, 60.0)
        r2, _ = binned(phi, reach, 2.0, 60.0)
        # orbit consistency: variance of success across the six bins
        # {b, b+12, ..., b+60} of the 5-degree grid (60 deg = 12 bins)
        g = s5.reshape(6, 12)                    # rows are the six 60-deg sectors
        orbit_var = float(np.nanmean(np.nanvar(g, axis=0)))
        a = dict(success=float(ok.mean()), reach=float(reach.mean()),
                 phi5_success=[None if np.isnan(x) else float(x) for x in s5],
                 phi5_reach=[None if np.isnan(x) else float(x) for x in r5],
                 phi5_counts=[int(x) for x in c5],
                 phi5_spread=float(np.nanmax(s5) - np.nanmin(s5)),
                 phi5_reach_spread=float(np.nanmax(r5) - np.nanmin(r5)),
                 mod60_2deg_success=[None if np.isnan(x) else float(x) for x in s2],
                 mod60_2deg_reach=[None if np.isnan(x) else float(x) for x in r2],
                 mod60_2deg_counts=[int(x) for x in c2],
                 mod60_spread=float(np.nanmax(s2) - np.nanmin(s2)),
                 mod60_reach_spread=float(np.nanmax(r2) - np.nanmin(r2)),
                 orbit_variance=orbit_var,
                 orbit_sd=float(np.sqrt(orbit_var)))
        out["arms"][arm] = a
        rows.append(dict(arm=arm, success=a["success"], reach=a["reach"],
                         phi5_spread=a["phi5_spread"], mod60_spread=a["mod60_spread"],
                         orbit_variance=a["orbit_variance"], orbit_sd=a["orbit_sd"]))
        print(f"[DMC8] {arm:5} success {a['success']:.3f} reach {a['reach']:.3f} | "
              f"spread(phi,5deg) {a['phi5_spread']:.3f} spread(mod60,2deg) "
              f"{a['mod60_spread']:.3f} | orbit sd {a['orbit_sd']:.4f}", flush=True)
    json.dump(out, open(os.path.join(RES, "scores_DMC8.json"), "w"), indent=1)
    with open(os.path.join(RES, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"\nstarts per 5-degree bin: {out['arms']['E1-0']['phi5_counts'][0]}"
          f" (72 bins); per 2-degree mod-60 bin: "
          f"{out['arms']['E1-0']['mod60_2deg_counts'][0]} (30 bins)")


if __name__ == "__main__":
    main()
