#!/usr/bin/env python3
"""DM-E1 post-gate diagnostics. No training. Why did G-3 fail?

D1: can a hand-written controller -- the same differential-IK interface the
    policy uses -- bring the end-effector to the nut and align it?
D2: does the commanded end-effector delta actually materialise (is the IK
    tracking, or is the action scale a fiction)?
D3: how far does a trained-but-failing policy end up, and where does it go?
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dme1_env as E


def d1_handwritten(n=128, seed=777, gain=1.0):
    """Proportional controller in the SAME action space as the policy."""
    ev_env = E.VecPanda(n, seed=seed); ev_env.reset()
    traj = []
    for t in range(E.EP_LEN):
        s = ev_env.state()
        p = s[:, 2*E.NJ:2*E.NJ+3]; yaw = s[:, 2*E.NJ+3]
        tgt = np.stack([ev_env.nut[:, 0], ev_env.nut[:, 1],
                        np.full(n, E.NUT_Z)], 1)
        dpos = tgt - p
        mis = E.misalign(yaw, ev_env.phi)
        u = np.zeros((n, 4))
        u[:, :3] = np.clip(gain * dpos / E.ACT_SCALE[:3], -1, 1)
        u[:, 3] = np.clip(-gain * mis / E.ACT_SCALE[3], -1, 1)
        ev_env.step(u)
        if t % 25 == 0 or t == E.EP_LEN - 1:
            dd, mm = ev_env.metrics()
            traj.append((t, float(np.median(dd))))
    dd, mm = ev_env.metrics()
    ok = (dd < E.D_TOL) & (np.abs(mm) < E.ANG_TOL)
    return dict(gain=gain, success=float(ok.mean()),
                reach=float((dd < E.D_TOL).mean()),
                median_final_distance=float(np.median(dd)),
                p90_final_distance=float(np.percentile(dd, 90)),
                align_rate=float((np.abs(mm) < E.ANG_TOL).mean()),
                median_distance_trajectory=traj)


def d2_tracking(n=64, seed=5, trials=40):
    """Commanded vs realised end-effector delta, random unit actions."""
    env = E.VecPanda(n, seed=seed); env.reset()
    rng = np.random.default_rng(seed)
    cmd, real = [], []
    for _ in range(trials):
        s0 = env.state(); p0 = s0[:, 2*E.NJ:2*E.NJ+3].copy()
        u = rng.uniform(-1, 1, (n, 4))
        env.step(u)
        s1 = env.state(); p1 = s1[:, 2*E.NJ:2*E.NJ+3]
        cmd.append(u[:, :3] * E.ACT_SCALE[:3]); real.append(p1 - p0)
    cmd = np.concatenate(cmd); real = np.concatenate(real)
    num = float(np.sum(cmd * real)); den = float(np.sum(cmd * cmd))
    return dict(n_samples=int(cmd.shape[0]),
                mean_commanded_norm=float(np.linalg.norm(cmd, axis=1).mean()),
                mean_realised_norm=float(np.linalg.norm(real, axis=1).mean()),
                projection_ratio=round(num/den, 4),
                per_axis_ratio=[round(float(np.sum(cmd[:, k]*real[:, k]) /
                                            np.sum(cmd[:, k]**2)), 4)
                                for k in range(3)])


def d3_where_policy_goes(n=128, seed=777):
    """Where does the G-3 policy's start state sit, and how far is the nut?"""
    env = E.VecPanda(n, seed=seed); env.reset()
    s = env.state()
    p = s[:, 2*E.NJ:2*E.NJ+3]
    tgt = np.stack([env.nut[:, 0], env.nut[:, 1], np.full(n, E.NUT_Z)], 1)
    d0 = np.linalg.norm(p - tgt, axis=1)
    return dict(start_ee_z_median=float(np.median(p[:, 2])),
                nut_z=E.NUT_Z,
                start_distance_median=float(np.median(d0)),
                start_distance_max=float(d0.max()),
                travel_budget_m=float(E.EP_LEN * E.ACT_SCALE[0]),
                d_tol=E.D_TOL)


if __name__ == "__main__":
    out = dict(D3_geometry=d3_where_policy_goes(), D2_tracking=d2_tracking())
    print(json.dumps(out, indent=1), flush=True)
    out["D1_handwritten"] = {f"gain{g}": d1_handwritten(gain=g) for g in (0.5, 1.0, 2.0)}
    for k, v in out["D1_handwritten"].items():
        print(f"  {k}: reach {v['reach']:.3f} success {v['success']:.3f} "
              f"median final dist {v['median_final_distance']:.4f}", flush=True)
    json.dump(out, open(os.path.join(E.RES, "diag_g3_failure.json"), "w"), indent=1)
