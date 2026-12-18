#!/usr/bin/env python3
"""Tracking ratio against control period and action scale. No training.
At frame_skip 10 (20 ms) the end-effector realises ~11% of the commanded
delta, so 150 steps buy ~0.42 m of travel against a median start distance of
0.72 m -- the episode cannot reach the nut by ANY controller. This measures
which knob restores authority, so the halt report names a fix with numbers."""
import os, sys, json
import numpy as np
import importlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dme1_env as E


def tracking(frame_skip, scale0, n=48, trials=25, seed=5):
    old_fs, old_sc = E.FRAME_SKIP, E.ACT_SCALE.copy()
    E.FRAME_SKIP = frame_skip
    E.ACT_SCALE = np.array([scale0, scale0, scale0, old_sc[3]])
    try:
        env = E.VecPanda(n, seed=seed); env.reset()
        rng = np.random.default_rng(seed)
        cmd, real = [], []
        for _ in range(trials):
            p0 = env.state()[:, 2*E.NJ:2*E.NJ+3].copy()
            u = rng.uniform(-1, 1, (n, 4))
            env.step(u)
            p1 = env.state()[:, 2*E.NJ:2*E.NJ+3]
            cmd.append(u[:, :3]*E.ACT_SCALE[:3]); real.append(p1-p0)
        cmd = np.concatenate(cmd); real = np.concatenate(real)
        ratio = float(np.sum(cmd*real)/np.sum(cmd*cmd))
        per_step = float(np.linalg.norm(real, axis=1).mean())
        return dict(frame_skip=frame_skip, act_scale=scale0,
                    control_period_s=round(frame_skip*E.MODEL.opt.timestep, 4),
                    tracking_ratio=round(ratio, 4),
                    realised_m_per_step=round(per_step, 5),
                    travel_in_150_steps_m=round(150*per_step, 3))
    finally:
        E.FRAME_SKIP, E.ACT_SCALE = old_fs, old_sc


if __name__ == "__main__":
    need = 0.72          # median start distance, from diag_g3_failure.json
    rows = []
    for fs in (10, 20, 40, 80):
        rows.append(tracking(fs, 0.02))
    for sc in (0.04, 0.08):
        rows.append(tracking(10, sc))
    for r in rows:
        r["covers_median_start_distance"] = bool(r["travel_in_150_steps_m"] >= need)
        print(f"  frame_skip {r['frame_skip']:3d} ({r['control_period_s']:.3f}s) "
              f"scale {r['act_scale']:.3f} -> ratio {r['tracking_ratio']:.3f}, "
              f"{r['realised_m_per_step']*1000:.2f} mm/step, "
              f"{r['travel_in_150_steps_m']:.2f} m per episode, "
              f"covers 0.72 m: {r['covers_median_start_distance']}", flush=True)
    json.dump(dict(median_start_distance=need, rows=rows),
              open(os.path.join(E.RES, "diag_g3_authority.json"), "w"), indent=1)
