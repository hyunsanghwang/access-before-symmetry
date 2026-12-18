#!/usr/bin/env python3
"""DM-E1b gate G-0 (authority). Fresh measurement -- DM-E1's sweep is NOT
reused, only used as an expectation to check against.

(a) realised/commanded tracking ratio over >= 2,000 random actions
(b) travel budget = 150 * realised displacement per step; PASS needs
    budget >= 1.5 * MAXIMUM start-to-nut distance
(c) smallest frame-skip in {20,30,40,60} that passes
Action scale is NOT raised and actuator gains are NOT touched, per protocol.
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dme1_env as E

OUT = os.path.expanduser("~/Documents/rl/results_DME1b")
os.makedirs(OUT, exist_ok=True)
N_ACTIONS = 2048
CANDIDATES = [20, 30, 40, 60]


def max_start_distance():
    """Over the 128 fixed eval starts AND a large draw from the training
    start distribution; the gate uses the larger."""
    out = {}
    ev = E.VecPanda(128, seed=777); ev.reset()
    s = ev.state(); p = s[:, 2*E.NJ:2*E.NJ+3]
    tgt = np.stack([ev.nut[:, 0], ev.nut[:, 1], np.full(128, E.NUT_Z)], 1)
    d = np.linalg.norm(p - tgt, axis=1)
    out["eval128"] = dict(max=float(d.max()), median=float(np.median(d)))
    tr = E.VecPanda(1024, seed=20261021); tr.reset()
    s = tr.state(); p = s[:, 2*E.NJ:2*E.NJ+3]
    tgt = np.stack([tr.nut[:, 0], tr.nut[:, 1], np.full(1024, E.NUT_Z)], 1)
    d2 = np.linalg.norm(p - tgt, axis=1)
    out["train1024"] = dict(max=float(d2.max()), median=float(np.median(d2)))
    out["gate_max"] = max(out["eval128"]["max"], out["train1024"]["max"])
    return out


def tracking(frame_skip, n=64, trials=None):
    """>= N_ACTIONS random actions; returns the realised-vs-commanded ratio
    and the mean realised displacement per step."""
    trials = trials or int(np.ceil(N_ACTIONS / n))
    old = E.FRAME_SKIP
    E.FRAME_SKIP = frame_skip
    try:
        env = E.VecPanda(n, seed=5); env.reset()
        rng = np.random.default_rng(frame_skip)
        cmd, real = [], []
        for _ in range(trials):
            p0 = env.state()[:, 2*E.NJ:2*E.NJ+3].copy()
            u = rng.uniform(-1, 1, (n, 4))
            env.step(u)
            p1 = env.state()[:, 2*E.NJ:2*E.NJ+3]
            cmd.append(u[:, :3]*E.ACT_SCALE[:3]); real.append(p1-p0)
        cmd = np.concatenate(cmd); real = np.concatenate(real)
        per_step = float(np.linalg.norm(real, axis=1).mean())
        return dict(frame_skip=frame_skip, n_actions=int(cmd.shape[0]),
                    control_period_s=round(frame_skip*E.MODEL.opt.timestep, 4),
                    tracking_ratio=round(float(np.sum(cmd*real)/np.sum(cmd*cmd)), 4),
                    realised_m_per_step=round(per_step, 5),
                    travel_budget_m=round(E.EP_LEN*per_step, 4))
    finally:
        E.FRAME_SKIP = old


if __name__ == "__main__":
    dist = max_start_distance()
    need = 1.5 * dist["gate_max"]
    rows = [tracking(fs) for fs in CANDIDATES]
    for r in rows:
        r["required_budget_m"] = round(need, 4)
        r["passes"] = bool(r["travel_budget_m"] >= need)
    chosen = next((r for r in rows if r["passes"]), None)
    rec = dict(n_actions_min=N_ACTIONS, candidates=CANDIDATES,
               start_distances=dist, required_budget_m=round(need, 4),
               rule="budget >= 1.5 x MAXIMUM start-to-nut distance",
               measurements=rows,
               chosen_frame_skip=(chosen["frame_skip"] if chosen else None),
               passed=bool(chosen is not None),
               dme1_expectation="DM-E1's sweep suggested ~40; this is a fresh "
                                "measurement and the choice follows it",
               not_done=["action scale not raised (DM-E1: raising it lowers "
                         "tracking)", "actuator gains untouched"])
    json.dump(rec, open(os.path.join(OUT, "gate_g0.json"), "w"), indent=1)
    print(f"max start distance (gate): {dist['gate_max']:.4f} m "
          f"(eval {dist['eval128']['max']:.3f}, train {dist['train1024']['max']:.3f})")
    print(f"required travel budget: {need:.4f} m\n")
    for r in rows:
        print(f"  fs {r['frame_skip']:3d} ({r['control_period_s']:.3f}s): "
              f"ratio {r['tracking_ratio']:.3f}, {r['realised_m_per_step']*1000:.2f} mm/step, "
              f"budget {r['travel_budget_m']:.2f} m -> {'PASS' if r['passes'] else 'fail'}")
    print(f"\nG-0 chosen frame_skip = {rec['chosen_frame_skip']} (passed={rec['passed']})")
