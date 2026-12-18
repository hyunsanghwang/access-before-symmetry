#!/usr/bin/env python3
"""DM-E1b post-G-3 diagnostics. No training, no budget change.

G-3 failed its 0.80 bar at a configuration that PASSED G-0, so per protocol
this is a learning difficulty and gets its own diagnosis. Three questions:
  A. is the task now reachable by a hand-written controller (DM-E1's D1,
     rerun at the new control period -- it failed outright before)?
  B. have the learning curves converged, or are they still rising at the cap?
  C. E-5's quantity: the pilot's median final distance against the 0.05 m
     tolerance.
"""
import os, sys, csv, json, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dme1_env as E

G0 = json.load(open(os.path.expanduser("~/Documents/rl/results_DME1b/gate_g0.json")))
E.FRAME_SKIP = G0["chosen_frame_skip"]
E.RES = os.path.expanduser("~/Documents/rl/results_DME1b")
import dme1 as M
M.RES = E.RES


def a_handwritten(gain=1.0, n=128, seed=777):
    env = E.VecPanda(n, seed=seed); env.reset()
    for _ in range(E.EP_LEN):
        s = env.state()
        p = s[:, 2*E.NJ:2*E.NJ+3]; yaw = s[:, 2*E.NJ+3]
        tgt = np.stack([env.nut[:, 0], env.nut[:, 1], np.full(n, E.NUT_Z)], 1)
        u = np.zeros((n, 4))
        u[:, :3] = np.clip(gain*(tgt - p)/E.ACT_SCALE[:3], -1, 1)
        u[:, 3] = np.clip(-gain*E.misalign(yaw, env.phi)/E.ACT_SCALE[3], -1, 1)
        env.step(u)
    dd, mm = env.metrics()
    ok = (dd < E.D_TOL) & (np.abs(mm) < E.ANG_TOL)
    return dict(gain=gain, reach=float((dd < E.D_TOL).mean()),
                success=float(ok.mean()),
                median_final_distance=float(np.median(dd)),
                align_rate=float((np.abs(mm) < E.ANG_TOL).mean()))


def b_convergence():
    out = {}
    for f in sorted(glob.glob(os.path.join(E.RES, "snaps_g3_*.csv"))):
        r = list(csv.DictReader(open(f)))
        st = np.array([int(x["step"]) for x in r])
        rc = np.array([float(x["reach_success"]) for x in r])
        last, prev = rc[-10:].mean(), rc[-20:-10].mean()
        third = len(rc)//3
        out[os.path.basename(f)] = dict(
            final5=float(rc[-5:].mean()), max=float(rc.max()),
            mean_first_third=float(rc[:third].mean()),
            mean_last_third=float(rc[-third:].mean()),
            last10_minus_prev10=float(last - prev),
            still_rising=bool(last - prev > 0.02),
            slope_per_100k=float(np.polyfit(st[-33:], rc[-33:], 1)[0]*1e5))
    return out


def c_final_distance(seed=80):
    """Replay the pilot policy's final actor on the eval starts. The pilot
    saved no actor (save_first=False), so this re-measures the DISTANCE
    distribution the curve implies is unavailable; instead report what the
    snapshot CSV holds and flag the gap."""
    return dict(note="the G-3 pilot ran with save_first=False, so no actor "
                     "was persisted and the final-distance distribution "
                     "cannot be recomputed; reach-success is the recorded "
                     "proxy and E-5 is reported as CANNOT-SCORE",
                reach_proxy={os.path.basename(f): float(np.mean(
                    [float(x["reach_success"]) for x in
                     list(csv.DictReader(open(f)))[-5:]]))
                    for f in sorted(glob.glob(os.path.join(E.RES, "snaps_g3_*.csv")))})


if __name__ == "__main__":
    out = dict(frame_skip=E.FRAME_SKIP,
               A_handwritten={f"gain{g}": a_handwritten(gain=g) for g in (0.5, 1.0, 2.0)},
               B_convergence=b_convergence(),
               C_E5=c_final_distance())
    for k, v in out["A_handwritten"].items():
        print(f"  A {k}: reach {v['reach']:.3f} success {v['success']:.3f} "
              f"median dist {v['median_final_distance']:.4f}", flush=True)
    for k, v in out["B_convergence"].items():
        print(f"  B {k}: final5 {v['final5']:.3f}  last10-prev10 {v['last10_minus_prev10']:+.3f}"
              f"  slope/100k {v['slope_per_100k']:+.3f}  still rising: {v['still_rising']}")
    json.dump(out, open(os.path.join(E.RES, "diag_g3b.json"), "w"), indent=1)
