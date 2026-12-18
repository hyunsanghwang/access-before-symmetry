#!/usr/bin/env python3
"""DM-E1b: DM-E1 resumed at the control period G-0 selected.

The only change from DM-E1 is FRAME_SKIP 10 -> 40 (80 ms control period),
chosen by gate G-0 as the smallest candidate whose travel budget clears
1.5x the maximum start-to-nut distance. Action scale and actuator gains are
untouched, per protocol. Everything else -- asset, control scheme, reward,
tolerances, encodings, eval starts, registrations -- is DM-E1's.
"""
import os, sys, json, csv, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dme1_env as E

G0 = json.load(open(os.path.expanduser(
    "~/Documents/rl/results_DME1b/gate_g0.json")))
FRAME_SKIP = G0["chosen_frame_skip"]
assert FRAME_SKIP is not None and G0["passed"]
E.FRAME_SKIP = FRAME_SKIP                 # read at call time by VecPanda.step
E.RES = os.path.expanduser("~/Documents/rl/results_DME1b")
os.makedirs(E.RES, exist_ok=True)

import dme1 as M                          # imports AFTER the patch
M.RES = E.RES


def gates():
    """G-1, G-2, float32 projection and G-4, all rerun at the new period."""
    import dme1_gates as G
    rec = dict(frame_skip=FRAME_SKIP,
               control_period_s=round(FRAME_SKIP*E.MODEL.opt.timestep, 4),
               g0=G0,
               g1=G.g1_symmetry(),
               projection={e: dict(float32=G.projection_check(e),
                                   float64=G.projection_check(e, True))
                           for e in ("E1", "E6")},
               g2=G.g2_blind())
    ev = M.EvalSet()
    rows = M.run("E6-P", 0.25, 90, ev, steps=10000, snap=2000,
                 save_first=False, tag="g4_")
    rec["g4"] = dict(first_W1=rows[0]["W1_Z6"],
                     passed=bool(rows[0]["W1_Z6"] < 1e-8))
    rec["gates_pass"] = bool(rec["g1"]["dev_reward"] < 1e-12
                             and rec["projection"]["E6"]["float32"] < 1e-4
                             and rec["g2"]["abs_gap"] <= 0.02
                             and rec["g4"]["passed"])
    json.dump(rec, open(os.path.join(E.RES, "declared_DME1b.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in rec.items() if k != "g0"}, indent=1)[:1400],
          flush=True)
    return rec


def g3(seeds):
    ev = M.EvalSet()
    out = {}
    for sd in seeds:
        rows = M.run("E1-0", 0.0, sd, ev, save_first=False, tag="g3_")
        out[f"seed{sd}"] = dict(
            final_reach=float(np.mean([r["reach_success"] for r in rows[-5:]])),
            final_success=float(np.mean([r["success"] for r in rows[-5:]])))
    out["passed"] = bool(all(v["final_reach"] >= 0.80
                             for v in out.values() if isinstance(v, dict)))
    tag = "_".join(str(x) for x in seeds)
    json.dump(out, open(os.path.join(E.RES, f"gate_g3_{tag}.json"), "w"), indent=1)
    print(json.dumps(out, indent=1), flush=True)


def main():
    a = sys.argv[1:]
    if a[0] == "gates":
        gates()
    elif a[0] == "g3":
        g3([int(x) for x in a[1:]] or [80, 81])
    else:
        ev = M.EvalSet()
        for spec in a:
            arm, w, seed = spec.split(":")
            M.run(arm, float(w), int(seed), ev)
        print(f"[done] {a}", flush=True)


if __name__ == "__main__":
    main()
