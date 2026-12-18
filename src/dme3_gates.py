#!/usr/bin/env python3
"""DM-E3 Phase 0 gates at the new geometry: G-0 arithmetic, G-1, G-2, G-4.

G-1, G-2 and the projection checks are DM-E1's functions, re-run unchanged --
they read the env module at call time, so importing dme3 first puts them at
the new start distribution and the 100-step horizon.
"""
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dme3 as D                      # sets frame-skip, RES, patches geometry
import dme1_env as E
import dme1_gates as G
import dme1b_g0 as G0M

RES = D.RES


def g0_arithmetic():
    """The protocol's rule: travel budget >= 1.5 x MAX start distance.

    At the new geometry the max start distance is ~0.18 m instead of ~1.00 m,
    so this passes by a wide margin -- stated anyway, as directed.
    """
    ev = E.VecPanda(128, seed=777); ev.reset()
    dd_eval, _ = ev.metrics()
    tr = E.VecPanda(1024, seed=12345); tr.reset()
    dd_train, _ = tr.metrics()
    gate_max = float(max(dd_eval.max(), dd_train.max()))
    t = G0M.tracking(E.FRAME_SKIP)
    need = 1.5 * gate_max
    return dict(rule="travel budget >= 1.5 x MAXIMUM start-to-nut distance",
                ep_len=E.EP_LEN,
                start_distances=dict(
                    eval128=dict(max=float(dd_eval.max()),
                                 median=float(np.median(dd_eval))),
                    train1024=dict(max=float(dd_train.max()),
                                   median=float(np.median(dd_train))),
                    gate_max=gate_max),
                tracking=t, required_budget_m=round(need, 4),
                travel_budget_m=t["travel_budget_m"],
                margin_x=round(t["travel_budget_m"] / need, 2),
                passed=bool(t["travel_budget_m"] >= need),
                note="DM-E1b's G-0 chose frame-skip 40 against a 1.00 m max "
                     "start distance and a 150-step horizon; here the horizon "
                     "is 100 steps and the max start distance ~0.18 m")


def g4_invariance_smoke():
    """10k-step smoke run of E6-P; critic W1 under Z/6 < 1e-8 at first snapshot."""
    ev = D.M.EvalSet()
    rows = D.M.run("E6-P", 0.25, 90, ev, steps=10000, snap=2000,
                   save_first=False, tag="g4_")
    return dict(first_W1=rows[0]["W1_Z6"],
                passed=bool(rows[0]["W1_Z6"] < 1e-8),
                all_W1=[r["W1_Z6"] for r in rows])


if __name__ == "__main__":
    out = {}
    t0 = time.time()
    out["declared"] = D.declare()
    out["g0_arithmetic"] = g0_arithmetic()
    print(json.dumps(out["g0_arithmetic"], indent=1), flush=True)
    out["g1"] = G.g1_symmetry()
    out["projection"] = {e: dict(float32=G.projection_check(e),
                                 float64=G.projection_check(e, True))
                         for e in ("E1", "E6")}
    print(json.dumps({"g1": out["g1"], "projection": out["projection"]},
                     indent=1), flush=True)
    out["g2"] = G.g2_blind()
    out["g2"]["abort_if_gap_gt"] = 0.02
    out["g2"]["passed"] = bool(out["g2"]["abs_gap"] <= 0.02)
    print(json.dumps(out["g2"], indent=1), flush=True)
    out["g4"] = g4_invariance_smoke()
    print(json.dumps(out["g4"], indent=1), flush=True)
    out["all_pass"] = bool(out["g0_arithmetic"]["passed"] and out["g2"]["passed"]
                           and out["g4"]["passed"]
                           and out["g1"]["dev_reward"] < 1e-9
                           and max(out["projection"][e]["float64"]
                                   for e in ("E1", "E6")) < 1e-9)
    out["seconds"] = round(time.time() - t0, 1)
    json.dump(out, open(os.path.join(RES, "gates_DME3.json"), "w"), indent=1)
    print("ALL GATES PASS:", out["all_pass"], flush=True)
