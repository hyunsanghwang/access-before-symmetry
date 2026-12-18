#!/usr/bin/env python3
"""DM-C2 environment: DM-C with exactly three constants changed.

This module does NOT re-implement the environment. It imports dmc_env and
rebinds three module globals, so every function (reward, success, VecArm,
obs, g_sym) is bit-identical DM-C code reading the new values:

    sigma  0.03 -> 0.08    the alignment bonus is felt during the approach
    D_TOL  0.02 -> 0.04    success distance tolerance
    EP_LEN  100 -> 150     episode length

Motivated by REPORT_DMC.md section 5. The 5-degree alignment window is
unchanged, so the analytic phi-blind bound stays 10/60 = 0.167.
"""
import os, json
import dmc_env as V

CHANGES = dict(sigma=(V.SIGMA, 0.08), d_tol=(V.D_TOL, 0.04),
               ep_len=(V.EP_LEN, 150))
V.SIGMA = 0.08
V.D_TOL = 0.04
V.EP_LEN = 150
V.RES = os.path.expanduser("~/Documents/rl/results_DMC2")
os.makedirs(V.RES, exist_ok=True)
RES = V.RES

UNCHANGED = dict(kappa=V.KAPPA, w_align=V.W_ALIGN, act_cost=V.ACT_COST,
                 gamma=V.GAMMA, ang_tol_deg=5.0, frame_skip=V.FRAME_SKIP,
                 links=list(V.L), annulus=[V.R_IN, V.R_OUT],
                 phi_blind_bound=V.BLIND_BOUND, nsym=V.NSYM,
                 qd_scale=V.QD_SCALE)

if __name__ == "__main__":
    g = V.g_sym()
    print("[G-sym]", json.dumps(g, indent=1), flush=True)
    assert g["dev_next_physical_state"] == 0.0
    assert g["dev_reward"] < 1e-12 and g["dev_fk_vs_mujoco"] < 1e-12
    json.dump(dict(gate=g, changes={k: {"DM-C": a, "DM-C2": b}
                                    for k, (a, b) in CHANGES.items()},
                   unchanged=UNCHANGED),
              open(os.path.join(RES, "gate_sym_DMC2.json"), "w"), indent=1)
    print("[G-sym] PASS", flush=True)
