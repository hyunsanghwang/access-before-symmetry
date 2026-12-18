#!/usr/bin/env python3
"""Write declared_DMC.json from the G-learn pilot. Budget rule as registered:
E6-0 must reach 80% success by <= 1/3 of the budget, so budget >= 3 * T80,
rounded UP to the next multiple of 10,000 (and divisible by 100 so the 1%
snapshot grid is integral)."""
import os, json, math
import numpy as np

RES = os.path.expanduser("~/Documents/rl/results_DMC")
pil = json.load(open(os.path.join(RES, "pilot_DMC.json")))
gate = json.load(open(os.path.join(RES, "gate_sym_DMC.json")))
t80 = pil["E6_0_first80"]
if t80 is None:
    raise SystemExit("E6-0 never reached 80% success in the pilot: STOP and report "
                     "(the environment needs fixing, not interpreting).")
budget = int(math.ceil(3 * t80 / 10000.0) * 10000)
snaps = [int(round(budget * f / 100.0) * 100) for f in (20, 40, 60, 80, 100)]
import dmc_env as V
cfg = dict(
    env="planar 3-joint MuJoCo arm (links 0.1/0.1/0.05, torque actuators, "
        "frame_skip 2, RK4, timestep 0.01), non-colliding mocap hex nut in the "
        "annulus [%.2f, %.2f], random yaw, both fixed per episode" % (V.R_IN, V.R_OUT),
    episode_len=V.EP_LEN, gamma=V.GAMMA, kappa=V.KAPPA, sigma=V.SIGMA,
    w_align=V.W_ALIGN, act_cost=V.ACT_COST,
    success="||ee - nut|| < %.2f AND |misalignment mod 60deg| < 5 deg" % V.D_TOL,
    reach_success="||ee - nut|| < %.2f" % V.D_TOL,
    phi_blind_bound=V.BLIND_BOUND,
    phi_blind_note="analytic: a policy ignoring phi lands in a 10-degree window "
                   "of every 60 degrees, so success <= 1/6 = 0.167; no gate run",
    observations={"E1": "cos/sin of each joint angle, joint velocities (scaled %.2f), "
                        "ee position, cos/sin alpha, nut position, cos/sin phi (17)"
                        % V.QD_SCALE,
                  "E6": "E1 + (cos 6alpha, sin 6alpha, cos 6phi, sin 6phi) (21)",
                  "E1-N": "E1 + (cos chi1, sin chi1, cos chi2, sin chi2), chi uniform, "
                          "resampled per episode (21)"},
    order_note="Under E1 the alignment content (6,-6) in (alpha, phi) needs "
               "order-12 synthesis; under E6 it is a single product.",
    arms=["E1-0", "E6-0", "E1-N", "E1-P", "E6-P"], seeds=8,
    target_entropy=-3.0,
    hyperparams="RC1 SAC (batch 256, replay 100000, tau 0.005, lr 3e-4->3e-6, "
                "warmup 2000), cosine LR over the run",
    pilot=dict(steps=pil["pilot_steps"], E6_0_first80=t80,
               rule="budget >= 3 * T80, rounded up to the next 10,000"),
    budget=budget, snapshot_every=budget // 100, actor_snapshots=snaps,
    event="success >= 0.80 (and reach-success >= 0.80 for the second criterion); "
          "censoring at the budget",
    analysis=dict(kaplan_meier=True, rmst_horizon=budget, bootstrap_resamples=10000,
                  bootstrap_level=0.95, bootstrap_unit="seed"),
    registered={
        "C-1": "RMST(E1-0)/RMST(E6-0) >= 2 with 95% CI lower bound > 1.2",
        "C-2": "E1-0/E1-N RMST-ratio CI includes 1 AND E1-N/E6-0 CI excludes 1",
        "C-3": "time-to-REACH-mastery E1-0/E6-0 ratio CI includes 1",
        "C-4": "E1-P final success <= 0.167 + 0.05 in >= 6/8 seeds; its reach-success "
               "reported alongside",
        "C-5": "E6-P/E6-0 RMST ratio CI includes 1 or favours E6-P"},
    gates=dict(G_sym=gate, G_learn=dict(E6_0_first80=t80, budget=budget)))
json.dump(cfg, open(os.path.join(RES, "declared_DMC.json"), "w"), indent=1)
print(f"E6-0 reached 80% at {t80}; budget set to {budget} "
      f"(T80 is {t80/budget:.3f} of it); snapshot every {budget//100}")
