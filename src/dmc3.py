#!/usr/bin/env python3
"""DM-C3: find a configuration in which the arm LEARNS TO REACH, then run
DM-C's test on it.

Built on DM-C2 unchanged (sigma 0.08, D_TOL 0.04, EP_LEN 150, position-target
actuators at the tuned kp). The three stage-0 variants differ only in:
  (a) FLAT learning rate 3e-4 (no cosine annealing)
  (b) (a) + narrow starts: joint angles U(-0.1, 0.1), Gymnasium-Reacher-like
  (c) (b) on a Reacher-v5-derived MJCF with an added wrist hinge  [built only
      if (a) and (b) both fail]

Stage 0 runs with w_align = 0, so reach-success is the whole objective; it
scores nothing. Stages 1 and 2 use the full reward.
"""
import os, sys, csv, json, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dmc2_env                       # sigma / D_TOL / EP_LEN
import dmc_env as V
import dmc as D
import dmc2b_env as FB                # position-target actuators
import dmc2                           # E1-D encoding + arm table

RES = os.path.expanduser("~/Documents/rl/results_DMC3")
os.makedirs(RES, exist_ok=True)
V.RES = RES
D.RES = RES
PILOT_STEPS = 200000
NARROW = 0.1


# ---------------- flat learning rate (no annealing) ----------------
class FlatLR:
    """Stand-in for CosineAnnealingLR that never changes the learning rate.
    Installed by name so dmc.run is used unmodified; also sidesteps the
    CosineAnnealingLR periodicity trap noted earlier in this program."""
    def __init__(self, opt, T_max=None, eta_min=None):
        self.opt = opt

    def step(self):
        pass


_COS = torch.optim.lr_scheduler.CosineAnnealingLR


def flat_lr(on=True):
    torch.optim.lr_scheduler.CosineAnnealingLR = FlatLR if on else _COS


# ---------------- narrow starts ----------------
_RESET = V.VecArm.reset


def narrow_reset(self, idx=None):
    import mujoco
    for i in (range(self.n) if idx is None else idx):
        mujoco.mj_resetData(self.m, self.d[i])
        self.d[i].qpos[:] = self.rng.uniform(-NARROW, NARROW, 3)
        self.d[i].qvel[:] = 0.0
        self._place(i)
        mujoco.mj_forward(self.m, self.d[i])
    return self.state()


def set_starts(narrow):
    V.VecArm.reset = narrow_reset if narrow else _RESET


def stage0(cfg):
    """cfg in {'a','b','c'}: reach-only (w_align = 0), E1-0, 1 seed, 200k steps."""
    if cfg == "c":
        import dmc3c_env as C3
        C3.install()                       # Reacher MJCF + wrist, Reacher starts
        kp = None
    else:
        kp = json.load(open(os.path.expanduser(
            "~/Documents/rl/results_DMC2/fallback_actuator_DMC2.json")))["kp"]
        FB.install(kp)
        set_starts(cfg == "b")
    flat_lr(True)
    V.W_ALIGN = 0.0
    ev = D.EvalSet()
    name = f"s0_{cfg}_reach"
    starts = {"a": "uniform", "b": "narrow", "c": "Reacher-v5"}[cfg]
    print(f"[stage0-{cfg}] flat LR, starts={starts}, w_align=0, "
          f"actuators={'torque (Reacher)' if cfg=='c' else f'position kp={kp}'}",
          flush=True)
    D.run(name, "E1", False, 0, PILOT_STEPS, PILOT_STEPS // 100, ev)
    r = list(csv.DictReader(open(os.path.join(RES, f"snaps_{name}.csv"))))
    rc = np.array([float(x["reach_success"]) for x in r])
    st = np.array([int(float(x["step"])) for x in r])
    h = np.flatnonzero(rc >= 0.80)
    rec = dict(config=cfg, flat_lr=True, narrow_starts=(cfg == "b"),
               reacher_mjcf=(cfg == "c"), w_align=0.0, kp=kp, steps=PILOT_STEPS,
               final_reach=float(rc[-1]), max_reach=float(rc.max()),
               argmax_step=int(st[rc.argmax()]),
               t80_reach=int(st[h[0]]) if h.size else None,
               passed=bool(h.size),
               traj=[[int(st[i]), float(rc[i])] for i in range(0, len(st), 5)])
    json.dump(rec, open(os.path.join(RES, f"stage0_{cfg}.json"), "w"), indent=1)
    print(f"[stage0-{cfg}] final reach {rc[-1]:.3f} max {rc.max():.3f} "
          f"T80 {rec['t80_reach']} -> {'PASS' if rec['passed'] else 'fail'}", flush=True)


def apply_chosen():
    """Install the stage-0 configuration recorded in declared_DMC3.json."""
    cfg = json.load(open(os.path.join(RES, "declared_DMC3.json")))
    if cfg["stage0_config"] == "c":
        import dmc3c_env as C3
        C3.install()
    else:
        FB.install(cfg["kp"])
        set_starts(cfg["stage0_config"] == "b")
    flat_lr(True)
    return cfg


def stage1(arm, seed):
    cfg = apply_chosen()
    enc, proj = dmc2.ARMS2[arm]
    ev = D.EvalSet()
    D.run(f"pilot_{arm}_s{seed}", enc, proj, seed, PILOT_STEPS,
          PILOT_STEPS // 100, ev)


def stage2(arms):
    cfg = apply_chosen()
    steps = cfg["budget"]; snap = steps // 100
    save_steps = set(cfg["actor_snapshots"])
    ev = D.EvalSet()
    print(f"[stage2] budget {steps} arms {arms}", flush=True)
    for arm in arms:
        enc, proj = dmc2.ARMS2[arm]
        rows = [D.run(f"{arm.replace('-','_')}_s{sd}", enc, proj, sd, steps, snap,
                      ev, save_steps if sd == 0 else ()) for sd in range(8)]
        tag = arm.replace("-", "_")
        with open(os.path.join(RES, f"runs_{tag}.csv"), "w", newline="") as f:
            w_ = csv.DictWriter(f, list(rows[0].keys())); w_.writeheader(); w_.writerows(rows)
        open(os.path.join(RES, f"DONE_{tag}"), "w").write(time.strftime("%F %T"))
    print(f"[done] {arms}", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "stage0":
        stage0(a[1])
    elif a[0] == "stage1":
        stage1(a[1], int(a[2]))
    else:
        stage2(a)
