#!/usr/bin/env python3
"""DM-C2 arms: DM-C's SAC on the fixed hex-nut reacher.

dmc2_env is imported FIRST so the three changed constants are in place before
anything reads them. Arms are DM-C's five plus E1-D, the inert duplicate-channel
width control from DM-A3:

  E1-0  standard pipeline observation (17)
  E6-0  + (cos 6alpha, sin 6alpha, cos 6phi, sin 6phi)              (21)
  E1-D  + (cos alpha, sin alpha, cos phi, sin phi) DUPLICATED        (21)
  E1-N  + (cos chi1, sin chi1, cos chi2, sin chi2), chi uniform      (21)
  E1-P  standard observation, critic averaged over the nut's Z/6 yaw orbit
  E6-P  lift + averaging

E1-D duplicates exactly the four channels whose harmonics E6 lifts, which is
the DM-A3 control transposed to this observation: same width as E6, no new
frequency, no new noise.
"""
import os, sys, csv, json, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dmc2_env                                    # MUST precede dmc/dmc_env use
import dmc_env as V
import dmc as D

RES = V.RES

# Declared fallback (protocol: one switch to joint position targets if G-learn
# fails with torque actuators). Enabled by DMC2_FALLBACK=1 so the torque path
# stays exactly as it ran.
FALLBACK = bool(os.environ.get("DMC2_FALLBACK"))
# POST-GATE DIAGNOSTIC ONLY (see REPORT_DMC2.md): drop the alignment term so the
# run measures the REACHING sub-task alone. Scores nothing; the gate is closed.
REACH_ONLY = bool(os.environ.get("DMC2_REACH_ONLY"))
PREFIX = ""
if FALLBACK:
    import dmc2b_env as FB
    _kp = json.load(open(os.path.join(RES, "fallback_actuator_DMC2.json")))["kp"]
    FB.install(_kp)
    PREFIX = "fb_"
    print(f"[fallback] position-target actuators, kp={_kp}", flush=True)
if REACH_ONLY:
    V.W_ALIGN = 0.0
    PREFIX = PREFIX + "reach_"
    print("[diagnostic] alignment term removed (w_align = 0)", flush=True)


_obs_np = V.obs                      # capture the originals BEFORE rebinding
_obs_t = D.obs_t
DUP = [11, 12, 15, 16]               # cos alpha, sin alpha, cos phi, sin phi


def obs_np(s, enc):
    """numpy observation builder, extended with the D encoding."""
    if enc != "D":
        return _obs_np(s, enc)
    b = _obs_np(s, "E1")
    return np.concatenate([b, b[..., DUP]], -1)


def obs_t2(s, enc):
    """torch observation builder, extended with the D encoding."""
    if enc != "D":
        return _obs_t(s, enc)
    b = _obs_t(s, "E1")
    return torch.cat([b, b[..., DUP]], -1)


V.obs = obs_np
D.obs_t = obs_t2
V.OBS_DIM["D"] = 21

ARMS2 = {"E1-0": ("E1", False), "E6-0": ("E6", False), "E1-D": ("D", False),
         "E1-N": ("N", False), "E1-P": ("E1", True), "E6-P": ("E6", True)}
D.ARMS = ARMS2
PILOT_STEPS = 200000


def check_duplication():
    """E1-D's four extra channels must equal its (cos a, sin a, cos phi, sin phi)."""
    s = torch.from_numpy(np.random.default_rng(0).uniform(-2, 2, (256, 11)).astype(np.float32))
    D.CFG.update(enc="D", proj=False)
    f = obs_t2(s, "D")
    D.CFG.update(enc="E1", proj=False)
    b = _obs_t(s, "E1")
    return dict(width=int(f.shape[1]),
                extra_vs_source_max_dev=float((f[:, 17:] - b[:, DUP]).abs().max()),
                first17_vs_E1_max_dev=float((f[:, :17] - b).abs().max()))


def main():
    a = sys.argv[1:]
    ev = D.EvalSet()
    if a and a[0] == "pilot":
        arm, seed = a[1], int(a[2])
        enc, proj = ARMS2[arm]
        D.run(f"pilot_{PREFIX}{arm}_s{seed}", enc, proj, seed, PILOT_STEPS,
              PILOT_STEPS // 100, ev)
        return
    cfg = json.load(open(os.path.join(RES, "declared_DMC2.json")))
    steps = cfg["budget"]; snap = steps // 100
    save_steps = set(cfg["actor_snapshots"])
    print(f"[env] device={D.DEV} arms={a} budget={steps}", flush=True)
    for arm in a:
        enc, proj = ARMS2[arm]
        rows = [D.run(f"{PREFIX}{arm.replace('-','_')}_s{sd}", enc, proj, sd, steps, snap, ev,
                      save_steps if sd == 0 else ()) for sd in range(8)]
        tag = arm.replace("-", "_")
        with open(os.path.join(RES, f"runs_{tag}.csv"), "w", newline="") as f:
            w_ = csv.DictWriter(f, list(rows[0].keys())); w_.writeheader(); w_.writerows(rows)
        open(os.path.join(RES, f"DONE_{tag}"), "w").write(time.strftime("%F %T"))
    print(f"[done] {a}", flush=True)


if __name__ == "__main__":
    main()
