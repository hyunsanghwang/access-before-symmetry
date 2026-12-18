#!/usr/bin/env python3
"""DM-C2 declared fallback: joint POSITION-TARGET actuators.

The protocol's single fallback after G-learn failed with torque actuators:
"switch the actuators to joint position targets (q + a), kp tuned so the arm
settles within 10 steps, keeping all else". Everything other than the actuator
block and the action semantics is DM-C2 unchanged (sigma 0.08, D_TOL 0.04,
EP_LEN 150, same links, annulus, reward, success, observations, mocap nut).

Action semantics: a in [-1,1]^3 from the policy's tanh; the commanded target is
q + A_SCALE * a, with A_SCALE = 0.3 rad. The action-cost term keeps using the
normalised action, exactly as with torque actuators, so the reward is unchanged.

kp is TUNED, once, against the stated criterion and the measurement is recorded.
"""
import os, json, re
import numpy as np
import mujoco

import dmc2_env                     # applies sigma / D_TOL / EP_LEN first
import dmc_env as V

RES = V.RES
A_SCALE = 0.3
SETTLE_STEPS = 10
SETTLE_TOL = 0.05                   # within 5% of the commanded step


def build(kp, dampratio=1.0):
    act = "\n".join(
        f'    <position joint="joint{j}" kp="{kp}" dampratio="{dampratio}" '
        f'ctrllimited="false"/>' for j in range(3))
    xml = re.sub(r"<actuator>.*?</actuator>",
                 "<actuator>\n" + act + "\n  </actuator>", V.XML, flags=re.S)
    return mujoco.MjModel.from_xml_string(xml)


def settle_profile(kp):
    """Step response: command q -> q + A_SCALE from rest, measure the env step
    at which |q - target| first stays within SETTLE_TOL * A_SCALE, and the
    worst overshoot."""
    m = build(kp)
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    d.qpos[:] = 0.0; d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)
    tgt = np.full(3, A_SCALE)
    traj = []
    for t in range(1, 41):
        d.ctrl[:] = tgt
        for _ in range(V.FRAME_SKIP):
            mujoco.mj_step(m, d)
        traj.append(d.qpos.copy())
    traj = np.array(traj)
    err = np.abs(traj - tgt).max(1) / A_SCALE
    within = err <= SETTLE_TOL
    settle = None
    for i in range(len(within)):
        if within[i:].all():
            settle = i + 1
            break
    overshoot = float((traj.max() - A_SCALE) / A_SCALE)
    return dict(kp=kp, settle_step=settle, overshoot=overshoot,
                err_at_10=float(err[SETTLE_STEPS - 1]))


def tune(grid=(1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)):
    prof = [settle_profile(k) for k in grid]
    ok = [p for p in prof if p["settle_step"] is not None
          and p["settle_step"] <= SETTLE_STEPS and p["overshoot"] <= 0.10]
    chosen = min(ok, key=lambda p: p["kp"]) if ok else None
    return chosen, prof


KP = None
MODEL = None


def install(kp):
    """Rebind dmc_env's model and VecArm.step to the position-target version."""
    global KP, MODEL
    KP = kp
    MODEL = build(kp)
    V.MODEL = MODEL

    def step_pos(self, u):
        u = np.clip(np.asarray(u, dtype=np.float64).reshape(self.n, 3), -1, 1)
        for i in range(self.n):
            self.d[i].ctrl[:] = self.d[i].qpos + A_SCALE * u[i]
            for _ in range(V.FRAME_SKIP):
                mujoco.mj_step(self.m, self.d[i])
        s = self.state()
        r, dist, al = V.reward(s[:, :3], self.nut, self.phi, u)
        return s, r, dist, al

    def init_pos(self, n, seed=0):
        self.n = n
        self.m = MODEL
        self.d = [mujoco.MjData(self.m) for _ in range(n)]
        self.rng = np.random.default_rng(seed)
        self.nut = np.zeros((n, 2)); self.phi = np.zeros(n); self.chi = np.zeros((n, 2))

    V.VecArm.__init__ = init_pos
    V.VecArm.step = step_pos


if __name__ == "__main__":
    chosen, prof = tune()
    print(json.dumps(prof, indent=1))
    assert chosen is not None, "no kp in the grid settles within 10 steps"
    print(f"[kp] chosen {chosen['kp']} -> settles at env step "
          f"{chosen['settle_step']}, overshoot {chosen['overshoot']:.3f}", flush=True)
    install(chosen["kp"])
    g = V.g_sym()
    print("[G-sym]", json.dumps(g, indent=1), flush=True)
    assert g["dev_next_physical_state"] == 0.0 and g["dev_reward"] < 1e-12
    json.dump(dict(actuator="position target, ctrl = q + %.2f * a" % A_SCALE,
                   kp=chosen["kp"], dampratio=1.0, a_scale=A_SCALE,
                   tuning_criterion="settle within %d env steps to %.0f%% of a "
                                    "%.2f rad step, overshoot <= 10%%"
                                    % (SETTLE_STEPS, 100 * SETTLE_TOL, A_SCALE),
                   tuning_grid=prof, chosen=chosen, gate_sym=g),
              open(os.path.join(RES, "fallback_actuator_DMC2.json"), "w"), indent=1)
    print("[fallback] actuator installed and gated", flush=True)
