#!/usr/bin/env python3
"""DM-E3 geometry: the Panda task with the long-horizon reaching problem removed.

Rationale (REPORT_DME3 header): DM-C6's task has near-trivial reaching -- its
starts are narrow -- so the 2x2 was always measured on the ALIGNMENT problem.
DM-E1 placed the end-effector at HOME, roughly 0.72 m from the nut, which
added a long-horizon reaching problem the original claim never involved.
DM-E3 removes it: the end-effector starts 0.10-0.18 m from the nut with a
randomized approach direction and uniform gripper yaw.

This module PATCHES dme1_env in place rather than copying it, so the asset,
XML, MODEL, reward, tolerances and encodings are literally the same objects
DM-E1c and DM-E2 used, and `src/dme1_env.py` stays byte-unchanged (its
reproducibility for those sessions depends on that).

Changed here and nowhere else:
  * EP_LEN 150 -> 100
  * VecPanda.reset: the arm is IK-placed near the nut instead of at HOME
The nut's own placement (annulus R_IN..R_OUT, uniform yaw) is untouched.
"""
import numpy as np
import mujoco
import dme1_env as E

# ---- the only new constants ----
NEAR_LO, NEAR_HI = 0.10, 0.18      # metres, end-effector to nut at reset
THETA_MAX = np.deg2rad(60.0)       # approach cone half-angle from vertical
IK_ITERS, IK_DAMP, IK_TOL = 120, 0.05, 1e-4
EP_LEN_NEW = 100

E.EP_LEN = EP_LEN_NEW


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def ik_to(d, target_pos, target_yaw, jp, jr):
    """Kinematic damped-least-squares IK on qpos directly. No dynamics.

    Returns the final (position error, yaw error). Joint limits are honoured
    by clipping each step, so a target outside the reachable set simply
    leaves a residual, which the caller rejects on.
    """
    for _ in range(IK_ITERS):
        # mj_kinematics alone leaves d.cdof stale, and mj_jacBody reads cdof:
        # without mj_comPos the Jacobian is zero and the solve is a no-op.
        mujoco.mj_kinematics(E.MODEL, d)
        mujoco.mj_comPos(E.MODEL, d)
        p = d.xpos[E.EE_BODY].copy()
        R = d.xmat[E.EE_BODY].reshape(3, 3)
        yaw = np.arctan2(R[1, 0], R[0, 0])
        dx = np.empty(4)
        dx[:3] = target_pos - p
        dx[3] = _wrap(target_yaw - yaw)
        if np.linalg.norm(dx[:3]) < IK_TOL and abs(dx[3]) < IK_TOL:
            break
        n = np.linalg.norm(dx[:3])
        if n > 0.05:                       # cap the step for stability
            dx[:3] *= 0.05 / n
        dx[3] = float(np.clip(dx[3], -0.2, 0.2))
        mujoco.mj_jacBody(E.MODEL, d, jp, jr, E.EE_BODY)
        J = np.vstack([jp[:, :E.NJ], jr[2:3, :E.NJ]])
        dq = J.T @ np.linalg.solve(J @ J.T + (IK_DAMP ** 2) * np.eye(4), dx)
        d.qpos[:E.NJ] = np.clip(d.qpos[:E.NJ] + dq, E.JNT_LO, E.JNT_HI)
    mujoco.mj_kinematics(E.MODEL, d)
    mujoco.mj_comPos(E.MODEL, d)
    p = d.xpos[E.EE_BODY].copy()
    R = d.xmat[E.EE_BODY].reshape(3, 3)
    return (float(np.linalg.norm(target_pos - p)),
            abs(float(_wrap(target_yaw - np.arctan2(R[1, 0], R[0, 0])))))


def _reset_near(self, idx=None):
    """DM-E3 reset: nut as before, end-effector IK-placed 0.10-0.18 m away.

    Rejection sampling on IK residual; the rejection count is recorded on the
    instance so the gate record can report it instead of hiding it.
    """
    if not hasattr(self, "n_reject"):
        self.n_reject = 0
    for i in (range(self.n) if idx is None else idx):
        d = self.d[i]
        for _attempt in range(50):
            mujoco.mj_resetData(self.m, d)
            d.qpos[:E.NJ] = E.HOME + self.rng.uniform(-0.05, 0.05, E.NJ)
            d.qpos[E.NJ:] = 0.04
            d.qvel[:] = 0.0
            self._place(i)                       # nut: unchanged
            dist = self.rng.uniform(NEAR_LO, NEAR_HI)
            ct = self.rng.uniform(np.cos(THETA_MAX), 1.0)   # uniform on cap
            st = np.sqrt(max(0.0, 1.0 - ct * ct))
            az = self.rng.uniform(-np.pi, np.pi)
            off = dist * np.array([st * np.cos(az), st * np.sin(az), ct])
            tgt = np.array([self.nut[i, 0], self.nut[i, 1], E.NUT_Z]) + off
            tyaw = self.rng.uniform(-np.pi, np.pi)
            perr, yerr = ik_to(d, tgt, tyaw, self._jp, self._jr)
            if perr < 0.01 and yerr < np.deg2rad(5.0):
                break
            self.n_reject += 1
        d.qvel[:] = 0.0
        d.ctrl[:E.NJ] = d.qpos[:E.NJ]
        d.ctrl[E.NJ] = E.FINGER_CTRL
        mujoco.mj_forward(self.m, d)
    return self.state()


E.VecPanda.reset = _reset_near
