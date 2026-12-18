#!/usr/bin/env python3
"""DM-C: a planar 3-joint MuJoCo arm that must reach a hex nut AND align to it.

State of record (what the replay buffer carries, 11 dims):
    q0 q1 q2  qd0 qd1 qd2  nut_x nut_y  phi  chi1 chi2
Observations are built from it, so the critic's Z/6 orbit average over the
nut's yaw (phi -> phi + 2pi j/6) can be taken without re-simulating.

End-effector world orientation alpha = q0 + q1 + q2 (planar chain, all hinges
about z). The nut is a NON-COLLIDING MOCAP body: it is in the model so the
scene can be rendered later, but it is excluded from the dynamics, so its yaw
cannot influence the physics at all. Link lengths 0.1 / 0.1 / 0.05 give
max reach 0.25; the nut's annulus is [0.07, 0.14], chosen so that EVERY one
of the six target orientations is kinematically reachable at every nut
position (worst case 0.14 + 0.05 = 0.19 <= 0.1 + 0.1).

Reward  r = -d + w*exp(kappa*(cos 6(alpha-phi) - 1))*exp(-d^2/sigma^2)
            - 0.01*||u||^2,     d = ||ee - nut||
with kappa = 8, sigma = 0.03, w = 1 as declared.
"""
import os, json
import numpy as np
import mujoco

RES = os.path.expanduser("~/Documents/rl/results_DMC")
os.makedirs(RES, exist_ok=True)

L = (0.1, 0.1, 0.05)
R_IN, R_OUT = 0.07, 0.14
EP_LEN = 100
GAMMA = 0.99
FRAME_SKIP = 2
KAPPA, SIGMA, W_ALIGN, ACT_COST = 8.0, 0.03, 1.0, 0.01
D_TOL = 0.02
ANG_TOL = np.deg2rad(5.0)
QD_SCALE = 0.1                     # observation scaling for joint velocities
NSYM = 6
BLIND_BOUND = 1.0 / 6.0            # analytic: 10 deg of every 60 deg

XML = """
<mujoco model="hexnut_reacher">
  <compiler angle="radian" inertiafromgeom="true"/>
  <default>
    <joint armature="1" damping="1" limited="true"/>
    <geom contype="0" conaffinity="0" friction="1 0.1 0.1" rgba="0.7 0.7 0 1"/>
  </default>
  <option gravity="0 0 -9.81" integrator="RK4" timestep="0.01"/>
  <worldbody>
    <geom name="ground" type="plane" pos="0 0 0" size="1 1 10" rgba="0.95 0.95 0.95 1"/>
    <body name="body0" pos="0 0 0.01">
      <joint name="joint0" type="hinge" axis="0 0 1" pos="0 0 0" limited="false"/>
      <geom name="link0" type="capsule" fromto="0 0 0 0.1 0 0" size="0.01" rgba="0.15 0.35 0.6 1"/>
      <body name="body1" pos="0.1 0 0">
        <joint name="joint1" type="hinge" axis="0 0 1" pos="0 0 0" range="-2.8 2.8"/>
        <geom name="link1" type="capsule" fromto="0 0 0 0.1 0 0" size="0.01" rgba="0.15 0.35 0.6 1"/>
        <body name="body2" pos="0.1 0 0">
          <joint name="joint2" type="hinge" axis="0 0 1" pos="0 0 0" range="-2.8 2.8"/>
          <geom name="link2" type="capsule" fromto="0 0 0 0.05 0 0" size="0.008" rgba="0.15 0.35 0.6 1"/>
          <body name="fingertip" pos="0.05 0 0">
            <geom name="fingertip" type="sphere" size="0.008" rgba="0.1 0.7 0.5 1"/>
          </body>
        </body>
      </body>
    </body>
    <body name="nut" mocap="true" pos="0.12 0 0.006">
      <geom name="nut_a" type="box" size="0.022 0.0127 0.006" rgba="0.45 0.45 0.5 1"/>
      <geom name="nut_b" type="box" size="0.022 0.0127 0.006" euler="0 0 1.0471975512" rgba="0.45 0.45 0.5 1"/>
      <geom name="nut_c" type="box" size="0.022 0.0127 0.006" euler="0 0 2.0943951024" rgba="0.45 0.45 0.5 1"/>
    </body>
  </worldbody>
  <actuator>
    <motor joint="joint0" ctrllimited="true" ctrlrange="-1 1" gear="200"/>
    <motor joint="joint1" ctrllimited="true" ctrlrange="-1 1" gear="200"/>
    <motor joint="joint2" ctrllimited="true" ctrlrange="-1 1" gear="200"/>
  </actuator>
</mujoco>
"""

MODEL = mujoco.MjModel.from_xml_string(XML)
NU = MODEL.nu
assert NU == 3 and MODEL.nq == 3 and MODEL.nmocap == 1


def fk(q):
    """Planar forward kinematics: returns (ee_xy, alpha). q: (..., 3)."""
    a0 = q[..., 0]
    a1 = a0 + q[..., 1]
    a2 = a1 + q[..., 2]
    x = L[0] * np.cos(a0) + L[1] * np.cos(a1) + L[2] * np.cos(a2)
    y = L[0] * np.sin(a0) + L[1] * np.sin(a1) + L[2] * np.sin(a2)
    return np.stack([x, y], -1), a2


def misalign(alpha, phi):
    """Signed residual of (alpha - phi) modulo 60 degrees, in [-30, 30] deg."""
    g = 2 * np.pi / NSYM
    return (alpha - phi + g / 2) % g - g / 2


def reward(q, nut, phi, u):
    ee, al = fk(q)
    d = np.linalg.norm(ee - nut, axis=-1)
    bonus = (W_ALIGN * np.exp(KAPPA * (np.cos(NSYM * (al - phi)) - 1.0))
             * np.exp(-(d ** 2) / SIGMA ** 2))
    return -d + bonus - ACT_COST * (np.asarray(u) ** 2).sum(-1), d, al


def success(q, nut, phi):
    ee, al = fk(q)
    d = np.linalg.norm(ee - nut, axis=-1)
    return (d < D_TOL) & (np.abs(misalign(al, phi)) < ANG_TOL), d < D_TOL


class VecArm:
    """n independent copies of the model, stepped in lockstep so the policy
    forward pass is batched. The nut is mocap-only and never affects physics."""

    def __init__(self, n, seed=0):
        self.n = n
        self.m = MODEL
        self.d = [mujoco.MjData(self.m) for _ in range(n)]
        self.rng = np.random.default_rng(seed)
        self.nut = np.zeros((n, 2)); self.phi = np.zeros(n); self.chi = np.zeros((n, 2))

    def _place(self, i):
        r = self.rng.uniform(R_IN, R_OUT)
        th = self.rng.uniform(-np.pi, np.pi)
        self.nut[i] = (r * np.cos(th), r * np.sin(th))
        self.phi[i] = self.rng.uniform(-np.pi, np.pi)
        self.chi[i] = self.rng.uniform(-np.pi, np.pi, 2)
        self.d[i].mocap_pos[0] = (self.nut[i, 0], self.nut[i, 1], 0.006)
        c, s = np.cos(self.phi[i] / 2), np.sin(self.phi[i] / 2)
        self.d[i].mocap_quat[0] = (c, 0, 0, s)

    def reset(self, idx=None):
        for i in (range(self.n) if idx is None else idx):
            mujoco.mj_resetData(self.m, self.d[i])
            self.d[i].qpos[:] = (self.rng.uniform(-np.pi, np.pi),
                                 self.rng.uniform(-2.5, 2.5),
                                 self.rng.uniform(-2.5, 2.5))
            self.d[i].qvel[:] = 0.0
            self._place(i)
            mujoco.mj_forward(self.m, self.d[i])
        return self.state()

    def state(self):
        q = np.array([d.qpos for d in self.d])
        qd = np.array([d.qvel for d in self.d])
        return np.concatenate([q, qd, self.nut, self.phi[:, None], self.chi], 1).astype(np.float32)

    def step(self, u):
        u = np.clip(np.asarray(u, dtype=np.float64).reshape(self.n, NU), -1, 1)
        for i in range(self.n):
            self.d[i].ctrl[:] = u[i]
            for _ in range(FRAME_SKIP):
                mujoco.mj_step(self.m, self.d[i])
        s = self.state()
        r, dist, al = reward(s[:, :3], self.nut, self.phi, u)
        return s, r, dist, al


# ------------------------- observations -------------------------
def obs(s, enc):
    """s: (..., 11) state of record -> observation for encoding enc."""
    q, qd = s[..., :3], s[..., 3:6]
    nut, phi, chi = s[..., 6:8], s[..., 8], s[..., 9:11]
    ee, al = fk(q)
    b = [np.cos(q[..., 0]), np.sin(q[..., 0]), np.cos(q[..., 1]), np.sin(q[..., 1]),
         np.cos(q[..., 2]), np.sin(q[..., 2]),
         qd[..., 0] * QD_SCALE, qd[..., 1] * QD_SCALE, qd[..., 2] * QD_SCALE,
         ee[..., 0], ee[..., 1], np.cos(al), np.sin(al),
         nut[..., 0], nut[..., 1], np.cos(phi), np.sin(phi)]
    if enc == "E6":
        b += [np.cos(NSYM * al), np.sin(NSYM * al),
              np.cos(NSYM * phi), np.sin(NSYM * phi)]
    elif enc == "N":
        b += [np.cos(chi[..., 0]), np.sin(chi[..., 0]),
              np.cos(chi[..., 1]), np.sin(chi[..., 1])]
    return np.stack(b, -1).astype(np.float32)


OBS_DIM = {"E1": 17, "E6": 21, "N": 21}


# ------------------------- gates -------------------------
def g_sym(n=256, seed=3):
    """Rotating the nut's yaw by 60 degrees must leave the reward and the next
    physical state identical. The nut is mocap and non-colliding, so the
    physical half is exact by construction; the reward half is float precision."""
    env = VecArm(n, seed=seed)
    env.reset()
    rng = np.random.default_rng(seed + 1)
    u = rng.uniform(-1, 1, (n, NU))
    s0 = env.state()
    qpos0 = np.array([d.qpos.copy() for d in env.d])
    qvel0 = np.array([d.qvel.copy() for d in env.d])
    s1, r1, _, _ = env.step(u)
    # replay from the same physical state with phi rotated by 2pi/6
    env2 = VecArm(n, seed=seed)
    env2.reset()
    for i in range(n):
        env2.d[i].qpos[:] = qpos0[i]; env2.d[i].qvel[:] = qvel0[i]
        env2.nut[i] = env.nut[i]
        env2.phi[i] = env.phi[i] + 2 * np.pi / NSYM
        env2.chi[i] = env.chi[i]
        env2.d[i].mocap_pos[0] = env.d[i].mocap_pos[0]
        c, s_ = np.cos(env2.phi[i] / 2), np.sin(env2.phi[i] / 2)
        env2.d[i].mocap_quat[0] = (c, 0, 0, s_)
        mujoco.mj_forward(env2.m, env2.d[i])
    s2, r2, _, _ = env2.step(u)
    dev_state = float(np.abs(s1[:, :6] - s2[:, :6]).max())
    dev_rew = float(np.abs(r1 - r2).max())
    # forward kinematics must agree with MuJoCo's fingertip site. mj_step
    # leaves xpos at the PRE-integration qpos, so refresh before reading it.
    fid = mujoco.mj_name2id(MODEL, mujoco.mjtObj.mjOBJ_BODY, "fingertip")
    for i in range(n):
        mujoco.mj_forward(env.m, env.d[i])
    q64 = np.array([d.qpos.copy() for d in env.d])          # float64, as simulated
    ee_fk, _ = fk(q64)
    ee_mj = np.array([env.d[i].xpos[fid][:2] for i in range(n)])
    dev_fk = float(np.abs(ee_fk - ee_mj).max())
    ee_f32, _ = fk(s1[:, :3])                                # float32 buffer copy
    dev_fk_f32 = float(np.abs(ee_f32 - ee_mj).max())
    # the alignment residual itself is 60-degree periodic
    _, al = fk(s1[:, :3])
    dev_mis = float(np.abs(misalign(al, env.phi) - misalign(al, env2.phi)).max())
    return dict(n=n, dev_next_physical_state=dev_state, dev_reward=dev_rew,
                dev_fk_vs_mujoco=dev_fk,
                dev_fk_vs_mujoco_float32_buffer=dev_fk_f32,
                dev_misalignment_under_60deg=dev_mis,
                note="nut is a non-colliding mocap body, excluded from dynamics")


if __name__ == "__main__":
    g = g_sym()
    print("[G-sym]", json.dumps(g, indent=1), flush=True)
    assert g["dev_next_physical_state"] == 0.0
    assert g["dev_reward"] < 1e-12 and g["dev_fk_vs_mujoco"] < 1e-9
    json.dump(g, open(os.path.join(RES, "gate_sym_DMC.json"), "w"), indent=1)
    print("[G-sym] PASS", flush=True)
