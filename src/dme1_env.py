#!/usr/bin/env python3
"""DM-E1 environment: Franka Emika Panda reaching and aligning to a hex nut.

A replication of DM-C6's task in a realistic body. The stylized three-joint
planar arm is replaced by the 7-DoF Panda from MuJoCo Menagerie; the task,
reward form, tolerances-as-fractions and evaluation protocol are DM-C6's.

CONTROL (declared): differential inverse kinematics in operational space. The
policy emits a 4-vector (dx, dy, dz, dyaw) scaled by ACT_SCALE; a damped
least-squares solve against the 4 x 7 Jacobian [J_pos; J_rot_z] of the
end-effector site maps it to a joint-space delta, which is added to the
current joint positions and written to the Panda's native position actuators.
The fingers are held at a fixed opening -- no grasping, no contact-rich
manipulation, as specified.

The nut is a NON-COLLIDING MOCAP body, as in DM-C: its yaw cannot enter the
dynamics, so the Z/6 symmetry of the reward is exact by construction.
"""
import os
import numpy as np
import mujoco

RES = os.path.expanduser("~/Documents/rl/results_DME1")
ASSET = os.path.join(RES, "asset")

# ---- task constants (DM-C6's fractions, this workspace's scale) ----
NSYM = 6
ANG_TOL = np.deg2rad(5.0)                 # +-5 deg of the 60 deg sector
BLIND_BOUND = (2 * ANG_TOL) / (2 * np.pi / NSYM)   # = 1/6
D_TOL = 0.05                              # metres; declared, see gate record
SIGMA = 0.10                              # alignment-bonus gate width
KAPPA = 8.0
ACT_COST = 0.01
GAMMA = 0.99
EP_LEN = 150
ACT_SCALE = np.array([0.02, 0.02, 0.02, 0.08])     # m, m, m, rad per step
W_ALIGN = 1.0
DAMP = 0.08                               # DLS damping
# nut placement: an annulus on the table in front of the robot
R_IN, R_OUT = 0.35, 0.55
NUT_Z = 0.03
HOME = np.array([0, 0, 0, -1.57079, 0, 1.57079, -0.7853])

XML = f"""
<mujoco model="panda nut align">
  <include file="panda.xml"/>
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.35 0.35 0.35" specular="0 0 0"/>
    <global azimuth="140" elevation="-25" offwidth="854" offheight="480"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0"
             width="512" height="3072"/>
    <texture type="2d" name="grid" builtin="checker" mark="edge"
             rgb1="0.22 0.3 0.38" rgb2="0.14 0.2 0.26" markrgb="0.8 0.8 0.8"
             width="300" height="300"/>
    <material name="grid" texture="grid" texuniform="true" texrepeat="6 6"
              reflectance="0.15"/>
    <material name="nutmat" rgba="0.55 0.55 0.6 1"/>
    <material name="markmat" rgba="0.95 0.35 0.15 1"/>
  </asset>
  <worldbody>
    <light pos="0.6 0 1.6" dir="0 0 -1" directional="true"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="grid"/>
    <body name="nut" mocap="true" pos="0.45 0 {NUT_Z}">
      <geom name="nut_a" type="box" size="0.045 0.026 0.012" material="nutmat"
            contype="0" conaffinity="0"/>
      <geom name="nut_b" type="box" size="0.045 0.026 0.012" euler="0 0 1.0471975512"
            material="nutmat" contype="0" conaffinity="0"/>
      <geom name="nut_c" type="box" size="0.045 0.026 0.012" euler="0 0 2.0943951024"
            material="nutmat" contype="0" conaffinity="0"/>
      <geom name="nut_mark" type="box" size="0.047 0.007 0.013" pos="0 0.021 0.002"
            material="markmat" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>
"""

# The Panda include carries meshdir="assets", resolved relative to the loaded
# file, so the scene is written into the vendored asset directory and loaded
# from there by path. The file is kept as the run's env XML artifact.
SCENE_PATH = os.path.join(ASSET, "dme1_scene.xml")


def _build():
    """Materialise the scene file, then load it by path so the Panda include's
    meshdir resolves. Written ATOMICALLY and only when the content differs:
    concurrent shards all import this module, and a plain open(...,"w") lets
    one process truncate the file while another is parsing it (observed: a
    G-3 pilot seed died on an empty-file parse error)."""
    os.makedirs(ASSET, exist_ok=True)
    cur = None
    if os.path.exists(SCENE_PATH):
        with open(SCENE_PATH) as f:
            cur = f.read()
    if cur != XML:
        import tempfile
        fd, tmp = tempfile.mkstemp(dir=ASSET, prefix=".scene_", suffix=".xml")
        with os.fdopen(fd, "w") as f:
            f.write(XML)
        os.replace(tmp, SCENE_PATH)          # atomic within the directory
    return mujoco.MjModel.from_xml_path(SCENE_PATH)


MODEL = _build()
EE_BODY = mujoco.mj_name2id(MODEL, mujoco.mjtObj.mjOBJ_BODY, "hand")
NUT_BODY = mujoco.mj_name2id(MODEL, mujoco.mjtObj.mjOBJ_BODY, "nut")
NUT_MOCAP = MODEL.body_mocapid[NUT_BODY]
NJ = 7
OBS_DIM = {"E1": 7 + 7 + 3 + 2 + 2 + 2, "E6": 7 + 7 + 3 + 2 + 2 + 2 + 4}
#            q   qd  eexyz cos/sin(a) nut xy  cos/sin(phi)  [+6th harmonics]


def ee_pose(d):
    """End-effector position and yaw about world z."""
    p = d.xpos[EE_BODY].copy()
    R = d.xmat[EE_BODY].reshape(3, 3)
    yaw = np.arctan2(R[1, 0], R[0, 0])
    return p, yaw


def misalign(alpha, phi):
    g = 2 * np.pi / NSYM
    return (alpha - phi + g / 2) % g - g / 2


def reward(d_dist, mis, u, w=None):
    w = W_ALIGN if w is None else w
    bonus = (w * np.exp(KAPPA * (np.cos(NSYM * mis) - 1.0))
             * np.exp(-(d_dist ** 2) / SIGMA ** 2))
    return -d_dist + bonus - ACT_COST * float(np.sum(np.asarray(u) ** 2))


def success(d_dist, mis):
    return (d_dist < D_TOL) and (abs(mis) < ANG_TOL), d_dist < D_TOL


FRAME_SKIP = 10                   # 0.002 s timestep -> 0.02 s control period
JNT_LO = MODEL.jnt_range[:NJ, 0].copy()
JNT_HI = MODEL.jnt_range[:NJ, 1].copy()
FINGER_CTRL = 255.0               # held open; no grasping


class VecPanda:
    """n independent copies stepped in lockstep. Differential-IK position
    control; the nut is mocap-only and never enters the dynamics."""

    def __init__(self, n, seed=0):
        self.n = n
        self.m = MODEL
        self.d = [mujoco.MjData(self.m) for _ in range(n)]
        self.rng = np.random.default_rng(seed)
        self.nut = np.zeros((n, 2)); self.phi = np.zeros(n)
        self._jp = np.zeros((3, self.m.nv)); self._jr = np.zeros((3, self.m.nv))

    def _place(self, i):
        r = self.rng.uniform(R_IN, R_OUT)
        th = self.rng.uniform(-np.pi / 2, np.pi / 2)       # in front of the base
        self.nut[i] = (r * np.cos(th), r * np.sin(th))
        self.phi[i] = self.rng.uniform(-np.pi, np.pi)
        self.d[i].mocap_pos[NUT_MOCAP] = (self.nut[i, 0], self.nut[i, 1], NUT_Z)
        c, s = np.cos(self.phi[i] / 2), np.sin(self.phi[i] / 2)
        self.d[i].mocap_quat[NUT_MOCAP] = (c, 0, 0, s)

    def reset(self, idx=None):
        for i in (range(self.n) if idx is None else idx):
            mujoco.mj_resetData(self.m, self.d[i])
            self.d[i].qpos[:NJ] = HOME + self.rng.uniform(-0.05, 0.05, NJ)
            self.d[i].qpos[NJ:] = 0.04
            self.d[i].qvel[:] = 0.0
            self.d[i].ctrl[:NJ] = self.d[i].qpos[:NJ]
            self.d[i].ctrl[NJ] = FINGER_CTRL
            self._place(i)
            mujoco.mj_forward(self.m, self.d[i])
        return self.state()

    def state(self):
        out = np.zeros((self.n, 2 * NJ + 3 + 1 + 2 + 1), np.float32)
        for i, d in enumerate(self.d):
            p, yaw = ee_pose(d)
            out[i, :NJ] = d.qpos[:NJ]
            out[i, NJ:2*NJ] = d.qvel[:NJ]
            out[i, 2*NJ:2*NJ+3] = p
            out[i, 2*NJ+3] = yaw
            out[i, 2*NJ+4:2*NJ+6] = self.nut[i]
            out[i, 2*NJ+6] = self.phi[i]
        return out

    def step(self, u):
        u = np.clip(np.asarray(u, dtype=np.float64).reshape(self.n, 4), -1, 1)
        for i, d in enumerate(self.d):
            dx = u[i] * ACT_SCALE
            mujoco.mj_jacBody(self.m, d, self._jp, self._jr, EE_BODY)
            J = np.vstack([self._jp[:, :NJ], self._jr[2:3, :NJ]])      # 4 x 7
            JT = J.T
            dq = JT @ np.linalg.solve(J @ JT + (DAMP ** 2) * np.eye(4), dx)
            d.ctrl[:NJ] = np.clip(d.qpos[:NJ] + dq, JNT_LO, JNT_HI)
            d.ctrl[NJ] = FINGER_CTRL
            for _ in range(FRAME_SKIP):
                mujoco.mj_step(self.m, d)
        return self.state()

    def metrics(self):
        """distance to the nut and signed misalignment, per copy."""
        dd = np.zeros(self.n); mm = np.zeros(self.n)
        for i, d in enumerate(self.d):
            p, yaw = ee_pose(d)
            tgt = np.array([self.nut[i, 0], self.nut[i, 1], NUT_Z])
            dd[i] = np.linalg.norm(p - tgt)
            mm[i] = misalign(yaw, self.phi[i])
        return dd, mm


def obs(s, enc):
    """s: (...,18) state of record -> observation."""
    q, qd = s[..., :NJ], s[..., NJ:2*NJ]
    p = s[..., 2*NJ:2*NJ+3]; a = s[..., 2*NJ+3]
    nut = s[..., 2*NJ+4:2*NJ+6]; phi = s[..., 2*NJ+6]
    b = [q, qd * 0.1, p,
         np.stack([np.cos(a), np.sin(a)], -1),
         nut,
         np.stack([np.cos(phi), np.sin(phi)], -1)]
    out = np.concatenate(b, -1)
    if enc == "E6":
        h = np.stack([np.cos(NSYM*a), np.sin(NSYM*a),
                      np.cos(NSYM*phi), np.sin(NSYM*phi)], -1)
        out = np.concatenate([out, h], -1)
    return out.astype(np.float32)


PHI_SLOTS = (2*NJ + 3 + 2 + 2, 2*NJ + 3 + 2 + 2 + 1)   # cos phi, sin phi in obs
