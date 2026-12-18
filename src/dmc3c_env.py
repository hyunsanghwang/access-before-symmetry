#!/usr/bin/env python3
"""DM-C3 stage-0 variant (c): the arm rebuilt on Gymnasium Reacher-v5's MJCF
with one added wrist hinge.

The MJCF below is gymnasium 1.4.0's assets/reacher.xml (read from the installed
package this session, not from memory) with exactly three edits:
  - a third hinge `joint2` and a 0.05 wrist link, so the end-effector has an
    orientation alpha = q0 + q1 + q2;
  - the fingertip moved to the wrist's end;
  - Reacher's sliding point target replaced by the non-colliding mocap hex nut
    used throughout this program (it needs a yaw, which a point target has not).
Reacher's arena, root, link geometry, joint defaults (armature 1, damping 1),
joint1 range +-3.0, gravity, RK4 integrator, timestep 0.01 and its gear-200
torque motors are kept; the third motor copies the other two.

Start distribution is Reacher-v5's: qpos uniform(-0.1, 0.1), qvel
uniform(-0.005, 0.005). The nut's annulus, reward, success criterion and
episode length are DM-C2's, unchanged, so the task is the same task.
"""
import os, json
import numpy as np
import mujoco

import dmc2_env                       # sigma 0.08, D_TOL 0.04, EP_LEN 150
import dmc_env as V

RES = os.path.expanduser("~/Documents/rl/results_DMC3")
os.makedirs(RES, exist_ok=True)
LIM = 3.0                             # Reacher's joint1 range, applied to both

XML_C = """
<mujoco model="reacher3">
	<compiler angle="radian" inertiafromgeom="true"/>
	<default>
		<joint armature="1" damping="1" limited="true"/>
		<geom contype="0" friction="1 0.1 0.1" rgba="0.7 0.7 0 1"/>
	</default>
	<option gravity="0 0 -9.81" integrator="RK4" timestep="0.01"/>
	<worldbody>
		<geom conaffinity="0" contype="0" name="ground" pos="0 0 0" rgba="0.9 0.9 0.9 1" size="1 1 10" type="plane"/>
		<geom conaffinity="0" fromto="-.3 -.3 .01 .3 -.3 .01" name="sideS" rgba="0.9 0.4 0.6 1" size=".02" type="capsule"/>
		<geom conaffinity="0" fromto=" .3 -.3 .01 .3  .3 .01" name="sideE" rgba="0.9 0.4 0.6 1" size=".02" type="capsule"/>
		<geom conaffinity="0" fromto="-.3  .3 .01 .3  .3 .01" name="sideN" rgba="0.9 0.4 0.6 1" size=".02" type="capsule"/>
		<geom conaffinity="0" fromto="-.3 -.3 .01 -.3 .3 .01" name="sideW" rgba="0.9 0.4 0.6 1" size=".02" type="capsule"/>
		<geom conaffinity="0" contype="0" fromto="0 0 0 0 0 0.02" name="root" rgba="0.9 0.4 0.6 1" size=".011" type="cylinder"/>
		<body name="body0" pos="0 0 .01">
			<geom fromto="0 0 0 0.1 0 0" name="link0" rgba="0.0 0.4 0.6 1" size=".01" type="capsule"/>
			<joint axis="0 0 1" limited="false" name="joint0" pos="0 0 0" type="hinge"/>
			<body name="body1" pos="0.1 0 0">
				<joint axis="0 0 1" limited="true" name="joint1" pos="0 0 0" range="-3.0 3.0" type="hinge"/>
				<geom fromto="0 0 0 0.1 0 0" name="link1" rgba="0.0 0.4 0.6 1" size=".01" type="capsule"/>
				<body name="body2" pos="0.1 0 0">
					<joint axis="0 0 1" limited="true" name="joint2" pos="0 0 0" range="-3.0 3.0" type="hinge"/>
					<geom fromto="0 0 0 0.05 0 0" name="link2" rgba="0.0 0.4 0.6 1" size=".008" type="capsule"/>
					<body name="fingertip" pos="0.05 0 0">
						<geom contype="0" name="fingertip" pos="0 0 0" rgba="0.0 0.8 0.6 1" size=".008" type="sphere"/>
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
		<motor ctrllimited="true" ctrlrange="-1.0 1.0" gear="200.0" joint="joint0"/>
		<motor ctrllimited="true" ctrlrange="-1.0 1.0" gear="200.0" joint="joint1"/>
		<motor ctrllimited="true" ctrlrange="-1.0 1.0" gear="200.0" joint="joint2"/>
	</actuator>
</mujoco>
"""

MODEL_C = mujoco.MjModel.from_xml_string(XML_C)


def reacher_reset(self, idx=None):
    """Gymnasium Reacher-v5's start distribution, applied to the three joints."""
    for i in (range(self.n) if idx is None else idx):
        mujoco.mj_resetData(self.m, self.d[i])
        self.d[i].qpos[:] = self.rng.uniform(-0.1, 0.1, 3)
        self.d[i].qvel[:] = self.rng.uniform(-0.005, 0.005, 3)
        self._place(i)
        mujoco.mj_forward(self.m, self.d[i])
    return self.state()


_TORQUE_STEP = None


def install():
    """Point dmc_env at the Reacher-derived model, Reacher's torque actuators
    and Reacher's start distribution. Reverses DM-C2's position-target patch."""
    global _TORQUE_STEP
    V.MODEL = MODEL_C

    def init_c(self, n, seed=0):
        self.n = n
        self.m = MODEL_C
        self.d = [mujoco.MjData(self.m) for _ in range(n)]
        self.rng = np.random.default_rng(seed)
        self.nut = np.zeros((n, 2)); self.phi = np.zeros(n); self.chi = np.zeros((n, 2))

    def step_torque(self, u):
        u = np.clip(np.asarray(u, dtype=np.float64).reshape(self.n, 3), -1, 1)
        for i in range(self.n):
            self.d[i].ctrl[:] = u[i]
            for _ in range(V.FRAME_SKIP):
                mujoco.mj_step(self.m, self.d[i])
        s = self.state()
        r, dist, al = V.reward(s[:, :3], self.nut, self.phi, u)
        return s, r, dist, al

    V.VecArm.__init__ = init_c
    V.VecArm.step = step_torque
    V.VecArm.reset = reacher_reset
    _TORQUE_STEP = step_torque


if __name__ == "__main__":
    install()
    g = V.g_sym()
    print("[G-sym]", json.dumps(g, indent=1), flush=True)
    assert g["dev_next_physical_state"] == 0.0 and g["dev_reward"] < 1e-12
    # corrected IK / reachability check (limit-aware joint paths, LIM = 3.0)
    import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import dmc as D, dmc_feasibility as F
    F.LIM = LIM
    ev = D.EvalSet()
    sols, nfeas = [], 0
    for i in range(ev.n):
        cands = []
        for k in range(V.NSYM):
            cands += F.ik(ev.nut[i], ev.phi[i] + k * 2 * np.pi / V.NSYM)
        ok = [q for q in cands
              if V.success(q[None], ev.nut[i][None], ev.phi[i][None])[0][0]]
        nfeas += int(len(ok) > 0)
        sols.append(ok[0] if ok else (cands[0] if cands else np.zeros(3)))
    tgt = np.array(sols)
    s = ev.restore()
    for _ in range(V.EP_LEN):
        q, qd = s[:, :3], s[:, 3:6]
        e = np.empty_like(q)
        e[:, 0] = (tgt[:, 0] - q[:, 0] + np.pi) % (2 * np.pi) - np.pi
        e[:, 1:] = tgt[:, 1:] - q[:, 1:]        # limited joints: direct, not wrapped
        s, r, dist, al = ev.env.step(np.clip(3.0 * e - 0.3 * qd, -1, 1))
    ok, reach = V.success(s[:, :3], ev.env.nut, ev.env.phi)
    ee, al = V.fk(s[:, :3])
    dfin = np.linalg.norm(ee - ev.env.nut, axis=1)
    rec = dict(model="gymnasium 1.4.0 reacher.xml + wrist hinge",
               joint_limit=LIM, gate_sym=g,
               D1_fraction_feasible=nfeas / ev.n,
               D2_pd_success=float(ok.mean()), D2_pd_reach=float(reach.mean()),
               D2_median_final_distance=float(np.median(dfin)),
               start_distribution="Reacher-v5: qpos U(-0.1,0.1), qvel U(-0.005,0.005)")
    json.dump(rec, open(os.path.join(RES, "stage0c_gates.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in rec.items() if k != "gate_sym"}, indent=1), flush=True)
