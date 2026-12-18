#!/usr/bin/env python3
"""DM-E1 Phase 0 gates G-1, G-2 and the projection/float32 checks (no training)."""
import os, sys, json, time
import numpy as np
import mujoco
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dme1_env as E

RES = E.RES


def g1_symmetry(n=256, seed=3):
    """Rotating the nut by 60 deg must leave reward and the next physical state
    unchanged. The nut is mocap and non-colliding, so the physical half is exact
    by construction; the reward half is float precision."""
    a = E.VecPanda(n, seed=seed); a.reset()
    b = E.VecPanda(n, seed=seed); b.reset()
    for i in range(n):                       # identical physical state, phi + 60
        b.d[i].qpos[:] = a.d[i].qpos; b.d[i].qvel[:] = a.d[i].qvel
        b.d[i].ctrl[:] = a.d[i].ctrl
        b.nut[i] = a.nut[i]; b.phi[i] = a.phi[i] + 2*np.pi/E.NSYM
        b.d[i].mocap_pos[E.NUT_MOCAP] = a.d[i].mocap_pos[E.NUT_MOCAP]
        c, s = np.cos(b.phi[i]/2), np.sin(b.phi[i]/2)
        b.d[i].mocap_quat[E.NUT_MOCAP] = (c, 0, 0, s)
        mujoco.mj_forward(b.m, b.d[i])
    rng = np.random.default_rng(seed+1)
    u = rng.uniform(-1, 1, (n, 4))
    sa = a.step(u); sb = b.step(u)
    da, ma = a.metrics(); db, mb = b.metrics()
    ra = np.array([E.reward(da[i], ma[i], u[i]) for i in range(n)])
    rb = np.array([E.reward(db[i], mb[i], u[i]) for i in range(n)])
    return dict(dev_next_physical_state=float(np.abs(sa[:, :2*E.NJ] - sb[:, :2*E.NJ]).max()),
                dev_reward=float(np.abs(ra - rb).max()),
                dev_misalign=float(np.abs(ma - mb).max()),
                note="nut is a non-colliding mocap body, excluded from dynamics")


def projection_check(enc, f64=False):
    """Rotating the (cos phi, sin phi) observation slots by 60 deg must equal
    obs(phi + 60 deg). f64 uses a float64 replica; the production builder casts
    to float32."""
    g = 2*np.pi/E.NSYM
    rng = np.random.default_rng(0)
    s = rng.uniform(-1, 1, (512, 21))
    s[:, 2*E.NJ+6] = rng.uniform(-np.pi, np.pi, 512)
    s2 = s.copy(); s2[:, 2*E.NJ+6] += g
    if f64:
        def ob(x):
            q, qd = x[:, :E.NJ], x[:, E.NJ:2*E.NJ]
            p = x[:, 2*E.NJ:2*E.NJ+3]; a = x[:, 2*E.NJ+3]
            nut = x[:, 2*E.NJ+4:2*E.NJ+6]; phi = x[:, 2*E.NJ+6]
            o = np.concatenate([q, qd*0.1, p, np.stack([np.cos(a), np.sin(a)], -1),
                                nut, np.stack([np.cos(phi), np.sin(phi)], -1)], -1)
            if enc == "E6":
                o = np.concatenate([o, np.stack([np.cos(6*a), np.sin(6*a),
                                                 np.cos(6*phi), np.sin(6*phi)], -1)], -1)
            return o
        o, o2 = ob(s), ob(s2)
    else:
        o = E.obs(s.astype(np.float32), enc).astype(np.float64)
        o2 = E.obs(s2.astype(np.float32), enc).astype(np.float64)
    c, sn = o[:, E.PHI_SLOTS[0]].copy(), o[:, E.PHI_SLOTS[1]].copy()
    o = o.copy()
    o[:, E.PHI_SLOTS[0]] = c*np.cos(g) - sn*np.sin(g)
    o[:, E.PHI_SLOTS[1]] = sn*np.cos(g) + c*np.sin(g)
    return float(np.abs(o - o2).max())


def g2_blind(n_ep=2048, seed=99):
    """Analytic alignment-by-chance rate against a uniform-random policy."""
    env = E.VecPanda(n_ep, seed=seed); env.reset()
    rng = np.random.default_rng(seed+1)
    for _ in range(E.EP_LEN):
        env.step(rng.uniform(-1, 1, (n_ep, 4)))
    dd, mm = env.metrics()
    align = np.abs(mm) < E.ANG_TOL
    ok = align & (dd < E.D_TOL)
    return dict(n_episodes=n_ep, analytic=float(E.BLIND_BOUND),
                empirical_align_rate=float(align.mean()),
                abs_gap=float(abs(align.mean() - E.BLIND_BOUND)),
                full_success_rate=float(ok.mean()), reach_rate=float((dd < E.D_TOL).mean()),
                median_final_distance=float(np.median(dd)))


def bench(steps=200, n=1):
    env = E.VecPanda(n, seed=0); env.reset()
    rng = np.random.default_rng(0)
    t0 = time.time()
    for _ in range(steps):
        env.step(rng.uniform(-1, 1, (n, 4)))
    dt = time.time() - t0
    return dict(env_steps=steps, seconds=round(dt, 2),
                ms_per_env_step=round(1000*dt/steps, 3),
                projected_300k_hours=round(300000*dt/steps/3600, 2))


if __name__ == "__main__":
    out = dict(g1=g1_symmetry(),
               projection={f"{e}": dict(float32=projection_check(e),
                                        float64=projection_check(e, True))
                           for e in ("E1", "E6")},
               bench_single=bench())
    print(json.dumps(out, indent=1), flush=True)
    t0 = time.time(); out["g2"] = g2_blind(); 
    out["g2"]["seconds"] = round(time.time()-t0, 1)
    print(json.dumps(out["g2"], indent=1), flush=True)
    json.dump(out, open(os.path.join(RES, "gates_phase0_partial.json"), "w"), indent=1)
