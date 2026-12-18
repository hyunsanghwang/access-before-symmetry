#!/usr/bin/env python3
"""DM-D1: the d-ladder on the arm -- the Z/6 nut replaced by a Z/12 gear.

Environment is DM-C6's exactly (position targets at the tuned kp, narrow
starts, sigma 0.08, distance tolerance 0.04, 150-step episodes) with NSYM=12
and the alignment tolerance scaled to the SAME FRACTION of sector width as
DM-C6 (there: +-5 deg of 60 deg; here: +-2.5 deg of 30 deg; window/sector =
1/6 in both).

DISCREPANCY WITH THE PROTOCOL, flagged not harmonized: the protocol's
parenthetical expects the analytic blind rate to be "~half of Z/6's 0.167",
but under its own scaling rule the window stays the same fraction of the
sector, so the analytic rate is unchanged at 1/6. The rule is the
construction; the parenthetical is an expectation about it, and it is wrong.
The pre-launch gate compares analytic to EMPIRICAL, as registered.

Encodings: E1 as in DM-C6 (17 channels; phi enters slots 15,16 only). The
lift reuses the observation builder's harmonic branch, which reads NSYM at
call time, so it adds (cos 12a, sin 12a, cos 12phi, sin 12phi) -- the
protocol's "adds (cos 12phi, sin 12phi)" is read as this DM-C6-style lift
and the interpretation is declared.
"""
import os, sys, csv, json, time
import numpy as np
import torch
import torch.nn as nn
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dmc2_env                      # sigma 0.08, D_TOL 0.04, EP_LEN 150
import dmc_env as V
import dmc as D
import dmc2b_env as FB
import dmc3
import dmc5

RES = os.path.expanduser("~/Documents/rl/results_DMD1")
os.makedirs(RES, exist_ok=True)
DEV = dmc5.DEV
PHI = (15, 16)
STEPS, SNAP = 300000, 3000
ACTOR_STEPS = [60000, 120000, 180000, 240000, 300000]
# arm -> (encoding, averaging order or None)
ARMS = {"E1-0": ("E1", None), "E1-P12": ("E1", 12), "E12-0": ("E6", None),
        "E12-P12": ("E6", 12), "E12-W6": ("E6", 6)}
CELLS = {  # (arm, w) -> seeds
    ("E1-0", 0.25): list(range(30, 38)), ("E1-P12", 0.25): list(range(30, 38)),
    ("E12-0", 0.25): list(range(30, 38)), ("E12-P12", 0.25): list(range(30, 38)),
    ("E12-W6", 0.25): list(range(30, 34)),
    ("E12-0", 1.0): list(range(30, 34)), ("E12-P12", 1.0): list(range(30, 34)),
    ("E1-0", 0.0): [30, 31], ("E12-0", 0.0): [30, 31], ("E12-P12", 0.0): [30, 31]}


def install():
    kp = json.load(open(os.path.expanduser(
        "~/Documents/rl/results_DMC2/fallback_actuator_DMC2.json")))["kp"]
    FB.install(kp)
    dmc3.set_starts(True)
    V.NSYM = 12
    V.ANG_TOL = np.deg2rad(2.5)
    V.BLIND_BOUND = (2 * V.ANG_TOL) / (2 * np.pi / V.NSYM)   # = 1/6
    dmc5.G = 2 * np.pi / V.NSYM       # refresh the stale import-time constant
    return kp


def _obs64(x, enc):
    """float64 replica of dmc_env.obs (the production builder casts to float32),
    reading NSYM at call time -- dmc5's replica hardcodes 6 and is not used."""
    q, qd, nut, phi = x[..., :3], x[..., 3:6], x[..., 6:8], x[..., 8]
    a0 = q[..., 0]; a1 = a0 + q[..., 1]; a2 = a1 + q[..., 2]
    ex = V.L[0]*np.cos(a0) + V.L[1]*np.cos(a1) + V.L[2]*np.cos(a2)
    ey = V.L[0]*np.sin(a0) + V.L[1]*np.sin(a1) + V.L[2]*np.sin(a2)
    b = [np.cos(q[..., 0]), np.sin(q[..., 0]), np.cos(q[..., 1]), np.sin(q[..., 1]),
         np.cos(q[..., 2]), np.sin(q[..., 2]),
         qd[..., 0]*V.QD_SCALE, qd[..., 1]*V.QD_SCALE, qd[..., 2]*V.QD_SCALE,
         ex, ey, np.cos(a2), np.sin(a2), nut[..., 0], nut[..., 1],
         np.cos(phi), np.sin(phi)]
    if enc == "E6":
        b += [np.cos(V.NSYM*a2), np.sin(V.NSYM*a2),
              np.cos(V.NSYM*phi), np.sin(V.NSYM*phi)]
    return np.stack(b, -1)


def check_projection(enc, order, f64=False):
    """Rotating slots (15,16) by 2pi/order must equal obs(phi + 2pi/order).
    Valid for E1 at any order, and for the lift when order divides... the lift
    channels are cos/sin of NSYM*phi, invariant iff NSYM/order is an integer:
    true for order 12 and order 6 at NSYM=12."""
    g = 2 * np.pi / order
    rng = np.random.default_rng(0)
    s = rng.uniform(-2, 2, (512, 11))
    s2 = s.copy(); s2[:, 8] = s[:, 8] + g
    if f64:
        o, o2 = _obs64(s, enc), _obs64(s2, enc)
    else:
        o = V.obs(s.astype(np.float32), enc).astype(np.float64)
        o2 = V.obs(s2.astype(np.float32), enc).astype(np.float64)
    c, sn = o[:, PHI[0]].copy(), o[:, PHI[1]].copy()
    o = o.copy()
    o[:, PHI[0]] = c*np.cos(g) - sn*np.sin(g)
    o[:, PHI[1]] = sn*np.cos(g) + c*np.sin(g)
    return float(np.abs(o - o2).max())


def blind_check(n_ep=2048, seed=99):
    """Pre-launch gate: a uniform-random policy's final-step ALIGNMENT rate
    (the distance criterion ignored) against the analytic window/sector."""
    env = V.VecArm(n_ep, seed=seed)
    env.reset()
    rng = np.random.default_rng(seed + 1)
    s = env.state()
    for _ in range(V.EP_LEN):
        s, r, dist, al = env.step(rng.uniform(-1, 1, (n_ep, 3)))
    ok, reach = V.success(s[:, :3], env.nut, env.phi)
    ee, al = V.fk(s[:, :3])
    align = (np.abs(V.misalign(al, env.phi)) < V.ANG_TOL)
    return dict(n_episodes=n_ep, analytic=float(V.BLIND_BOUND),
                empirical_align_rate=float(align.mean()),
                abs_gap=float(abs(align.mean() - V.BLIND_BOUND)),
                full_success_rate=float(ok.mean()), reach_rate=float(reach.mean()))


class Enc(BaseFeaturesExtractor):
    """Matched GELU extractor; `order` = averaging order (None = plain)."""

    def __init__(self, observation_space, order=None):
        super().__init__(observation_space, features_dim=64)
        self.net = nn.Sequential(nn.Linear(observation_space.shape[0], 256), nn.GELU(),
                                 nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 64))
        self.order = order

    def forward(self, x):
        if not self.order:
            return self.net(x)
        g = 2 * np.pi / self.order
        c, s = x[:, PHI[0]], x[:, PHI[1]]
        outs = []
        for j in range(self.order):
            cg, sg = float(np.cos(j*g)), float(np.sin(j*g))
            xr = x.clone()
            xr[:, PHI[0]] = c*cg - s*sg
            xr[:, PHI[1]] = s*cg + c*sg
            outs.append(self.net(xr))
        return torch.stack(outs, 0).mean(0)


def w1_group(model, enc, order, n=512, seed=123):
    rng = np.random.default_rng(seed)
    s = np.zeros((n, 11), np.float32)
    s[:, :3] = rng.uniform(-2.5, 2.5, (n, 3)); s[:, 3:6] = rng.uniform(-2, 2, (n, 3))
    rr = rng.uniform(V.R_IN, V.R_OUT, n); th = rng.uniform(-np.pi, np.pi, n)
    s[:, 6] = rr*np.cos(th); s[:, 7] = rr*np.sin(th)
    s[:, 8] = rng.uniform(-np.pi, np.pi, n)
    a = torch.from_numpy(rng.uniform(-1, 1, (n, 3)).astype(np.float32)).to(DEV)
    qs = []
    with torch.no_grad():
        for j in range(order):
            sj = s.copy(); sj[:, 8] += j * 2*np.pi/order
            o = torch.from_numpy(V.obs(sj, enc)).to(DEV)
            qs.append(torch.min(*model.policy.critic(o, a)).cpu().numpy())
    return float(np.stack(qs).var(0).mean())


def wtag(w):
    return f"w{str(w).replace('.', 'p')}"


def run(arm, w, seed, ev):
    enc, order = ARMS[arm]
    name = f"{arm.replace('-', '_')}_{wtag(w)}_s{seed}"
    V.W_ALIGN = float(w)
    if order:
        dev = check_projection(enc, order)
        assert dev < 1e-4, f"{name}: projection invalid ({dev:.2e})"
    t0 = time.time()
    model = SAC("MlpPolicy", dmc5.ArmEnv(enc, seed=5000 + seed), seed=seed,
                gamma=V.GAMMA, device=DEV, verbose=0,
                policy_kwargs=dict(features_extractor_class=Enc,
                                   features_extractor_kwargs=dict(order=order),
                                   share_features_extractor=False))
    if order:
        model.policy.critic.features_extractor.order = order
        model.policy.critic_target.features_extractor.order = order
        model.policy.actor.features_extractor.order = None     # actor stays plain
    else:
        model.policy.critic.features_extractor.order = None
        model.policy.critic_target.features_extractor.order = None
        model.policy.actor.features_extractor.order = None
    save = set(ACTOR_STEPS) if seed == min(CELLS[(arm, w)]) else set()
    rows = []

    class Snap(BaseCallback):
        def _on_step(self):
            t = self.num_timesteps
            if t % SNAP == 0:
                ret, suc, reach = dmc5.evaluate(self.model, enc, ev)
                row = dict(step=int(t), base_return=ret, success=suc,
                           reach_success=reach,
                           W1_Z12=w1_group(self.model, enc, 12),
                           W1_Z6=w1_group(self.model, enc, 6))
                rows.append(row)
                if len(rows) == 1 and order:
                    key = "W1_Z12" if order == 12 else "W1_Z6"
                    assert row[key] < 1e-8, f"{name}: {key}={row[key]:.1e}"
            if t in save:
                torch.save({"actor": self.model.policy.actor.state_dict(),
                            "enc": enc, "order": order, "w": float(w)},
                           os.path.join(RES, f"actor_{name}_{t}.pt"))
            return True

    model.learn(total_timesteps=STEPS, callback=Snap(), log_interval=10000)
    if order:   # final-window assert, as registered
        key = "W1_Z12" if order == 12 else "W1_Z6"
        fin = float(np.mean([r[key] for r in rows[-5:]]))
        assert fin < 1e-8, f"{name}: final {key}={fin:.1e}"
    with open(os.path.join(RES, f"snaps_{name}.csv"), "w", newline="") as f:
        w_ = csv.DictWriter(f, list(rows[0].keys())); w_.writeheader(); w_.writerows(rows)
    L = rows[-1]
    print(f"[DMD1] {name}: succ {L['success']:.3f} reach {L['reach_success']:.3f} "
          f"ret {L['base_return']:.2f} W1_12 {L['W1_Z12']:.1e} W1_6 {L['W1_Z6']:.1e} "
          f"({time.time()-t0:.0f}s)", flush=True)
    open(os.path.join(RES, f"DONE_{name}"), "w").write(time.strftime("%F %T"))


def gate_and_declare():
    g = V.g_sym()                     # now the 30-degree rotation
    bc = blind_check()
    guards = {f"{e}|order{o}": dict(float32=check_projection(e, o),
                                    float64=check_projection(e, o, f64=True))
              for e, o in [("E1", 12), ("E6", 12), ("E6", 6)]}
    cfg = dict(
        inherits="DM-C6's environment and learner exactly, with NSYM=12 and "
                 "ANG_TOL=2.5 deg (same window/sector fraction as DM-C6)",
        discrepancy_flag="protocol parenthetical expects blind ~ 0.083, but its "
                         "own same-fraction rule gives 1/6; the rule is followed "
                         "and the parenthetical recorded as wrong",
        lift_interpretation="'E12 adds (cos12phi,sin12phi)' read as the "
                            "DM-C6-style lift: 12th harmonics of BOTH alpha and "
                            "phi (the obs builder's harmonic branch at NSYM=12)",
        nsym=V.NSYM, ang_tol_deg=2.5, blind_analytic=V.BLIND_BOUND,
        g_sym=g, blind_check=bc, projection_guards=guards,
        steps=STEPS, snap=SNAP, final_window=5,
        cells={f"{a}|{w}": s for (a, w), s in CELLS.items()},
        actor_snapshots=dict(rule="first seed of every cell", steps=ACTOR_STEPS),
        registered={
            "D-1": "2x2 interaction on success at w=0.25 positive, CI excluding 0; "
                   "E12-P12 exceeds every other arm's mean",
            "D-2": "at w=0 all three arms reach >= 0.95 and succeed within +-0.03 "
                   "of the analytic blind rate",
            "D-3": "E12-0 success at w=0.25 < (DM-C9 E6-0 w=0.25 success, read at "
                   "analysis time) - 0.10; cross-session, labelled",
            "D-4": "at w=1, E12-0 reach <= (DM-C9 E6-0 w=1 reach, read at analysis "
                   "time) + 0.10; cross-session, labelled",
            "D-5": "E12-P12 success >= 0.80 at w=0.25",
            "D-6": "E12-W6 success strictly between E12-0 and E12-P12, both "
                   "pairwise CIs excluding 0; and E12-W6 final W1_Z12 "
                   "intermediate between E12-0's and E12-P12's"},
        floor_check="D-3/D-4 scored only if both sides' CIs have width > 0.02",
        inference=dict(bootstrap_resamples=10000, unit="seed",
                       generator_seed=20261020))
    json.dump(cfg, open(os.path.join(RES, "declared_DMD1.json"), "w"), indent=1)
    print(json.dumps(dict(g_sym={k: v for k, v in g.items() if "dev" in k},
                          blind=bc, guards=guards), indent=1), flush=True)
    assert bc["abs_gap"] <= 0.02, "ABORT: analytic vs empirical blind rate"
    print("[gate] blind check PASSED; declared config written", flush=True)


def main():
    install()
    if sys.argv[1] == "gate":
        gate_and_declare()
        return
    assert os.path.exists(os.path.join(RES, "declared_DMD1.json")), "run gate first"
    ev = D.EvalSet()
    for spec in sys.argv[1:]:
        arm, w, seed = spec.split(":")
        run(arm, float(w), int(seed), ev)
    print(f"[done] {sys.argv[1:]}", flush=True)


if __name__ == "__main__":
    main()
