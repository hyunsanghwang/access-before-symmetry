#!/usr/bin/env python3
"""DM-C arms: SAC on the MuJoCo hex-nut reacher.

  E1-0  standard pipeline observation
  E6-0  + (cos 6 alpha, sin 6 alpha, cos 6 phi, sin 6 phi)
  E1-N  width control: + (cos chi1, sin chi1, cos chi2, sin chi2)
  E1-P  standard observation, critic averaged over the nut's 6-point yaw orbit
  E6-P  lift + averaging

Encoder 256-256-64 GELU and RC1 SAC hyperparameters as everywhere in this
program; the action is 3-D here, so the entropy target is -3 (one per action
dimension, the program's convention; declared).
"""
import os, sys, csv, json, time
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dmc_env as V
import rc1_sac as C                      # hyperparameters only

RES = V.RES
DEV = "cuda" if torch.cuda.is_available() else "cpu"
TGT_ENT = -3.0
NEVAL = 128
CFG = {"enc": "E1", "proj": False}
G = 2 * np.pi / V.NSYM


# ------------------------- observations, in torch -------------------------
def obs_t(s, enc):
    q, qd = s[..., :3], s[..., 3:6]
    nut, phi, chi = s[..., 6:8], s[..., 8], s[..., 9:11]
    a0 = q[..., 0]; a1 = a0 + q[..., 1]; a2 = a1 + q[..., 2]
    ex = (V.L[0] * torch.cos(a0) + V.L[1] * torch.cos(a1) + V.L[2] * torch.cos(a2))
    ey = (V.L[0] * torch.sin(a0) + V.L[1] * torch.sin(a1) + V.L[2] * torch.sin(a2))
    b = [torch.cos(q[..., 0]), torch.sin(q[..., 0]),
         torch.cos(q[..., 1]), torch.sin(q[..., 1]),
         torch.cos(q[..., 2]), torch.sin(q[..., 2]),
         qd[..., 0] * V.QD_SCALE, qd[..., 1] * V.QD_SCALE, qd[..., 2] * V.QD_SCALE,
         ex, ey, torch.cos(a2), torch.sin(a2),
         nut[..., 0], nut[..., 1], torch.cos(phi), torch.sin(phi)]
    if enc == "E6":
        b += [torch.cos(V.NSYM * a2), torch.sin(V.NSYM * a2),
              torch.cos(V.NSYM * phi), torch.sin(V.NSYM * phi)]
    elif enc == "N":
        b += [torch.cos(chi[..., 0]), torch.sin(chi[..., 0]),
              torch.cos(chi[..., 1]), torch.sin(chi[..., 1])]
    return torch.stack(b, -1)


def feats(s):
    return obs_t(s, CFG["enc"])


class Enc(nn.Module):
    def __init__(self):
        super().__init__()
        w = V.OBS_DIM[CFG["enc"]]
        self.net = nn.Sequential(nn.Linear(w, 256), nn.GELU(),
                                 nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 64))

    def forward(self, x):
        return self.net(x)


class QHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(64 + 3, 256); self.l2 = nn.Linear(256, 1)

    def forward(self, e, a):
        return self.l2(torch.nn.functional.gelu(self.l1(torch.cat([e, a], -1)))).squeeze(-1)


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = Enc(); self.q1 = QHead(); self.q2 = QHead()


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = Enc(); self.head = nn.Linear(64, 6)

    def dist(self, x):
        o = self.head(self.enc(x))
        return o[..., :3], o[..., 3:].clamp(-5, 2)

    def sample(self, x):
        mu, ls = self.dist(x); std = ls.exp()
        u = mu + std * torch.randn_like(mu)
        a = torch.tanh(u)
        lp = (-0.5 * ((u - mu) / std) ** 2 - ls - 0.5 * np.log(2 * np.pi)).sum(-1)
        lp -= torch.log(1 - a ** 2 + 1e-6).sum(-1)
        return a, lp

    def mean_action(self, x):
        mu, _ = self.dist(x)
        return torch.tanh(mu)


def embed(enc, s, project):
    """Critic-only group averaging over the nut's Z/6 yaw orbit."""
    if not project:
        return enc(feats(s))
    B = s.shape[0]
    sc = s.unsqueeze(0).expand(V.NSYM, B, s.shape[-1]).clone()
    t = torch.arange(V.NSYM, device=s.device, dtype=s.dtype).view(V.NSYM, 1)
    sc[..., 8] = sc[..., 8] + G * t
    return enc(feats(sc.reshape(V.NSYM * B, s.shape[-1]))).reshape(V.NSYM, B, 64).mean(0)


# ------------------------- fixed evaluation set -------------------------
class EvalSet:
    def __init__(self, n=NEVAL, seed=777):
        self.env = V.VecArm(n, seed=seed)
        self.env.reset()
        self.qpos = np.array([d.qpos.copy() for d in self.env.d])
        self.qvel = np.array([d.qvel.copy() for d in self.env.d])
        self.nut = self.env.nut.copy(); self.phi = self.env.phi.copy()
        self.chi = self.env.chi.copy()
        self.n = n

    def restore(self):
        e = self.env
        for i in range(self.n):
            e.d[i].qpos[:] = self.qpos[i]; e.d[i].qvel[:] = self.qvel[i]
        e.nut[:] = self.nut; e.phi[:] = self.phi; e.chi[:] = self.chi
        for i in range(self.n):
            e.d[i].mocap_pos[0] = (self.nut[i, 0], self.nut[i, 1], 0.006)
            c, s_ = np.cos(self.phi[i] / 2), np.sin(self.phi[i] / 2)
            e.d[i].mocap_quat[0] = (c, 0, 0, s_)
            import mujoco; mujoco.mj_forward(e.m, e.d[i])
        return e.state()


def evaluate(actor, ev):
    s = ev.restore()
    R = np.zeros(ev.n)
    for _ in range(V.EP_LEN):
        with torch.no_grad():
            u = actor.mean_action(feats(torch.from_numpy(s).to(DEV))).cpu().numpy()
        s, r, dist, al = ev.env.step(u)
        R += r
    ok, reach = V.success(s[:, :3], ev.env.nut, ev.env.phi)
    return float(R.mean()), float(ok.mean()), float(reach.mean())


def w1(critic, project, n=1024, seed=123):
    rng = np.random.default_rng(seed)
    s = np.zeros((n, 11), np.float32)
    s[:, :3] = rng.uniform(-2.5, 2.5, (n, 3)); s[:, 0] = rng.uniform(-np.pi, np.pi, n)
    s[:, 3:6] = rng.uniform(-2, 2, (n, 3))
    rr = rng.uniform(V.R_IN, V.R_OUT, n); th = rng.uniform(-np.pi, np.pi, n)
    s[:, 6] = rr * np.cos(th); s[:, 7] = rr * np.sin(th)
    s[:, 8] = rng.uniform(-np.pi, np.pi, n); s[:, 9:] = rng.uniform(-np.pi, np.pi, (n, 2))
    a = torch.from_numpy(rng.uniform(-1, 1, (n, 3)).astype(np.float32)).to(DEV)
    qs = []
    with torch.no_grad():
        for j in range(V.NSYM):
            sj = s.copy(); sj[:, 8] += j * G
            e = embed(critic.enc, torch.from_numpy(sj).to(DEV), project)
            qs.append(torch.min(critic.q1(e, a), critic.q2(e, a)).cpu().numpy())
    return float(np.stack(qs).var(0).mean())


# ------------------------- one run -------------------------
def run(name, enc, proj, seed, steps, snap, ev, save_steps=()):
    CFG.update(enc=enc, proj=proj)
    t0 = time.time()
    rng = np.random.default_rng(1000 + seed)
    torch.manual_seed(seed)
    critic, ct = Critic().to(DEV), Critic().to(DEV)
    ct.load_state_dict(critic.state_dict())
    actor = Actor().to(DEV)
    la = torch.zeros(1, requires_grad=True, device=DEV)
    oc = torch.optim.Adam(critic.parameters(), lr=C.LR0)
    oa = torch.optim.Adam(actor.parameters(), lr=C.LR0)
    ol = torch.optim.Adam([la], lr=C.LR0)
    sch = [torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=steps, eta_min=C.LR1)
           for o in (oc, oa, ol)]
    bs = np.zeros((C.REPLAY, 11), np.float32); ba = np.zeros((C.REPLAY, 3), np.float32)
    br = np.zeros(C.REPLAY, np.float32); bs2 = np.zeros((C.REPLAY, 11), np.float32)
    nin = ptr = 0
    env = V.VecArm(1, seed=5000 + seed)
    s = env.reset()[0]; ep = 0
    snaps = []
    for t in range(1, steps + 1):
        if t <= C.WARMUP:
            u = rng.uniform(-1, 1, 3).astype(np.float32)
        else:
            with torch.no_grad():
                u = actor.sample(feats(torch.from_numpy(s[None]).to(DEV)))[0][0].cpu().numpy()
        s2, r, _, _ = env.step(u[None]); s2 = s2[0]; r = float(r[0])
        bs[ptr], ba[ptr], br[ptr], bs2[ptr] = s, u, r, s2
        ptr = (ptr + 1) % C.REPLAY; nin += 1
        s = s2; ep += 1
        if ep >= V.EP_LEN:
            s = env.reset()[0]; ep = 0
        if t > C.WARMUP:
            idx = rng.integers(min(nin, C.REPLAY), size=C.BATCH)
            S = torch.from_numpy(bs[idx]).to(DEV); A_ = torch.from_numpy(ba[idx]).to(DEV)
            Rb = torch.from_numpy(br[idx]).to(DEV); S2 = torch.from_numpy(bs2[idx]).to(DEV)
            with torch.no_grad():
                a2, lp2 = actor.sample(feats(S2))
                e2 = embed(ct.enc, S2, proj)
                y = Rb + V.GAMMA * (torch.min(ct.q1(e2, a2), ct.q2(e2, a2)) - la.exp() * lp2)
            e = embed(critic.enc, S, proj)
            lc = ((critic.q1(e, A_) - y) ** 2).mean() + ((critic.q2(e, A_) - y) ** 2).mean()
            oc.zero_grad(set_to_none=True); lc.backward(); oc.step()
            an, lpn = actor.sample(feats(S))
            ed = embed(critic.enc, S, proj).detach()
            lo = (la.exp().detach() * lpn - torch.min(critic.q1(ed, an), critic.q2(ed, an))).mean()
            oa.zero_grad(set_to_none=True); lo.backward(); oa.step()
            ll = -(la * (lpn.detach() + TGT_ENT)).mean()
            ol.zero_grad(set_to_none=True); ll.backward(); ol.step()
            for x in sch:
                x.step()
            with torch.no_grad():
                for p, pt in zip(critic.parameters(), ct.parameters()):
                    pt.mul_(1 - C.TAU).add_(C.TAU * p)
        if t % snap == 0:
            ret, suc, reach = evaluate(actor, ev)
            row = dict(step=t, base_return=ret, success=suc, reach_success=reach,
                       alpha=float(la.exp().item()), W1=w1(critic, proj))
            snaps.append(row)
            if len(snaps) == 1 and proj:
                assert row["W1"] < 1e-8, f"{name}: projected critic not invariant ({row['W1']:.1e})"
        if t in save_steps:
            torch.save({"state_dict": actor.state_dict(), "enc": enc, "proj": proj},
                       os.path.join(RES, f"actor_{name}_{t}.pt"))
    with open(os.path.join(RES, f"snaps_{name}.csv"), "w", newline="") as f:
        w_ = csv.DictWriter(f, list(snaps[0].keys())); w_.writeheader(); w_.writerows(snaps)
    L_ = snaps[-1]
    fm = next((x["step"] for x in snaps if x["success"] >= 0.80), None)
    fr = next((x["step"] for x in snaps if x["reach_success"] >= 0.80), None)
    print(f"[DMC] {name}: succ {L_['success']:.3f} reach {L_['reach_success']:.3f} "
          f"ret {L_['base_return']:.2f} master {fm} reach_master {fr} "
          f"W1 {L_['W1']:.1e} ({time.time()-t0:.0f}s)", flush=True)
    return dict(run=name, enc=enc, proj=proj, seed=seed, success=L_["success"],
                reach_success=L_["reach_success"], ret=L_["base_return"],
                first80=fm, first80_reach=fr, W1=L_["W1"])


ARMS = {"E1-0": ("E1", False), "E6-0": ("E6", False), "E1-N": ("N", False),
        "E1-P": ("E1", True), "E6-P": ("E6", True)}


def pilot(steps=150000):
    ev = EvalSet()
    snap = steps // 100
    out = {}
    for arm in ["E1-0", "E6-0"]:
        enc, proj = ARMS[arm]
        run(f"pilot_{arm}", enc, proj, 0, steps, snap, ev)
        r = list(csv.DictReader(open(os.path.join(RES, f"snaps_pilot_{arm}.csv"))))
        out[arm] = dict(step=[int(x["step"]) for x in r],
                        success=[float(x["success"]) for x in r],
                        reach=[float(x["reach_success"]) for x in r])
    hit = next((s for s, v in zip(out["E6-0"]["step"], out["E6-0"]["success"])
                if v >= 0.80), None)
    json.dump(dict(pilot_steps=steps, E6_0_first80=hit, curves=out),
              open(os.path.join(RES, "pilot_DMC.json"), "w"), indent=1)
    print(f"[pilot] E6-0 first reaches 80% success at {hit}", flush=True)
    return hit


def main():
    a = sys.argv[1:]
    if a and a[0] == "pilot":
        pilot(int(a[1]) if len(a) > 1 else 150000)
        return
    cfg = json.load(open(os.path.join(RES, "declared_DMC.json")))
    steps = cfg["budget"]; snap = steps // 100
    save_steps = set(cfg["actor_snapshots"])
    ev = EvalSet()
    print(f"[env] device={DEV} arms={a} budget={steps}", flush=True)
    for arm in a:
        enc, proj = ARMS[arm]
        rows = [run(f"{arm.replace('-','_')}_s{sd}", enc, proj, sd, steps, snap, ev,
                    save_steps if sd == 0 else ())
                for sd in range(8)]
        tag = arm.replace("-", "_")
        with open(os.path.join(RES, f"runs_{tag}.csv"), "w", newline="") as f:
            w_ = csv.DictWriter(f, list(rows[0].keys())); w_.writeheader(); w_.writerows(rows)
        open(os.path.join(RES, f"DONE_{tag}"), "w").write(time.strftime("%F %T"))
    print(f"[done] {a}", flush=True)


if __name__ == "__main__":
    main()
