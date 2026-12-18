#!/usr/bin/env python3
"""RC1: SAC on the reacher + supervised controls + two instrument panels.

Arms (3 seeds each): RC-0 SAC baseline; RC-P SAC with the critic encoder's
embedding projected onto H-perp by N=16 group averaging (critic-only, a
registered design decision; exact for bandlimited content |m+p|<16);
RC-S0/RC-SP supervised regression of the critic architecture to Q~*.

Uniform-measure discipline; every Q~* use is approximate-reference-labeled.
"""
import os, sys, csv, json, time
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rc1_env as E
from rc1_env import (NGRID, GAMMA, EP_LEN, A_MAX, ACTIONS, encode, rotate,
                     reward, RES, field_split, OFF_MASK, DC_MASK)

DEV = "cuda" if torch.cuda.is_available() else "cpu"
NAVG = 16                                   # group-averaging points
ENV_STEPS = 300000
SNAP_EVERY = 10000
BATCH = 256
REPLAY = 100000
TAU = 0.005
LR0, LR1 = 3e-4, 3e-6
WARMUP = 2000
TGT_ENT = -2.0
SUP_STEPS, SUP_BATCH, SUP_SNAP = 50000, 8192, 5000
E2_SUB = [0, 4, 8]                          # 3x3 action subgrid for snapshot E2
W_SAMPLES, W4_PAIRS = 2048, 256

T_AVG = 2 * np.pi * np.arange(NAVG) / NAVG

# grid states (angles) for Panel E
_h = 2 * np.pi / NGRID
_g = np.arange(NGRID) * _h
_G1, _G2, _GP = np.meshgrid(_g, _g, _g, indexing="ij")
GRID_S = np.stack([_G1.ravel(), _G2.ravel(), _GP.ravel()], axis=1)  # (N,3)
GRID_X = torch.from_numpy(encode(GRID_S)).to(DEV)
E2_ACT_IDX = [i * 9 + j for i in E2_SUB for j in E2_SUB]


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(6, 256), nn.GELU(),
                                 nn.Linear(256, 256), nn.GELU(),
                                 nn.Linear(256, 64))

    def forward(self, x):
        return self.net(x)


class QHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(66, 256)
        self.l2 = nn.Linear(256, 1)

    def forward(self, emb, a):
        return self.l2(torch.nn.functional.gelu(self.l1(torch.cat([emb, a], -1)))).squeeze(-1)


class Critic(nn.Module):
    """Twin heads on a SHARED encoder (deviation noted in the report)."""
    def __init__(self):
        super().__init__()
        self.enc = Encoder()
        self.q1, self.q2 = QHead(), QHead()


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = Encoder()
        self.head = nn.Linear(64, 4)

    def dist(self, x):
        o = self.head(self.enc(x))
        mu, log_std = o[..., :2], o[..., 2:].clamp(-5, 2)
        return mu, log_std

    def sample(self, x):
        mu, log_std = self.dist(x)
        std = log_std.exp()
        u = mu + std * torch.randn_like(mu)
        a = A_MAX * torch.tanh(u)
        logp = (-0.5 * ((u - mu) / std) ** 2 - log_std - 0.5 * np.log(2 * np.pi)).sum(-1)
        logp -= (np.log(A_MAX) + torch.log(1 - torch.tanh(u) ** 2 + 1e-6)).sum(-1)
        return a, logp

    def mean_action(self, x):
        mu, _ = self.dist(x)
        return A_MAX * torch.tanh(mu)


def avg_embed(enc, s_angles_t, project):
    """Embedding of angle states (B,3) tensor; group-averaged if project."""
    if not project:
        x = feats_t(s_angles_t)
        return enc(x)
    B = s_angles_t.shape[0]
    reps = []
    s = s_angles_t.unsqueeze(0).expand(NAVG, B, 3).clone()
    tt = torch.from_numpy(T_AVG.astype(np.float32)).to(s_angles_t.device).view(NAVG, 1)
    s[..., 0] = s[..., 0] + tt
    s[..., 2] = s[..., 2] + tt
    x = feats_t(s.reshape(NAVG * B, 3))
    return enc(x).reshape(NAVG, B, 64).mean(dim=0)


def feats_t(s):
    return torch.stack([torch.cos(s[..., 0]), torch.sin(s[..., 0]),
                        torch.cos(s[..., 1]), torch.sin(s[..., 1]),
                        torch.cos(s[..., 2]), torch.sin(s[..., 2])], dim=-1)


def q_eval(critic, s_angles_t, a_t, project, twin="min"):
    emb = avg_embed(critic.enc, s_angles_t, project)
    q1 = critic.q1(emb, a_t); q2 = critic.q2(emb, a_t)
    if twin == "min":
        return torch.min(q1, q2)
    return q1, q2


# ---------------- Panel E ----------------
def grid_embedding(critic, project, chunk=65536):
    outs = []
    with torch.no_grad():
        for i in range(0, GRID_S.shape[0], chunk):
            st = torch.from_numpy(GRID_S[i:i + chunk].astype(np.float32)).to(DEV)
            outs.append(avg_embed(critic.enc, st, project).cpu().numpy())
    return np.concatenate(outs)                       # (N,64)


def layer_off_fracs(critic, chunk=65536):
    h1s, h2s = [], []
    with torch.no_grad():
        for i in range(0, GRID_S.shape[0], chunk):
            x = GRID_X[i:i + chunk]
            h1 = critic.enc.net[1](critic.enc.net[0](x))
            h2 = critic.enc.net[3](critic.enc.net[2](h1))
            h1s.append(h1.cpu().numpy()); h2s.append(h2.cpu().numpy())
    out = []
    for H in (np.concatenate(h1s), np.concatenate(h2s)):
        off_e = on_e = 0.0
        for c in range(0, H.shape[1], 64):
            d, on, off = field_split(H[:, c:c + 64])
            on_e += on; off_e += off
        out.append(off_e / max(on_e + off_e, 1e-300))
    return out                                        # [l1_off, l2_off]


def head_rowspace(critic):
    """Linearized effective readout (GELU dropped) -- rank <=1 per twin;
    caveat carried in the report."""
    rows = []
    for h in (critic.q1, critic.q2):
        W1 = h.l1.weight.detach().cpu().numpy()[:, :64]
        w2 = h.l2.weight.detach().cpu().numpy()
        rows.append((w2 @ W1).ravel())
    W = np.stack(rows)                                # (2,64)
    U, _, _ = np.linalg.svd(W.T, full_matrices=False)
    return U @ U.T


def panel_E(critic, project, Qstar, final=False):
    emb = grid_embedding(critic, project)
    P = head_rowspace(critic)
    r = {}
    for name, F in [("emb", emb), ("row", emb @ P), ("perp", emb - emb @ P)]:
        dc, on, off = field_split(F)
        r[f"{name}_off"] = off / max(on + off, 1e-300)
        r[f"{name}_dc"] = dc / max(dc + on + off, 1e-300)
    r["l1_off"], r["l2_off"] = layer_off_fracs(critic)
    # E2: uniform ||Q - Q~*||^2 and split, action subgrid (all 81 when final)
    act_idx = list(range(81)) if final else E2_ACT_IDX
    errs = np.empty((GRID_S.shape[0], len(act_idx)), dtype=np.float32)
    with torch.no_grad():
        for j, k in enumerate(act_idx):
            at = torch.from_numpy(np.broadcast_to(ACTIONS[k].astype(np.float32),
                                                  (GRID_S.shape[0], 2)).copy()).to(DEV)
            qs = []
            for i in range(0, GRID_S.shape[0], 65536):
                st = torch.from_numpy(GRID_S[i:i + 65536].astype(np.float32)).to(DEV)
                qs.append(q_eval(critic, st, at[i:i + 65536], project).cpu().numpy())
            errs[:, j] = np.concatenate(qs) - Qstar[:, k]
    dc, on, off = field_split(errs)
    C = errs.shape[1]
    r["qmse"] = float((errs ** 2).mean())
    r["qmse_on"], r["qmse_off"], r["qmse_dc"] = on / C, off / C, dc / C
    r["e2_actions"] = len(act_idx)
    return r, emb


# ---------------- Panel W ----------------
def panel_W(critic, project, actor=None, seed=123):
    rng = np.random.default_rng(seed)
    s = rng.uniform(0, 2 * np.pi, (W_SAMPLES, 3)).astype(np.float32)
    a = rng.uniform(-A_MAX, A_MAX, (W_SAMPLES, 2)).astype(np.float32)
    at = torch.from_numpy(a).to(DEV)
    qs = []
    with torch.no_grad():
        for t in T_AVG:
            st = torch.from_numpy(rotate(s, t).astype(np.float32)).to(DEV)
            qs.append(q_eval(critic, st, at, project).cpu().numpy())
    Qmat = np.stack(qs)                               # (NAVG, W)
    w1 = float(Qmat.var(axis=0).mean())
    d = 0.01
    with torch.no_grad():
        s0 = torch.from_numpy(s).to(DEV)
        sd = torch.from_numpy(rotate(s, d).astype(np.float32)).to(DEV)
        q0 = q_eval(critic, s0, at, project).cpu().numpy()
        qd = q_eval(critic, sd, at, project).cpu().numpy()
    w2 = float(np.abs(qd - q0).mean() / d)
    out = dict(W1_orbit_var=w1, W2_lie=w2, W3_policy=np.nan, W4_return=np.nan)
    if actor is not None:
        with torch.no_grad():
            a0 = actor.mean_action(feats_t(torch.from_numpy(s).to(DEV))).cpu().numpy()
            dists = []
            for t in T_AVG[1:]:
                st = torch.from_numpy(rotate(s, t).astype(np.float32)).to(DEV)
                att = actor.mean_action(feats_t(st)).cpu().numpy()
                dists.append(np.linalg.norm(att - a0, axis=1))
            out["W3_policy"] = float(np.mean(dists))
        # W4: deterministic 50-step return gap on matched start pairs
        s4 = rng.uniform(0, 2 * np.pi, (W4_PAIRS, 3)).astype(np.float32)
        t4 = rng.uniform(0, 2 * np.pi, W4_PAIRS).astype(np.float32)
        rets = []
        for starts in (s4, np.stack([rotate(s4[i], t4[i]) for i in range(W4_PAIRS)])):
            st = starts.copy()
            R = np.zeros(W4_PAIRS)
            for _ in range(EP_LEN):
                with torch.no_grad():
                    aa = actor.mean_action(feats_t(
                        torch.from_numpy(st.astype(np.float32)).to(DEV))).cpu().numpy()
                R += reward(st[:, 0], st[:, 1], st[:, 2], aa[:, 0], aa[:, 1])
                st[:, 0] += aa[:, 0]; st[:, 1] += aa[:, 1]
            rets.append(R)
        out["W4_return"] = float(np.abs(rets[0] - rets[1]).mean())
    return out


# ---------------- SAC ----------------
def run_sac(run, project, seed, Qstar):
    t0 = time.time()
    rng = np.random.default_rng(1000 + seed)
    torch.manual_seed(seed)
    critic, critic_t = Critic().to(DEV), Critic().to(DEV)
    critic_t.load_state_dict(critic.state_dict())
    actor = Actor().to(DEV)
    log_alpha = torch.zeros(1, requires_grad=True, device=DEV)
    opt_c = torch.optim.Adam(critic.parameters(), lr=LR0)
    opt_a = torch.optim.Adam(actor.parameters(), lr=LR0)
    opt_al = torch.optim.Adam([log_alpha], lr=LR0)
    scheds = [torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=ENV_STEPS, eta_min=LR1)
              for o in (opt_c, opt_a, opt_al)]
    bs = np.zeros((REPLAY, 3), np.float32); ba = np.zeros((REPLAY, 2), np.float32)
    br = np.zeros(REPLAY, np.float32); bs2 = np.zeros((REPLAY, 3), np.float32)
    n_in, ptr = 0, 0
    s = rng.uniform(0, 2 * np.pi, 3).astype(np.float32); ep_t = 0
    snaps = []
    ep_ret, ep_rets = 0.0, []

    def insert(s_, a_, r_, s2_):
        nonlocal n_in, ptr
        bs[ptr], ba[ptr], br[ptr], bs2[ptr] = s_, a_, r_, s2_
        ptr = (ptr + 1) % REPLAY; n_in += 1

    for t in range(1, ENV_STEPS + 1):
        if t <= WARMUP:
            a = rng.uniform(-A_MAX, A_MAX, 2).astype(np.float32)
        else:
            with torch.no_grad():
                st = torch.from_numpy(s[None]).to(DEV)
                a = actor.sample(feats_t(st))[0][0].cpu().numpy()
        r = float(reward(s[0], s[1], s[2], a[0], a[1]))
        s2 = s.copy(); s2[0] += a[0]; s2[1] += a[1]
        insert(s, a, r, s2)
        ep_ret += r
        s = s2; ep_t += 1
        if ep_t >= EP_LEN:
            ep_rets.append(ep_ret); ep_ret = 0.0
            s = rng.uniform(0, 2 * np.pi, 3).astype(np.float32); ep_t = 0
        if t > WARMUP:
            idx = rng.integers(min(n_in, REPLAY), size=BATCH)
            S = torch.from_numpy(bs[idx]).to(DEV)
            A = torch.from_numpy(ba[idx]).to(DEV)
            R = torch.from_numpy(br[idx]).to(DEV)
            S2 = torch.from_numpy(bs2[idx]).to(DEV)
            alpha = log_alpha.exp().detach()
            with torch.no_grad():
                a2, lp2 = actor.sample(feats_t(S2))
                emb2 = avg_embed(critic_t.enc, S2, project)
                qt = torch.min(critic_t.q1(emb2, a2), critic_t.q2(emb2, a2))
                y = R + GAMMA * (qt - alpha * lp2)
            emb = avg_embed(critic.enc, S, project)
            q1, q2 = critic.q1(emb, A), critic.q2(emb, A)
            loss_c = ((q1 - y) ** 2).mean() + ((q2 - y) ** 2).mean()
            opt_c.zero_grad(set_to_none=True); loss_c.backward(); opt_c.step()
            an, lpn = actor.sample(feats_t(S))
            embd = avg_embed(critic.enc, S, project).detach()
            qpi = torch.min(critic.q1(embd, an), critic.q2(embd, an))
            loss_a = (log_alpha.exp().detach() * lpn - qpi).mean()
            opt_a.zero_grad(set_to_none=True); loss_a.backward(); opt_a.step()
            loss_al = -(log_alpha * (lpn.detach() + TGT_ENT)).mean()
            opt_al.zero_grad(set_to_none=True); loss_al.backward(); opt_al.step()
            for sch in scheds:
                sch.step()
            with torch.no_grad():
                for p, pt in zip(critic.parameters(), critic_t.parameters()):
                    pt.mul_(1 - TAU).add_(TAU * p)
        if t % SNAP_EVERY == 0:
            final = (t == ENV_STEPS)
            e, emb_field = panel_E(critic, project, Qstar, final=final)
            w = panel_W(critic, project, actor=actor)
            row = dict(step=t, ep_ret_mean=float(np.mean(ep_rets[-20:])) if ep_rets else np.nan,
                       alpha=float(log_alpha.exp().item()), **e, **w)
            snaps.append(row)
            if final:
                S_ = np.fft.fftn(emb_field.reshape(NGRID, NGRID, NGRID, 64)
                                 .astype(np.float32), axes=(0, 1, 2)).astype(np.complex64) / NGRID ** 3
                Efield = (np.abs(S_) ** 2).sum(-1)
                np.savez_compressed(os.path.join(RES, f"spectrum_{run}.npz"),
                                    E=Efield.astype(np.float32))
            print(f"[{run}] t={t} ret={row['ep_ret_mean']:.2f} qmse={e['qmse']:.3e} "
                  f"(on={e['qmse_on']:.2e} off={e['qmse_off']:.2e}) emb_off={e['emb_off']:.3f} "
                  f"W1={w['W1_orbit_var']:.2e} ({time.time()-t0:.0f}s)", flush=True)
    with open(os.path.join(RES, f"snaps_{run}.csv"), "w", newline="") as f:
        wcsv = csv.DictWriter(f, list(snaps[0].keys())); wcsv.writeheader(); wcsv.writerows(snaps)
    return snaps[-1]


# ---------------- supervised controls ----------------
def run_sup(run, project, seed, Qstar):
    t0 = time.time()
    rng = np.random.default_rng(5000 + seed)
    torch.manual_seed(seed)
    critic = Critic().to(DEV)                 # twin heads; head q1 used for the fit
    opt = torch.optim.Adam(list(critic.enc.parameters()) + list(critic.q1.parameters()), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=SUP_STEPS, eta_min=1e-6)
    si = rng.integers(GRID_S.shape[0], size=200000)
    ai = rng.integers(81, size=200000)
    Sang = GRID_S[si].astype(np.float32)
    Aact = ACTIONS[ai].astype(np.float32)
    Y = Qstar[si, ai].astype(np.float32)
    snaps = []
    for step in range(1, SUP_STEPS + 1):
        j = rng.integers(200000, size=SUP_BATCH)
        S = torch.from_numpy(Sang[j]).to(DEV)
        A = torch.from_numpy(Aact[j]).to(DEV)
        Yt = torch.from_numpy(Y[j]).to(DEV)
        emb = avg_embed(critic.enc, S, project)
        q = critic.q1(emb, A)
        loss = ((q - Yt) ** 2).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if step % SUP_SNAP == 0 or step == SUP_STEPS:
            final = (step == SUP_STEPS)
            # E-panel with the single fitted head: monkey-set q2 = q1 for min()
            critic.q2.load_state_dict(critic.q1.state_dict())
            e, _ = panel_E(critic, project, Qstar, final=final)
            w = panel_W(critic, project, actor=None)
            snaps.append(dict(step=step, train_batch_mse=float(loss.item()), **e, **w))
            print(f"[{run}] step={step} batch_mse={loss.item():.3e} qmse={e['qmse']:.3e} "
                  f"(on={e['qmse_on']:.2e} off={e['qmse_off']:.2e}) ({time.time()-t0:.0f}s)", flush=True)
    with open(os.path.join(RES, f"snaps_{run}.csv"), "w", newline="") as f:
        wcsv = csv.DictWriter(f, list(snaps[0].keys())); wcsv.writeheader(); wcsv.writerows(snaps)
    return snaps[-1]


def main():
    print(f"[env] device={DEV} torch={torch.__version__}", flush=True)
    Qstar = E.get_qstar()
    with open(os.path.join(RES, "declared_RC1.json"), "w") as f:
        json.dump(dict(navg=NAVG, env_steps=ENV_STEPS, snap=SNAP_EVERY, batch=BATCH,
                       replay=REPLAY, tau=TAU, lr=[LR0, LR1], warmup=WARMUP,
                       target_entropy=TGT_ENT, sup=[SUP_STEPS, SUP_BATCH, SUP_SNAP],
                       e2_subgrid=E2_SUB, w_samples=[W_SAMPLES, W4_PAIRS],
                       critic_only_projection=True, grid=NGRID), f, indent=1)
    for seed in [0, 1, 2]:
        run_sup(f"RCS0_s{seed}", False, seed, Qstar)
    for seed in [0, 1, 2]:
        run_sup(f"RCSP_s{seed}", True, seed, Qstar)
    for seed in [0, 1, 2]:
        run_sac(f"RC0_s{seed}", False, seed, Qstar)
    for seed in [0, 1, 2]:
        run_sac(f"RCP_s{seed}", True, seed, Qstar)
    open(os.path.join(RES, "DONE"), "w").write(time.strftime("%F %T"))
    print("[done] RC1 compute complete", flush=True)


if __name__ == "__main__":
    main()
