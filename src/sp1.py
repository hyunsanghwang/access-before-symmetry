#!/usr/bin/env python3
"""SP1 Part A (33 supervised runs) + Part B (9 SAC runs).

Supervised config mirrors RC5 Part C exactly (same optimizer, schedule,
budget, batch, sampling) with SP1's added metrics: the Qbar/Qhat x I/not-I
error decomposition, the fitted fraction of the shaping-invariant
E_I(Qhat), and the POLICY metrics RC5 never logged (greedy reach, greedy
agreement). Potentials are loaded from Part 0; targets Q' = Q - Phi are
derived in memory and never persisted.
"""
import os, sys, csv, json, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rc5, rc6
import rc1_env as E
import rc1_sac as C

RES = os.path.expanduser("~/Documents/rl/results_SP1")
RC5DIR = os.path.expanduser("~/Documents/rl/results_RC5")
NG = 64
SUP_STEPS, SUP_BATCH, SUP_SNAP = 50000, 8192, 5000
N_REACH = 1000


def fft3(x):
    return np.fft.fftn(x.reshape(NG, NG, NG, -1), axes=(0, 1, 2)) / NG ** 3


def emask(x, mask):
    F = fft3(x)
    return float((np.abs(F) ** 2).sum(-1)[mask].sum() / x.reshape(NG ** 3, -1).shape[1])


def policy_metrics(critic, project, Qstar, seed=11):
    """(c): greedy reach from fixed starts + greedy agreement on the grid.
    argmax_a Q_theta is unchanged by any action-independent Phi."""
    rng = np.random.default_rng(seed)
    s = rng.uniform(0, 2 * np.pi, (N_REACH, 3)).astype(np.float32)
    ok = np.zeros(N_REACH, bool)
    A81 = torch.from_numpy(E.ACTIONS.astype(np.float32)).to(C.DEV)
    for _ in range(10):
        st = torch.from_numpy(s).to(C.DEV)
        with torch.no_grad():
            emb = C.avg_embed(critic.enc, st, project)            # (B,64)
            qs = torch.stack([critic.q1(emb, A81[k].expand(N_REACH, 2))
                              for k in range(81)], 1)             # (B,81)
        a = E.ACTIONS[qs.argmax(1).cpu().numpy()]
        ok |= (E.reward(s[:, 0], s[:, 1], s[:, 2], a[:, 0], a[:, 1]) >= 0.9)
        s[:, 0] += a[:, 0]; s[:, 1] += a[:, 1]
    # grid agreement
    agree, tot = 0, 0
    for i in range(0, C.GRID_S.shape[0], 16384):
        st = torch.from_numpy(C.GRID_S[i:i + 16384].astype(np.float32)).to(C.DEV)
        n = st.shape[0]
        with torch.no_grad():
            emb = C.avg_embed(critic.enc, st, project)
            qs = torch.stack([critic.q1(emb, A81[k].expand(n, 2)) for k in range(81)], 1)
        gq = qs.argmax(1).cpu().numpy()
        ref = Qstar[i:i + 16384]
        agree += int((ref[np.arange(n), gq] >= ref.max(1) - 1e-9).sum()); tot += n
    return dict(greedy_reach=float(ok.mean()), greedy_agree=float(agree / tot))


def final_decomposition(critic, project, Qtarget, Qhat_ref, I, NOTI, DC):
    """(a)+(b): full 81-action error field, split Qbar/Qhat x I/not-I."""
    errs = np.empty((NG ** 3, 81), dtype=np.float32)
    A81 = torch.from_numpy(E.ACTIONS.astype(np.float32)).to(C.DEV)
    with torch.no_grad():
        for i in range(0, NG ** 3, 16384):
            st = torch.from_numpy(C.GRID_S[i:i + 16384].astype(np.float32)).to(C.DEV)
            n = st.shape[0]
            emb = C.avg_embed(critic.enc, st, project)
            q = torch.stack([critic.q1(emb, A81[k].expand(n, 2)) for k in range(81)], 1)
            errs[i:i + n] = q.cpu().numpy() - Qtarget[i:i + n]
    ebar = errs.mean(1)
    ehat = errs - ebar[:, None]
    return dict(floor_full=float((errs ** 2).mean()),
                err_I_bar=emask(ebar[:, None], I), err_I_hat=emask(ehat, I),
                err_notI_bar=emask(ebar[:, None], NOTI & ~DC),
                err_notI_hat=emask(ehat, NOTI & ~DC),
                err_DC_bar=emask(ebar[:, None], DC),
                fitted_I_hat=1.0 - emask(ehat, I) / Qhat_ref)


def run_sup_sp1(run, project, seed, Qtarget, ctx):
    """RC5's supervised trainer, verbatim config, with SP1's final metrics."""
    t0 = time.time()
    rng = np.random.default_rng(5000 + seed)
    torch.manual_seed(seed)
    critic = C.Critic().to(C.DEV)
    opt = torch.optim.Adam(list(critic.enc.parameters()) + list(critic.q1.parameters()),
                           lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=SUP_STEPS, eta_min=1e-6)
    si = rng.integers(C.GRID_S.shape[0], size=200000)
    ai = rng.integers(81, size=200000)
    Sang = C.GRID_S[si].astype(np.float32)
    Aact = E.ACTIONS[ai].astype(np.float32)
    Y = Qtarget[si, ai].astype(np.float32)
    snaps = []
    for step in range(1, SUP_STEPS + 1):
        j = rng.integers(200000, size=SUP_BATCH)
        S = torch.from_numpy(Sang[j]).to(C.DEV)
        A = torch.from_numpy(Aact[j]).to(C.DEV)
        Yt = torch.from_numpy(Y[j]).to(C.DEV)
        emb = C.avg_embed(critic.enc, S, project)
        loss = ((critic.q1(emb, A) - Yt) ** 2).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if step % SUP_SNAP == 0 or step == SUP_STEPS:
            critic.q2.load_state_dict(critic.q1.state_dict())
            e, _ = C.panel_E(critic, project, Qtarget, final=(step == SUP_STEPS))
            w = C.panel_W(critic, project, actor=None)
            snaps.append(dict(step=step, train_batch_mse=float(loss.item()), **e, **w))
    with open(os.path.join(RES, f"snaps_{run}.csv"), "w", newline="") as f:
        wc = csv.DictWriter(f, list(snaps[0].keys())); wc.writeheader(); wc.writerows(snaps)
    dec = final_decomposition(critic, project, Qtarget, ctx["E_I_Qhat"],
                              ctx["I"], ctx["NOTI"], ctx["DC"])
    pol = policy_metrics(critic, project, ctx["Qstar"])
    last = snaps[-1]
    row = dict(run=run, floor=float(last["qmse"]), **dec, **pol,
               W1=float(last["W1_orbit_var"]), W2=float(last["W2_lie"]))
    print(f"[A] {run}: floor={row['floor']:.5f} fitted_I_hat={row['fitted_I_hat']:+.4f} "
          f"reach={row['greedy_reach']:.3f} agree={row['greedy_agree']:.3f} "
          f"({time.time()-t0:.0f}s)", flush=True)
    return row


def main():
    print(f"[env] device={C.DEV}", flush=True)
    Es, Cs, sym, AVGC = rc5.setup_part_c()
    C.rotate = E.rotate                      # K-orbit W1/W3 (RC7 fix)
    rc6.PHI_MASK = (E.P3 != 0)
    rc6.P4_BAND = (np.abs(E.P3) == 4) & ~E.DC_MASK
    C.panel_E = rc6.panel_E6
    C.RES = RES; E.RES = RES
    Q = np.load(os.path.join(RC5DIR, "Q_tilde_star_4goal.npy")).astype(np.float64)
    P0 = json.load(open(os.path.join(RES, "part0.json")))
    PH = {k: v.astype(np.float64) for k, v in
          np.load(os.path.join(RES, "potentials.npz")).items()}
    I = (E.P3 != 0); NOTI = ~I; DC = E.DC_MASK
    ctx = dict(I=I, NOTI=NOTI, DC=DC, Qstar=Q,
               E_I_Qhat=P0["decomposition"]["E_I_Qhat"])
    targets = {"unshaped": Q}
    for k, p in PH.items():
        targets[k] = Q - p[:, None]

    plan = ([("E1", "unshaped", a) for a in ["S0", "SP", "SL1"]] +
            [("E4", "unshaped", "SP")] +
            [("E1", "phi_V", a) for a in ["S0", "SP", "SL1"]] +
            [("E1", "phi_c", a) for a in ["SP", "SL1"]] +
            [("E1", "phi_neg", "SP"), ("E1", "phi_rand", "SP")])
    rows = []
    for enc, cond, arm in plan:
        rc6.set_encoding(enc)
        project = arm != "S0"
        AVGC["mode"] = "l1" if arm == "SL1" else "emb"
        for seed in [0, 1, 2]:
            rows.append(run_sup_sp1(f"{enc}_{cond}_{arm}_s{seed}", project, seed,
                                    targets[cond], ctx))
            with open(os.path.join(RES, "partA.csv"), "w", newline="") as f:
                wc = csv.DictWriter(f, list(rows[0].keys()))
                wc.writeheader(); wc.writerows(rows)
    print("[A] done", flush=True)

    # ---------------- Part B: SAC ----------------
    rc6.set_encoding("E1")
    AVGC["mode"] = "emb"
    base_reward = E.reward
    A_phi = float(np.abs(PH["phi_c"]).max())
    print(f"[B] truncation boundary term A_phi*gamma^50 = "
          f"{A_phi * E.GAMMA ** E.EP_LEN:.4f}", flush=True)
    inner_pw = C.panel_W

    def panel_W_B(critic, project, actor=None, seed=123):
        out = inner_pw(critic, project, actor=actor, seed=seed)
        if actor is not None:
            rng = np.random.default_rng(777)
            s = rng.uniform(0, 2 * np.pi, (256, 3)).astype(np.float32)
            R = np.zeros(256)
            for _ in range(E.EP_LEN):
                with torch.no_grad():
                    aa = actor.mean_action(C.feats_t(torch.from_numpy(
                        s.astype(np.float32)).to(C.DEV))).cpu().numpy()
                R += base_reward(s[:, 0], s[:, 1], s[:, 2], aa[:, 0], aa[:, 1])
                s[:, 0] += aa[:, 0]; s[:, 1] += aa[:, 1]
            out["base_return"] = float(R.mean())
        else:
            out["base_return"] = np.nan
        return out
    C.panel_W = panel_W_B

    def shaped_reward_factory(p):
        F = np.fft.fftn(p.reshape(NG, NG, NG)) / NG ** 3
        keep = np.abs(F) > 1e-10 * np.abs(F).max()
        ms, ns, ps = E.M3[keep], E.N3[keep], E.P3[keep]
        co = F[keep]

        def phi_at(th1, th2, phi):
            ph = (np.multiply.outer(np.ravel(th1), ms) +
                  np.multiply.outer(np.ravel(th2), ns) +
                  np.multiply.outer(np.ravel(phi), ps))
            return np.real(np.exp(1j * ph) @ co).reshape(np.shape(th1))

        def r(th1, th2, phi, a1, a2):
            return (base_reward(th1, th2, phi, a1, a2)
                    + E.GAMMA * phi_at(th1 + a1, th2 + a2, phi) - phi_at(th1, th2, phi))
        return r

    for name, project, reward in [("B_E1_0", False, base_reward),
                                  ("B_E1_P", True, base_reward),
                                  ("B_E1_P_phic", True, shaped_reward_factory(PH["phi_c"]))]:
        E.reward = reward; C.reward = reward
        tgt = Q if reward is base_reward else targets["phi_c"]
        for seed in [0, 1, 2]:
            C.run_sac(f"{name}_s{seed}", project, seed, tgt)
    E.reward = base_reward; C.reward = base_reward
    print("[B] done", flush=True)
    open(os.path.join(RES, "DONE"), "w").write(time.strftime("%F %T"))
    print("[done] SP1 compute complete", flush=True)


if __name__ == "__main__":
    main()
