#!/usr/bin/env python3
"""RC5: diagnosis after RC4 — the ACCESSIBILITY HYPOTHESIS.

Part A: the finite order ladder on (Z/24)^2 — subgroups C_d (d=2,3,4,6) in
the first coordinate, targets S_d = S_H4 template with m rescaled, ORIGINAL
S_H4 coefficients mode-for-mode (draw held fixed across d). Arms per d:
baseline / embedding projection / layer-1 projection. CI(d) =
floor(l1)/floor(emb). d=4 doubles as reproduction gates vs Steps 3/4.
Part B: access amplitude (projected layer-1 energy in the |m|=d band), init
and trained, plus the RC4 (T^3, H-perp) and K1 points.
Part C (gated on R5-1 onset+monotonicity): the FOUR-GOAL reacher, K = Z/4
acting on phi alone, K-perp = {p = 0 mod 4} — fourth-order access on the
same state space where RC4's second-order H showed no catastrophe.
"""
import os, sys, csv, json, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.expanduser("~/Documents/inf/src"))
import experiment as E1
from experiment15 import NG, M24, N24, finite_theta
from experiment import feats, DEV

RES5 = os.path.expanduser("~/Documents/rl/results_RC5")
os.makedirs(RES5, exist_ok=True)
INF = os.path.expanduser("~/Documents/inf")

DS = [2, 3, 4, 6]
COEF_SEED_H4 = 104
DC2 = (M24 == 0) & (N24 == 0)
MASKS = {d: (M24 % d) == 0 for d in DS}
MASKS_T = {d: torch.from_numpy(m).to(DEV) for d, m in MASKS.items()}
X576 = torch.from_numpy(feats(finite_theta())).to(DEV)


def verify_annihilators():
    rep = {}
    for d in DS:
        elems = [((24 // d) * j, 0) for j in range(d)]
        brute = np.ones((NG, NG), bool)
        for (a, b) in elems:
            ph = np.exp(2j * np.pi * (M24 * a + N24 * b) / NG)
            brute &= np.abs(ph - 1) < 1e-9
        ok = bool((brute == MASKS[d]).all())
        rep[f"C{d}"] = dict(matches=ok, size=int(brute.sum()))
        assert ok
    with open(os.path.join(RES5, "annihilator_checks.json"), "w") as f:
        json.dump(rep, f, indent=1)
    print(f"[annih] {rep}", flush=True)


def target_d(d):
    """S_d with the ORIGINAL S_H4 coefficients mode-for-mode (declared order
    [(4,0),(4,1),(0,2),(4,-3)] -> [(d,0),(d,1),(0,2),(d,-3)])."""
    S = [(d, 0), (d, 1), (0, 2), (d, -3)]
    rng = np.random.default_rng(COEF_SEED_H4)
    A = rng.standard_normal((2, 4)); B = rng.standard_normal((2, 4))
    scale = 1.0 / np.sqrt(((A ** 2 + B ** 2).sum(axis=1)) / 2.0)
    K = np.array(S, float)
    th = finite_theta()
    ph = th @ K.T
    y = (np.cos(ph) @ A.T + np.sin(ph) @ B.T) * scale
    m = np.array([k[0] for k in S]); n = np.array([k[1] for k in S])
    assert ((m % d) == 0).all() and (np.abs(np.array(S)) <= max(d, 3)).all()
    return S, y


def proj_t(act, d):
    A = act.reshape(NG, NG, -1)
    F = torch.fft.fft2(A, dim=(0, 1)) * MASKS_T[d][..., None]
    return torch.fft.ifft2(F, dim=(0, 1)).real.reshape(NG * NG, -1)


def row_on_S(emb, W, S):
    U, _, _ = np.linalg.svd(W.T, full_matrices=False)
    er = emb @ (U @ U.T)
    F = np.fft.fft2(er.reshape(NG, NG, -1), axes=(0, 1)) / (NG * NG)
    Efield = (np.abs(F) ** 2).sum(-1)
    sm = np.zeros((NG, NG), bool)
    for (a, b) in S:
        for (mm, nn) in [(a, b), (-a, -b)]:
            sm[mm % NG, nn % NG] = True
    nondc = Efield[~DC2].sum()
    return float(Efield[sm & ~DC2].sum() / max(nondc, 1e-300))


def train_fin(run, arm, d, seed, y, S, act="gelu"):
    """Step-1-config finite trainer; op sequence mirrors Steps 3/4 (d=4
    reproduction-gated)."""
    t0 = time.time()
    Y = torch.from_numpy(y.astype(np.float32)).to(DEV)
    torch.manual_seed(seed)
    if act == "gelu":
        model = E1.Net().to(DEV)
    else:
        import experiment4 as E4
        model = E4.Net4("relu", 256).to(DEV)
    enc = model.enc
    head = model.readout if act == "gelu" else model.readout
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30000, eta_min=1e-6)
    stop, final, lock = 30000, None, None

    def fwd():
        h1 = enc[1](enc[0](X576))
        h1e = proj_t(h1, d) if arm == "l1" else h1
        h2 = enc[3](enc[2](h1e))
        emb = enc[4](h2)
        embe = proj_t(emb, d) if arm == "emb" else emb
        return model.readout(embe), h1, embe

    for step in range(1, 30001):
        opt.zero_grad(set_to_none=True)
        out, _, _ = fwd()
        loss = ((out - Y) ** 2).mean()
        loss.backward(); opt.step(); sched.step()
        done = False
        if step % 100 == 0 or step == 1:
            tl = loss.item()
            if tl <= 1e-5:
                stop, final, done = step, tl, True
            else:
                final = tl
        if (step % 250 == 0 or done) and lock is None:
            with torch.no_grad():
                _, _, embe = fwd()
            r = row_on_S(embe.cpu().numpy().astype(np.float64),
                         model.readout.weight.detach().cpu().numpy(), S)
            if r >= 0.999:
                lock = step
        if done:
            break
    with torch.no_grad():
        _, h1, embe = fwd()
    ann = MASKS[d]
    Ef = (np.abs(np.fft.fft2(embe.cpu().numpy().reshape(NG, NG, -1),
                             axes=(0, 1)) / NG ** 2) ** 2).sum(-1)
    nondc = Ef[~DC2].sum()
    res = dict(run=run, d=d, arm=arm, act=act, seed=seed, steps=stop,
               train_mse=final, hit_target=final <= 1e-5, lockin=lock,
               emb_off=float(Ef[~ann].sum() / max(nondc, 1e-300)))
    # trained access amplitude for baselines (Part B)
    if arm == "plain":
        res["access_trained"] = access_amplitude(
            h1.cpu().numpy().astype(np.float64), d)
    print(f"[A d={d} {arm}{'' if act=='gelu' else ':relu'}] {run}: "
          f"mse={final:.3e} hit={res['hit_target']} steps={stop} lock={lock} "
          f"({time.time()-t0:.0f}s)", flush=True)
    return res


def access_amplitude(h1, d):
    """Energy fraction of the C_d-perp-projected layer-1 basis in the
    fundamental band {|m| = d} (non-DC, within the projected subspace)."""
    F = np.fft.fft2(h1.reshape(NG, NG, -1), axes=(0, 1)) / NG ** 2
    Ef = (np.abs(F) ** 2).sum(-1)
    ann = MASKS[d] & ~DC2
    band = (np.abs(M24) == d) & ann
    return float(Ef[band].sum() / max(Ef[ann].sum(), 1e-300))


def access_init(d, seeds=(0, 1, 2)):
    out = []
    for s in seeds:
        torch.manual_seed(s)
        model = E1.Net().to(DEV)
        with torch.no_grad():
            h1 = model.enc[1](model.enc[0](X576)).cpu().numpy().astype(np.float64)
        out.append(access_amplitude(h1, d))
    return out


def access_k1_rc4():
    """K1 point ((Z/24)^2, band (1,1)) and RC4 point (T^3 32^3, H-perp
    m+p=0, band (1,n,-1)) at init, 3 seeds each."""
    k1mask = ((M24 - N24) % NG) == 0
    k1band = k1mask & (np.abs(M24) == 1)
    k1 = []
    for s in range(3):
        torch.manual_seed(s)
        model = E1.Net().to(DEV)
        with torch.no_grad():
            h1 = model.enc[1](model.enc[0](X576)).cpu().numpy().astype(np.float64)
        F = np.fft.fft2(h1.reshape(NG, NG, -1), axes=(0, 1)) / NG ** 2
        Ef = (np.abs(F) ** 2).sum(-1)
        ann = k1mask & ~DC2
        k1.append(float(Ef[k1band & ~DC2].sum() / Ef[ann].sum()))
    import rc1_sac as C
    ng = 32
    g = 2 * np.pi * np.arange(ng) / ng
    G1, G2, GP = np.meshgrid(g, g, g, indexing="ij")
    S3 = np.stack([G1.ravel(), G2.ravel(), GP.ravel()], 1).astype(np.float32)
    import rc1_env as Erc
    X3 = torch.from_numpy(Erc.encode(S3)).to(DEV)
    f3 = np.rint(np.fft.fftfreq(ng) * ng).astype(int)
    M3, N3, P3 = np.meshgrid(f3, f3, f3, indexing="ij")
    hmask = ((M3 + P3) % ng) == 0
    dc3 = (M3 == 0) & (N3 == 0) & (P3 == 0)
    band3 = hmask & (np.abs(M3) == 1)
    rc4 = []
    for s in range(3):
        torch.manual_seed(s)
        enc = C.Encoder().to(DEV)
        with torch.no_grad():
            h1 = enc.net[1](enc.net[0](X3)).cpu().numpy().astype(np.float64)
        F = np.fft.fftn(h1.reshape(ng, ng, ng, -1), axes=(0, 1, 2)) / ng ** 3
        Ef = (np.abs(F) ** 2).sum(-1)
        rc4.append(float(Ef[band3 & ~dc3].sum() / Ef[hmask & ~dc3].sum()))
    return k1, rc4


# =================== Part C: four-goal reacher ===================
def setup_part_c():
    import rc1_env as E
    import rc1_sac as C
    E.GAMMA = 0.95
    C.GAMMA = 0.95
    E.ACT_COST = 0.01

    def reward4(th1, th2, phi, a1, a2):
        t1, t2 = th1 + a1, th2 + a2
        x, y = E.fk(t1, t2)
        r = 0.0
        for j in range(4):
            gx = E.RG * np.cos(phi + j * np.pi / 2)
            gy = E.RG * np.sin(phi + j * np.pi / 2)
            r = r + np.exp(-((x - gx) ** 2 + (y - gy) ** 2) / E.SIGMA ** 2)
        return r - E.ACT_COST * (a1 ** 2 + a2 ** 2)

    E.reward = reward4
    C.reward = reward4
    # K = Z/4 on phi alone
    rng = np.random.default_rng(7)
    s = rng.uniform(0, 2 * np.pi, (20000, 3))
    a = rng.uniform(-E.A_MAX, E.A_MAX, (20000, 2))
    r0 = reward4(s[:, 0], s[:, 1], s[:, 2], a[:, 0], a[:, 1])
    r1 = reward4(s[:, 0], s[:, 1], s[:, 2] + np.pi / 2, a[:, 0], a[:, 1])
    sym = float(np.abs(r1 - r0).max())
    assert sym < 1e-12, f"K-invariance failed {sym}"
    # K-perp mask: p = 0 mod 4
    E.OFF_MASK = (E.P3 % 4) != 0
    # orbit machinery: N=4, phi only
    C.NAVG = 4
    C.T_AVG = np.array([0, np.pi / 2, np.pi, 3 * np.pi / 2])

    def rotate_phi(s_, t):
        out = s_.copy()
        out[..., 2] = out[..., 2] + t
        return out
    E.rotate = rotate_phi            # W1/W2 orbits now over K's action

    AVGC = {"mode": "emb"}

    def avg_embed_c(enc, s_angles_t, project):
        if not project:
            return enc(C.feats_t(s_angles_t))
        B = s_angles_t.shape[0]
        sc = s_angles_t.unsqueeze(0).expand(4, B, 3).clone()
        tt = torch.from_numpy(C.T_AVG.astype(np.float32)).to(s_angles_t.device).view(4, 1)
        sc[..., 2] = sc[..., 2] + tt
        x = C.feats_t(sc.reshape(4 * B, 3))
        if AVGC["mode"] == "emb":
            return enc(x).reshape(4, B, 64).mean(dim=0)
        h1 = enc.net[1](enc.net[0](x)).reshape(4, B, 256).mean(dim=0)
        return enc.net[4](enc.net[3](enc.net[2](h1)))
    C.avg_embed = avg_embed_c
    # discrete W2 variant: generator difference (deviation, declared)
    _orig_pw = C.panel_W

    def panel_W5(critic, project, actor=None, seed=123):
        out = _orig_pw(critic, project, actor=actor, seed=seed)
        rng2 = np.random.default_rng(seed)
        s_ = rng2.uniform(0, 2 * np.pi, (2048, 3)).astype(np.float32)
        a_ = rng2.uniform(-E.A_MAX, E.A_MAX, (2048, 2)).astype(np.float32)
        at = torch.from_numpy(a_).to(C.DEV)
        with torch.no_grad():
            q0 = C.q_eval(critic, torch.from_numpy(s_).to(C.DEV), at, project).cpu().numpy()
            sg = s_.copy(); sg[:, 2] += np.pi / 2
            qg = C.q_eval(critic, torch.from_numpy(sg).to(C.DEV), at, project).cpu().numpy()
        out["W2_lie"] = float(np.abs(qg - q0).mean())   # discrete-generator variant
        return out
    C.panel_W = panel_W5
    return E, C, sym, AVGC


def main():
    print(f"[env] device={DEV} torch={torch.__version__}", flush=True)
    verify_annihilators()
    decl = list(csv.DictReader(open(os.path.join(INF, "results", "declared_supports.csv"))))
    h4 = next(r for r in decl if r["task"] == "H4")
    assert h4["declared_support_modes"] == "(4,0);(4,1);(0,2);(4,-3)"
    assert int(h4["coef_seed"]) == COEF_SEED_H4
    print("[declare] S_H4 template + coef seed 104 verified from disk", flush=True)

    # ---- Part A ladder ----
    rows = []
    for d in DS:
        S, y = target_d(d)
        for arm in ["plain", "emb", "l1"]:
            for seed in [0, 1, 2]:
                rows.append(train_fin(f"d{d}_{arm}_s{seed}", arm, d, seed, y, S))
    # ReLU confirmatory at d=4 (2 seeds, l1 + emb for its own ratio)
    S4, y4 = target_d(4)
    for arm in ["emb", "l1"]:
        for seed in [0, 1]:
            rows.append(train_fin(f"relu4_{arm}_s{seed}", arm, 4, seed, y4, S4, act="relu"))
    with open(os.path.join(RES5, "partA_ladder.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, sorted({k for r in rows for k in r}, key=str))
        w.writeheader(); w.writerows(rows)
    print("[A] done", flush=True)

    # CI + gate check for Part C
    def floors(d, arm, act="gelu"):
        return sorted(float(r["train_mse"]) for r in rows
                      if r["d"] == d and r["arm"] == arm and r["act"] == act
                      and str(r["run"]).startswith(("d", "relu")[act != "gelu"]))
    CI = {d: [l / e for l, e in zip(floors(d, "l1"), floors(d, "emb"))] for d in DS}
    ci_mean = {d: float(np.mean(CI[d])) for d in DS}
    print(f"[CI] {ci_mean}", flush=True)
    partC_gate = ci_mean[3] > 1.5 and all(
        ci_mean[a] <= ci_mean[b] + 1e-9 for a, b in zip(DS, DS[1:]))

    # ---- Part B access ----
    acc = {d: dict(init=access_init(d)) for d in DS}
    for d in DS:
        acc[d]["trained"] = [r["access_trained"] for r in rows
                             if r["d"] == d and r["arm"] == "plain" and r["act"] == "gelu"]
    k1pt, rc4pt = access_k1_rc4()
    with open(os.path.join(RES5, "partB_access.json"), "w") as f:
        json.dump(dict(ladder=acc, K1_point=k1pt, RC4_point=rc4pt, CI=CI,
                       CI_mean=ci_mean, partC_gate=bool(partC_gate)), f, indent=1)
    print(f"[B] access init means: "
          f"{ {d: round(float(np.mean(acc[d]['init'])), 5) for d in DS} } "
          f"K1={np.mean(k1pt):.5f} RC4={np.mean(rc4pt):.5f} partC_gate={partC_gate}",
          flush=True)

    # ---- Part C (gated) ----
    if not partC_gate:
        print("[C] gate not met (R5-1 onset/monotonicity); Part C not run", flush=True)
        open(os.path.join(RES5, "DONE"), "w").write("partC-not-run")
        return
    E, C, sym, AVGC = setup_part_c()
    C.RES = RES5
    E.RES = RES5
    print(f"[C] four-goal K-invariance {sym:.2e}", flush=True)
    R, NXT = E.build_tables()
    Q, it = E.value_iteration(R, NXT, tol=1e-10)
    np.save(os.path.join(RES5, "Q_tilde_star_4goal.npy"), Q.astype(np.float32))
    dcq, onq, offq = E.field_split(Q)
    gate = E.sanity_gate(Q)          # r >= 0.9 within 10 steps (sum-form)
    chk = dict(vi_iters=it, reach_gate=gate, off_Kperp_rel=offq / (dcq + onq + offq),
               dc_frac=dcq / (dcq + onq + offq))
    with open(os.path.join(RES5, "partC_gates.json"), "w") as f:
        json.dump(chk, f, indent=1)
    print(f"[C gates] reach={gate:.3f} offK={chk['off_Kperp_rel']:.2e}", flush=True)
    assert gate >= 0.95, "Part C reach gate failed"
    for name, project, mode in [("S0", False, "emb"), ("SP", True, "emb"),
                                ("SL1", True, "l1")]:
        AVGC["mode"] = mode
        for seed in [0, 1, 2]:
            C.run_sup(f"C{name}_s{seed}", project, seed, Q)
    s0 = sorted(float(list(csv.DictReader(open(os.path.join(RES5, f"snaps_CS0_s{s}.csv"))))[-1]["qmse"]) for s in range(3))
    sp = sorted(float(list(csv.DictReader(open(os.path.join(RES5, f"snaps_CSP_s{s}.csv"))))[-1]["qmse"]) for s in range(3))
    sl = sorted(float(list(csv.DictReader(open(os.path.join(RES5, f"snaps_CSL1_s{s}.csv"))))[-1]["qmse"]) for s in range(3))
    sep = sum(l >= 4 * p for l, p in zip(sl, sp)) >= 2
    print(f"[C sup] S0={s0} SP={sp} SL1={sl} clean_sep={sep}", flush=True)
    if sep:
        for name, project, mode in [("A0", False, "emb"), ("AP", True, "emb"),
                                    ("AL1", True, "l1")]:
            AVGC["mode"] = mode
            for seed in [0, 1, 2]:
                C.run_sac(f"C{name}_s{seed}", project, seed, Q)
        print("[C sac] done", flush=True)
    else:
        print("[C sac] skipped (supervised did not separate >=4x in >=2/3)", flush=True)
    open(os.path.join(RES5, "DONE"), "w").write(time.strftime("%F %T"))
    print("[done] RC5 compute complete", flush=True)


if __name__ == "__main__":
    main()
