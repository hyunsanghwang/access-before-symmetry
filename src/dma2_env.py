#!/usr/bin/env python3
"""DM-A2 reference: the same socket/nut MDP as DM-A at d = 6, on a grid
whose size is divisible by d.

DM-A section 5 found that its 256-point grid aliased Z/6-invariant content
into the "off-orbit" bins (6 does not divide 256, so subsampling/aliasing
p -> p mod N breaks the congruence p = 0 mod 6). Here NG = 288 and the
evaluation grid is 96, both divisible by 6. Two consequences are checked
rather than assumed:
  - 2pi/6 is now an exact grid shift (48 steps), so the period condition
    can be checked modularly as well as spectrally;
  - the spectral period deviation should fall from DM-A's 2.0e-5 to
    numerical zero. That is a prediction of DM-A's diagnosis and it is
    recorded as such in the gate file.
"""
import os, json
import numpy as np

RES = os.path.expanduser("~/Documents/rl/results_DMA2")
os.makedirs(RES, exist_ok=True)
NG = 288
NA = 31
A_MAX = 0.3
KAPPA = 8.0
ACT_COST = 0.01
GAMMA = 0.95
EP_LEN = 30
D = 6
ACTIONS = np.linspace(-A_MAX, A_MAX, NA)
H = 2 * np.pi / NG
GRID = np.arange(NG) * H
SHIFT = np.rint(ACTIONS / H).astype(int)
assert NG % D == 0


def reward(psi_post, phi, a, d=D, kappa=KAPPA):
    return (np.exp(kappa * (np.cos(d * (psi_post - phi)) - 1.0))
            - ACT_COST * np.asarray(a) ** 2)


def build_tables(d=D, kappa=KAPPA):
    I, J = np.meshgrid(np.arange(NG), np.arange(NG), indexing="ij")
    I, J = I.ravel(), J.ravel()
    R = np.empty((NG * NG, NA)); NXT = np.empty((NG * NG, NA), dtype=np.int64)
    for k in range(NA):
        i2 = (I + SHIFT[k]) % NG
        R[:, k] = reward(GRID[i2], GRID[J], ACTIONS[k], d, kappa)
        NXT[:, k] = i2 * NG + J
    return R, NXT


def value_iteration(R, NXT, tol=1e-10):
    Q = np.zeros_like(R)
    for it in range(200000):
        Qn = R + GAMMA * Q.max(axis=1)[NXT]
        dd = np.abs(Qn - Q).max(); Q = Qn
        if dd < tol:
            return Q, it + 1
    return Q, -1


def assert_symmetries(d=D, kappa=KAPPA, n=20000, seed=7):
    rng = np.random.default_rng(seed)
    psi = rng.uniform(0, 2 * np.pi, n); phi = rng.uniform(0, 2 * np.pi, n)
    a = rng.uniform(-A_MAX, A_MAX, n); t = rng.uniform(0, 2 * np.pi, n)
    g = 2 * np.pi / d
    base = reward(psi + a, phi, a, d, kappa)
    out = dict(
        Zd_on_phi=float(np.abs(reward(psi + a, phi + g, a, d, kappa) - base).max()),
        Zd_on_psi=float(np.abs(reward(psi + g + a, phi, a, d, kappa) - base).max()),
        diagonal=float(np.abs(reward(psi + t + a, phi + t, a, d, kappa) - base).max()))
    for k, v in out.items():
        assert v < 1e-12, (k, v)
    return out


def reduction_check(Q):
    Q3 = Q.reshape(NG, NG, NA)
    ref = Q3[:, 0, :]
    dev = 0.0
    for j in range(0, NG, 16):
        roll = np.take(ref, (np.arange(NG) - j) % NG, axis=0)
        dev = max(dev, float(np.abs(Q3[:, j, :] - roll).max()))
    return dev


def period_check(Q, d=D):
    """Spectral: all delta-energy at frequencies p = 0 mod d."""
    Q3 = Q.reshape(NG, NG, NA)
    F = np.fft.fft(Q3[:, 0, :], axis=0) / NG
    E = (np.abs(F) ** 2).sum(axis=1)
    p = np.rint(np.fft.fftfreq(NG) * NG).astype(int)
    assert len(set(p.tolist())) == NG
    return float(E[(p % d) != 0].sum() / E.sum())


def period_check_modular(Q, d=D):
    """Exact only because d | NG: shifting phi by NG/d grid steps must
    leave Q* unchanged. Not available at DM-A's NG = 256."""
    Q3 = Q.reshape(NG, NG, NA)
    sh = NG // d
    return float(np.abs(Q3 - np.roll(Q3, sh, axis=1)).max())


def greedy_rollout(Qfn, d=D, kappa=KAPPA, n=256, seed=777, steps=EP_LEN):
    rng = np.random.default_rng(seed)
    psi = rng.uniform(0, 2 * np.pi, n); phi = rng.uniform(0, 2 * np.pi, n)
    R = np.zeros(n); last = np.zeros(n)
    for _ in range(steps):
        a = ACTIONS[Qfn(psi, phi).argmax(axis=1)]
        psi = psi + a
        last = reward(psi, phi, a, d, kappa)
        R += last
    return float(R.mean()), float((last >= 0.9).mean())


def reach_rate(Qfn, d=D, kappa=KAPPA, n=1000, seed=11, steps=10):
    rng = np.random.default_rng(seed)
    psi = rng.uniform(0, 2 * np.pi, n); phi = rng.uniform(0, 2 * np.pi, n)
    ok = np.zeros(n, bool)
    for _ in range(steps):
        a = ACTIONS[Qfn(psi, phi).argmax(axis=1)]
        psi = psi + a
        ok |= (reward(psi, phi, a, d, kappa) >= 0.9)
    return float(ok.mean())


def gate(d=D, kappa=KAPPA):
    sym = assert_symmetries(d, kappa)
    R, NXT = build_tables(d, kappa)
    Q, it = value_iteration(R, NXT)
    red = reduction_check(Q)
    per = period_check(Q, d); perm = period_check_modular(Q, d)

    def idx(psi, phi):
        return ((np.rint(psi / H).astype(int) % NG) * NG
                + (np.rint(phi / H).astype(int) % NG))

    Qfn = lambda p, f: Q[idx(p, f)]
    Qbar = Q.reshape(NG, NG, NA).mean(axis=1)
    Qblind = lambda p, f: Qbar[np.rint(p / H).astype(int) % NG]
    g1 = reach_rate(Qfn, d, kappa)
    ropt, sopt = greedy_rollout(Qfn, d, kappa)
    rbl, sbl = greedy_rollout(Qblind, d, kappa)
    rec = dict(d=d, kappa=kappa, grid=NG, vi_iters=it, symmetries=sym,
               reduction_max_dev=red, period_max_dev=per,
               period_max_dev_modular=perm,
               period_max_dev_DMA_256=1.976929542487815e-05,
               G1_reach=g1, G1_pass=bool(g1 >= 0.95),
               return_optimal=ropt, success_optimal=sopt,
               return_phi_blind=rbl, success_phi_blind=sbl,
               blind_ratio=rbl / ropt, G2_pass=bool(rbl <= 0.3 * ropt),
               action_snapping="31 actions snapped to multiples of 2pi/%d; "
                               "%d distinct shifts" % (NG, len(set(SHIFT.tolist()))))
    print(f"[d={d} NG={NG}] sym {max(sym.values()):.1e} | reduction {red:.1e} "
          f"| period spectral {per:.1e} modular {perm:.1e} "
          f"(DM-A at 256: 2.0e-5) | G1 reach {g1:.3f} | opt {ropt:.2f} "
          f"(succ {sopt:.3f}) vs blind {rbl:.2f} (succ {sbl:.3f}) "
          f"ratio {rbl/ropt:.3f} G2={rec['G2_pass']}", flush=True)
    return Q, rec


if __name__ == "__main__":
    Q, rec = gate()
    np.save(os.path.join(RES, "Q_star_d6_288.npy"), Q.astype(np.float32))
    json.dump({"6": rec}, open(os.path.join(RES, "gates_DMA2.json"), "w"), indent=1)
    print("[gates]", rec["G1_pass"], rec["G2_pass"], flush=True)
