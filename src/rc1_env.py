#!/usr/bin/env python3
"""RC1 environment + approximate ground truth.

Kinematic 2-link planar reacher on T^3 = (theta1, theta2, phi), movable goal
on a circle, dense smooth reward. Symmetry: the diagonal circle
H = {(t,0,t)}; annihilator H-perp = {(m,n,p): m+p=0}.

Qtilde* ("Q~*"): value iteration on the 48^3 x (9x9) discretized MDP with
nearest-grid-state transitions -- an APPROXIMATE reference, labeled Q~*
in every use.
"""
import os, json
import numpy as np

L1, L2 = 1.0, 0.7
RG = 1.2
SIGMA = 0.25
ACT_COST = 0.01
A_MAX = 0.3
GAMMA = 0.95
EP_LEN = 50
NGRID = 64
NACT = 9                      # per dimension -> 81 actions
RES = os.path.expanduser("~/Documents/rl/results_RC1")
os.makedirs(RES, exist_ok=True)

assert 0.3 <= RG <= 1.7, "goal radius must lie in the reachable annulus"

ACT_1D = np.linspace(-A_MAX, A_MAX, NACT)
ACTIONS = np.stack(np.meshgrid(ACT_1D, ACT_1D, indexing="ij"), -1).reshape(-1, 2)  # (81,2)


def fk(th1, th2):
    x = L1 * np.cos(th1) + L2 * np.cos(th1 + th2)
    y = L1 * np.sin(th1) + L2 * np.sin(th1 + th2)
    return x, y


def reward(th1, th2, phi, a1, a2):
    """r(s,a) with the step applied: dense, smooth, bounded."""
    t1, t2 = th1 + a1, th2 + a2
    x, y = fk(t1, t2)
    gx, gy = RG * np.cos(phi), RG * np.sin(phi)
    d2 = (x - gx) ** 2 + (y - gy) ** 2
    return np.exp(-d2 / SIGMA ** 2) - ACT_COST * (a1 ** 2 + a2 ** 2)


def encode(s):
    """(...,3) angles -> (...,6) cos/sin features."""
    th1, th2, phi = s[..., 0], s[..., 1], s[..., 2]
    return np.stack([np.cos(th1), np.sin(th1), np.cos(th2), np.sin(th2),
                     np.cos(phi), np.sin(phi)], axis=-1).astype(np.float32)


def rotate(s, t):
    """h_t . s = (th1+t, th2, phi+t)."""
    out = s.copy()
    out[..., 0] = s[..., 0] + t
    out[..., 2] = s[..., 2] + t
    return out


def assert_symmetry(n=20000, seed=7):
    rng = np.random.default_rng(seed)
    s = rng.uniform(0, 2 * np.pi, (n, 3))
    a = rng.uniform(-A_MAX, A_MAX, (n, 2))
    t = rng.uniform(0, 2 * np.pi, n)
    r0 = reward(s[:, 0], s[:, 1], s[:, 2], a[:, 0], a[:, 1])
    sh = rotate(s, t)
    r1 = reward(sh[:, 0], sh[:, 1], sh[:, 2], a[:, 0], a[:, 1])
    m = float(np.abs(r1 - r0).max())
    assert m < 1e-12, f"symmetry assertion failed: {m}"
    return m


# ---------------- discretized MDP + value iteration ----------------
def build_tables():
    h = 2 * np.pi / NGRID
    grid = np.arange(NGRID) * h
    # action -> index shift (nearest-grid snapping), per dimension
    shift = np.rint(ACT_1D / h).astype(np.int64)             # (9,)
    I1, I2, IP = np.meshgrid(np.arange(NGRID), np.arange(NGRID),
                             np.arange(NGRID), indexing="ij")
    I1, I2, IP = I1.ravel(), I2.ravel(), IP.ravel()          # (N,)
    N = NGRID ** 3
    TH1, TH2, PHI = grid[I1], grid[I2], grid[IP]
    R = np.empty((N, NACT * NACT), dtype=np.float32)
    NXT = np.empty((N, NACT * NACT), dtype=np.int64)
    for k, (a1, a2) in enumerate(ACTIONS):
        R[:, k] = reward(TH1, TH2, PHI, a1, a2)
        j1 = (I1 + shift[k // NACT]) % NGRID
        j2 = (I2 + shift[k % NACT]) % NGRID
        NXT[:, k] = (j1 * NGRID + j2) * NGRID + IP
    return R, NXT


def value_iteration(R, NXT, tol=1e-10):
    Q = np.zeros(R.shape, dtype=np.float64)
    it = 0
    while True:
        it += 1
        V = Q.max(axis=1)
        Qn = R + GAMMA * V[NXT]
        d = np.abs(Qn - Q).max()
        Q = Qn
        if d < tol:
            return Q, it


FREQS = np.rint(np.fft.fftfreq(NGRID) * NGRID).astype(int)
assert len(set(FREQS.tolist())) == NGRID
M3, N3, P3 = np.meshgrid(FREQS, FREQS, FREQS, indexing="ij")
OFF_MASK = ((M3 + P3) % NGRID) != 0          # off-H-perp (mod-48 realization)
DC_MASK = (M3 == 0) & (N3 == 0) & (P3 == 0)


def field_split(F):
    """F: (N, C) uniform-grid field -> (dc, on, off) Parseval energies."""
    A = F.reshape(NGRID, NGRID, NGRID, -1).astype(np.float32)
    S = np.fft.fftn(A, axes=(0, 1, 2)).astype(np.complex64) / (NGRID ** 3)
    E = (np.abs(S) ** 2).sum(axis=-1)
    return (float(E[DC_MASK].sum()), float(E[~OFF_MASK & ~DC_MASK].sum()),
            float(E[OFF_MASK].sum()))


def qstar_checks(Q):
    """Invariance + harmonic composition of Q~*; writes JSON."""
    dc, on, off = field_split(Q)
    tot = dc + on + off
    E = None
    A = Q.reshape(NGRID, NGRID, NGRID, -1).astype(np.float32)
    S = np.fft.fftn(A, axes=(0, 1, 2)).astype(np.complex64) / (NGRID ** 3)
    E = (np.abs(S) ** 2).sum(axis=-1)
    nondc = E[~DC_MASK].sum()
    shells = {}
    order = np.abs(M3) + np.abs(N3) + np.abs(P3)
    for lo, hi in [(1, 2), (3, 4), (5, 8), (9, 16), (17, 72)]:
        m = (order >= lo) & (order <= hi) & ~DC_MASK
        shells[f"order_{lo}_{hi}"] = float(E[m].sum() / nondc)
    out = dict(off_rel=off / tot, dc_frac=dc / tot,
               on_nonDC_frac=on / (on + off),
               shells_nonDC=shells)
    with open(os.path.join(RES, "qstar_checks.json"), "w") as f:
        json.dump(out, f, indent=1)
    return out


def sanity_gate(Q, n_starts=1000, seed=11):
    """Greedy on Q~* from continuous random starts: reward >= 0.9 per step
    within 10 steps for >= 95% of starts."""
    rng = np.random.default_rng(seed)
    s = rng.uniform(0, 2 * np.pi, (n_starts, 3))
    h = 2 * np.pi / NGRID
    ok = np.zeros(n_starts, dtype=bool)
    for step in range(10):
        i1 = np.rint(s[:, 0] / h).astype(int) % NGRID
        i2 = np.rint(s[:, 1] / h).astype(int) % NGRID
        ip = np.rint(s[:, 2] / h).astype(int) % NGRID
        idx = (i1 * NGRID + i2) * NGRID + ip
        a = ACTIONS[Q[idx].argmax(axis=1)]
        r = reward(s[:, 0], s[:, 1], s[:, 2], a[:, 0], a[:, 1])
        ok |= (r >= 0.9)
        s[:, 0] += a[:, 0]; s[:, 1] += a[:, 1]
    return float(ok.mean())


def get_qstar(force=False):
    path = os.path.join(RES, "Q_tilde_star.npy")
    if os.path.exists(path) and not force:
        return np.load(path)
    sym = assert_symmetry()
    print(f"[symmetry] max |r(hs,a)-r(s,a)| = {sym:.2e} (assert < 1e-12 passed)", flush=True)
    R, NXT = build_tables()
    Q, it = value_iteration(R, NXT)
    np.save(path, Q.astype(np.float64))
    chk = qstar_checks(Q)
    gate = sanity_gate(Q)
    with open(os.path.join(RES, "qstar_gate.json"), "w") as f:
        json.dump(dict(vi_iterations=it, gate_frac=gate, symmetry_max=sym), f, indent=1)
    print(f"[Q~*] VI iters={it} range=[{Q.min():.3f},{Q.max():.3f}] "
          f"off_rel={chk['off_rel']:.2e} gate={gate:.3f}", flush=True)
    return Q


if __name__ == "__main__":
    get_qstar(force=True)
