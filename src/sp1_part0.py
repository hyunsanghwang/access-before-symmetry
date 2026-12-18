#!/usr/bin/env python3
"""SP1 Part 0: the analytic decomposition, the four potentials, and the
shaping validations. No training. Potentials are saved (64^3 float32) for
the training stage; no new Qtilde* arrays are written.

Lemma (structural, verified here, not a finding): potential-based shaping
gives Q'* = Q* - Phi and V'* = V* - Phi, so the advantage A* = Q* - V* is
invariant. Decomposing Q*(s,a) = Qbar(s) + Qhat(s,a) with sum_a Qhat = 0,
any Phi(s) acts on Qbar alone.
"""
import os, sys, json
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rc5
import rc1_env as E
import rc1_sac as C

RES = os.path.expanduser("~/Documents/rl/results_SP1")
RC5DIR = os.path.expanduser("~/Documents/rl/results_RC5")
os.makedirs(RES, exist_ok=True)
ALPHA = 0.21181005239486694          # four-goal reacher entropy scale, from results_RC7
NG = 64
RAND_SEED = 500


def fft3(x):
    return np.fft.fftn(x.reshape(NG, NG, NG, -1), axes=(0, 1, 2)) / NG ** 3


def energy(x, mask):
    """Spectral energy of a (N, C) field on `mask`, summed over channels and
    divided by C -> per-action MSE units."""
    F = fft3(x)
    Ef = (np.abs(F) ** 2).sum(-1)
    return float(Ef[mask].sum() / x.reshape(NG ** 3, -1).shape[1])


def project(x, mask):
    """Keep only `mask` modes of a (N,) real field."""
    F = np.fft.fftn(x.reshape(NG, NG, NG))
    F[~mask] = 0
    return np.real(np.fft.ifftn(F)).ravel()


def main():
    Es, Cs, sym, AVGC = rc5.setup_part_c()      # four-goal reward, K masks, orbit
    print(f"[sym] four-goal K-invariance {sym:.2e}", flush=True)
    Q = np.load(os.path.join(RC5DIR, "Q_tilde_star_4goal.npy")).astype(np.float64)
    nA = Q.shape[1]
    I = (E.P3 != 0)                      # declared inaccessible set under E1
    NOTI = ~I
    DC = E.DC_MASK

    Qbar = Q.mean(axis=1)                               # (N,)
    Qhat = Q - Qbar[:, None]                            # (N, 81), sum_a = 0
    assert np.abs(Qhat.sum(axis=1)).max() < 1e-9

    dec = dict(
        E_I_Qbar=energy(Qbar[:, None], I), E_I_Qhat=energy(Qhat, I),
        E_notI_Qbar=energy(Qbar[:, None], NOTI & ~DC), E_notI_Qhat=energy(Qhat, NOTI & ~DC),
        E_DC_Qbar=energy(Qbar[:, None], DC), nA=nA)
    dec["f_V"] = dec["E_I_Qbar"] / (dec["E_I_Qbar"] + dec["E_I_Qhat"])
    dec["weak_lever_flag"] = bool(dec["f_V"] < 0.2)
    print(f"[part0] E_I(Qbar)={dec['E_I_Qbar']:.6f} E_I(Qhat)={dec['E_I_Qhat']:.6f} "
          f"f_V={dec['f_V']:.4f} weak_lever={dec['weak_lever_flag']}", flush=True)

    # ---------------- potentials (all K-invariant by construction) ----------------
    phi_V = project(Qbar, I)
    # Phi_c: coarse 16^3 VI -> action-mean -> I-projection -> spectral upsample
    ng0 = E.NGRID
    E.NGRID = 16
    R16, N16 = E.build_tables()
    Qc16, it16 = E.value_iteration(R16, N16, tol=1e-8)
    E.NGRID = ng0
    f16 = np.rint(np.fft.fftfreq(16) * 16).astype(int)
    M16, N16g, P16 = np.meshgrid(f16, f16, f16, indexing="ij")
    I16 = (P16 != 0)
    Fc = np.fft.fftn(Qc16.mean(axis=1).reshape(16, 16, 16))
    Fc[~I16] = 0
    Fbig = np.zeros((NG, NG, NG), dtype=complex)         # spectral zero-pad upsample
    for a, ia in enumerate(f16):
        for b, ib in enumerate(f16):
            for c, ic in enumerate(f16):
                Fbig[ia % NG, ib % NG, ic % NG] = Fc[a, b, c] * (NG ** 3 / 16 ** 3)
    phi_c = np.real(np.fft.ifftn(Fbig)).ravel()
    phi_neg = -phi_V
    # Phi_rand: Phi_V's per-mode magnitudes on I, random phases, real & K-invariant
    rng = np.random.default_rng(RAND_SEED)
    FV = np.fft.fftn(phi_V.reshape(NG, NG, NG))
    mag = np.abs(FV)
    ph = rng.uniform(0, 2 * np.pi, FV.shape)
    idx = np.indices(FV.shape)
    neg = tuple((-idx[i]) % NG for i in range(3))
    ph = 0.5 * (ph - ph[neg])                            # enforce conjugate symmetry
    Frand = mag * np.exp(1j * ph)
    phi_rand = np.real(np.fft.ifftn(Frand)).ravel()
    phi_rand *= np.sqrt(np.sum(phi_V ** 2) / np.sum(phi_rand ** 2))

    PH = dict(phi_V=phi_V, phi_c=phi_c, phi_neg=phi_neg, phi_rand=phi_rand)
    checks = {}
    for name, p in PH.items():
        # K-invariance of the potential (p = 0 mod 4 support), real, and energy
        Fp = np.fft.fftn(p.reshape(NG, NG, NG))
        offK = float((np.abs(Fp[(E.P3 % 4) != 0]) ** 2).sum() /
                     max((np.abs(Fp) ** 2).sum(), 1e-300))
        resid = energy((Q - p[:, None]).mean(axis=1)[:, None], I)
        checks[name] = dict(off_K_rel=offK, energy_I=energy(p[:, None], I),
                            resid_I_Qbar=resid)
        assert offK < 1e-20, f"{name} not K-invariant: {offK}"
    checks["phi_c"]["cos_with_phi_V"] = float(
        np.dot(phi_c, phi_V) / np.sqrt(np.dot(phi_c, phi_c) * np.dot(phi_V, phi_V)))
    checks["phi_c"]["rel_sq_error"] = float(
        np.sum((phi_V - phi_c) ** 2) / np.sum(phi_V ** 2))
    checks["phi_c"]["vi_iters_16"] = it16
    print(f"[phi_c] cos={checks['phi_c']['cos_with_phi_V']:.4f} "
          f"relerr={checks['phi_c']['rel_sq_error']:.4f}", flush=True)

    # ---------------- lemma + RC4 validations per potential ----------------
    A_base = Q - Q.max(axis=1)[:, None] * 0 - Q.mean(axis=1)[:, None] * 0  # placeholder
    Ahat = Q - Q.max(axis=1)[:, None]        # advantage w.r.t. V* = max_a Q*
    V1 = {}
    for name, p in PH.items():
        Qp = Q - p[:, None]
        adv_dev = float(np.abs((Qp - Qp.max(axis=1)[:, None]) - Ahat).max())
        greedy_same = bool((Qp.argmax(axis=1) == Q.argmax(axis=1)).all())
        V1[name] = dict(advantage_max_dev=adv_dev, greedy_sets_identical=greedy_same)
        assert adv_dev < 1e-9 and greedy_same
    print(f"[lemma] max |A' - A| over potentials = "
          f"{max(v['advantage_max_dev'] for v in V1.values()):.2e}", flush=True)

    # V3: soft-value shift on the 16^3 subgrid at the measured entropy scale
    E.NGRID = 16
    Rb16, NX16 = E.build_tables()
    E.NGRID = ng0
    g16 = 2 * np.pi * np.arange(16) / 16
    G1, G2, GP = np.meshgrid(g16, g16, g16, indexing="ij")
    S16 = np.stack([G1.ravel(), G2.ravel(), GP.ravel()], 1)

    def interp_phi(p, S):
        """Evaluate a 64^3 spectral field at arbitrary angles via its DFT."""
        F = np.fft.fftn(p.reshape(NG, NG, NG)) / NG ** 3
        keep = np.abs(F) > 1e-10 * np.abs(F).max()
        ms, ns, ps = E.M3[keep], E.N3[keep], E.P3[keep]
        co = F[keep]
        ph = (np.outer(S[:, 0], ms) + np.outer(S[:, 1], ns) + np.outer(S[:, 2], ps))
        return np.real(np.exp(1j * ph) @ co)

    def soft_vi(Rt):
        V = np.zeros(Rt.shape[0])
        for _ in range(4000):
            Qx = Rt + E.GAMMA * V[NX16]
            mx = Qx.max(axis=1, keepdims=True)
            Vn = (ALPHA * np.log(np.exp((Qx - mx) / ALPHA).sum(axis=1)) + mx.ravel())
            if np.abs(Vn - V).max() < 1e-10:
                return Vn
            V = Vn
        return V
    Vb = soft_vi(Rb16)
    V3 = {}
    for name, p in PH.items():
        p16 = interp_phi(p, S16)
        Rp16 = Rb16 + E.GAMMA * p16[NX16] - p16[:, None]
        Vp = soft_vi(Rp16)
        dev = float(np.abs(Vp - (Vb - p16)).max())
        V3[name] = dict(max_dev=dev, passed=bool(dev < 1e-7))
        print(f"[V3 {name}] soft-shift dev = {dev:.2e}", flush=True)

    np.savez_compressed(os.path.join(RES, "potentials.npz"),
                        **{k: v.astype(np.float32) for k, v in PH.items()})
    out = dict(decomposition=dec, potential_checks=checks, V1_lemma=V1, V3_soft=V3,
               alpha=ALPHA, symmetry_max=sym, inaccessible_set="p != 0 (E1)",
               rand_seed=RAND_SEED)
    with open(os.path.join(RES, "part0.json"), "w") as f:
        json.dump(out, f, indent=1)
    # predicted inaccessible residual E_I(Qbar - Phi) per condition (for SP-3)
    resid = {"unshaped": dec["E_I_Qbar"]}
    for name, p in PH.items():
        resid[name] = energy((Qbar - p)[:, None], I)
    with open(os.path.join(RES, "predicted_residuals.json"), "w") as f:
        json.dump(resid, f, indent=1)
    print(f"[resid] {json.dumps({k: round(v, 6) for k, v in resid.items()})}", flush=True)
    print("[part0] done", flush=True)


if __name__ == "__main__":
    main()
