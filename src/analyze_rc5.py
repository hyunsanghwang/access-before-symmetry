#!/usr/bin/env python3
"""RC5 analysis: R5-1..R5-4 scoring, d=4 reproduction gates vs disk, ReLU
confirmatory, the ladder and access figures, Part C triptych/W2 if run."""
import os, sys, csv, json, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
RES5 = os.path.expanduser("~/Documents/rl/results_RC5")
INF = os.path.expanduser("~/Documents/inf")
C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, MUTED, SURFACE = "#1a1f29", "#7a8294", "#ffffff"
DS = [2, 3, 4, 6]


def rows(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def style(ax):
    ax.grid(color="#eef0f4"); ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=8)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ax.spines.values():
        s.set_color("#d8dce4")


def main():
    lad = rows(os.path.join(RES5, "partA_ladder.csv"))
    acc = json.load(open(os.path.join(RES5, "partB_access.json")))
    out = {}

    def floors(d, arm, act="gelu"):
        return sorted(float(r["train_mse"]) for r in lad
                      if int(r["d"]) == d and r["arm"] == arm and r["act"] == act)
    CI = {d: [l / e for l, e in zip(floors(d, "l1"), floors(d, "emb"))] for d in DS}
    cim = {d: float(np.mean(CI[d])) for d in DS}
    out["CI"] = CI; out["CI_mean"] = cim
    out["R5_1"] = dict(
        c2_harmless=cim[2] <= 1.5, c3_onset=cim[3] > 1.5, c4_anchor=cim[4] >= 4,
        c6_ge_c4_matched=sum(a >= b for a, b in zip(CI[6], CI[4])),
        mean_nondecreasing=all(cim[a] <= cim[b] + 1e-9 for a, b in zip(DS, DS[1:])))
    # d=4 reproduction gates vs disk
    prior = {}
    arms3 = rows(os.path.join(INF, "results_step3", "partA_arms.csv"))
    prior["baseline"] = sorted(float(r["train_mse"]) for r in arms3 if r["run"].startswith("A0_s"))
    prior["emb"] = sorted(float(r["train_mse"]) for r in arms3 if r["run"].startswith("A1t_s"))
    prior["l1"] = sorted(float(r["train_mse"]) for r in
                         rows(os.path.join(INF, "results_step4", "partB_projL1.csv")))
    mine = dict(baseline=floors(4, "plain"), emb=floors(4, "emb"), l1=floors(4, "l1"))
    out["repro_gates_d4"] = {
        k: dict(mine=mine[k], disk=prior[k],
                ratios=[a / b for a, b in zip(mine[k], prior[k])],
                within_2x=all(0.5 <= a / b <= 2 for a, b in zip(mine[k], prior[k])))
        for k in mine}
    # ReLU confirmatory
    rl_l1 = floors(4, "l1", "relu"); rl_emb = floors(4, "emb", "relu")
    relu_ci = [l / e for l, e in zip(rl_l1, rl_emb)]
    out["relu_confirmatory"] = dict(relu_CI4=relu_ci, gelu_CI4=CI[4][:2],
                                    direction_ok=np.mean(relu_ci) < np.mean(CI[4]))
    # R5-2
    ai = {d: float(np.mean(acc["ladder"][str(d)]["init"])) for d in DS}
    out["access_init_mean"] = ai
    out["R5_2"] = dict(
        init_monotone_dec=all(ai[a] >= ai[b] for a, b in zip(DS, DS[1:])),
        ci_monotone_in_neg_access=all(
            (ai[a] >= ai[b]) == (cim[a] <= cim[b] + 1e-9)
            for a, b in zip(DS, DS[1:])),
        K1_point=float(np.mean(acc["K1_point"])),
        RC4_point=float(np.mean(acc["RC4_point"])),
        RC4_at_or_above_d2=float(np.mean(acc["RC4_point"])) >= ai[2])

    # ---- figures ----
    fig, ax = plt.subplots(figsize=(7.0, 4.2), facecolor=SURFACE)
    for d in DS:
        for v in CI[d]:
            ax.plot(d, v, "o", ms=8, color=C1, mec=INK, mew=0.4, alpha=0.8)
    ax.plot(DS, [cim[d] for d in DS], "-", color=C1, lw=2, label="seed-mean CI(d)")
    ax.axhline(1.0, color=MUTED, lw=1, ls="--")
    ax.plot(2, 1.0, "s", ms=10, color=C3, mec=INK, label="K1 / RC4 access order (harmless)")
    ax.set_xlabel("accessibility order $d$", fontsize=9, color=MUTED)
    ax.set_ylabel("catastrophe index  floor(l1)/floor(emb)", fontsize=9, color=MUTED)
    ax.set_yscale("log")
    ax.set_title("THE LADDER: layer-1 projection damage vs accessibility order",
                 fontsize=10, color=INK)
    ax.legend(fontsize=8, frameon=False)
    style(ax)
    fig.tight_layout(); fig.savefig(os.path.join(RES5, "fig1_ladder.png"), dpi=160)
    plt.close(fig); print("[fig] fig1_ladder.png")

    fig, ax = plt.subplots(figsize=(6.6, 4.2), facecolor=SURFACE)
    xs = [ai[d] for d in DS]; ys = [cim[d] for d in DS]
    ax.plot(xs, ys, "o-", color=C1, lw=1.5, ms=8)
    for d, x, y in zip(DS, xs, ys):
        ax.annotate(f"d={d}", (x, y), textcoords="offset points", xytext=(6, 4),
                    fontsize=8, color=INK)
    ax.plot(out["R5_2"]["K1_point"], 1.0, "s", ms=9, color=C3, mec=INK, label="K1 (measured CI$\\approx$1, R2)")
    ax.plot(out["R5_2"]["RC4_point"], 0.85, "D", ms=9, color=C2, mec=INK, label="RC4 (reversal)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("init access amplitude (projected layer-1, fundamental band)",
                  fontsize=9, color=MUTED)
    ax.set_ylabel("seed-mean CI", fontsize=9, color=MUTED)
    ax.set_title("Mechanism correlate: damage vs access amplitude", fontsize=10, color=INK)
    ax.legend(fontsize=8, frameon=False)
    style(ax)
    fig.tight_layout(); fig.savefig(os.path.join(RES5, "fig2_access.png"), dpi=160)
    plt.close(fig); print("[fig] fig2_access.png")

    # ---- Part C if run ----
    if os.path.exists(os.path.join(RES5, "snaps_CS0_s0.csv")):
        def fl(run):
            return float(rows(os.path.join(RES5, f"snaps_{run}.csv"))[-1]["qmse"])
        s0 = sorted(fl(f"CS0_s{s}") for s in range(3))
        sp = sorted(fl(f"CSP_s{s}") for s in range(3))
        sl = sorted(fl(f"CSL1_s{s}") for s in range(3))
        out["R5_3"] = dict(S0=s0, SP=sp, SL1=sl,
                           ratios=[l / p for l, p in zip(sl, sp)],
                           catastrophe_4x_2of3=sum(l >= 4 * p for l, p in zip(sl, sp)) >= 2)
        fig, ax = plt.subplots(figsize=(5.6, 3.9), facecolor=SURFACE)
        for i, (lab, vals) in enumerate([("S-0", s0), ("S-P", sp), ("S-L1", sl)]):
            for v in vals:
                ax.plot(i, v, "o", ms=9, color=C1 if v <= 1e-5 else C2, mec=INK, mew=0.4)
        ax.set_yscale("log"); ax.set_xticks(range(3))
        ax.set_xticklabels(["S-0\nplain", "S-P\nemb-avg", "S-L1\nl1-avg"], fontsize=8, color=INK)
        ax.set_ylabel("floor (log)", fontsize=9, color=MUTED)
        ax.set_title("Four-goal reacher supervised triptych (K = Z/4 on $\\varphi$)",
                     fontsize=10, color=INK)
        style(ax)
        fig.tight_layout(); fig.savefig(os.path.join(RES5, "fig3_triptychC.png"), dpi=160)
        plt.close(fig); print("[fig] fig3_triptychC.png")
        # R5-4 pooled W2 (discrete variant) vs exact off
        W2, OFF = [], []
        prefs = ["CS0", "CSP", "CSL1"] + (["CA0", "CAP", "CAL1"]
                 if os.path.exists(os.path.join(RES5, "snaps_CA0_s0.csv")) else [])
        for pref in prefs:
            for s in range(3):
                for r in rows(os.path.join(RES5, f"snaps_{pref}_s{s}.csv")):
                    W2.append(float(r["W2_lie"])); OFF.append(float(r["qmse_off"]))
        x = np.array(W2); y = np.array(OFF)
        m = np.isfinite(x) & np.isfinite(y)
        rx = np.argsort(np.argsort(x[m])); ry = np.argsort(np.argsort(y[m]))
        rho = float(np.corrcoef(rx, ry)[0, 1])
        out["R5_4"] = dict(rho=rho, n=int(m.sum()), arms=prefs)
        fig, ax = plt.subplots(figsize=(5.8, 4.2), facecolor=SURFACE)
        ax.scatter(x[m], np.maximum(y[m], 1e-18), s=12, color=C1, alpha=0.6, edgecolors="none")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("W2 (discrete-generator variant)", fontsize=9, color=MUTED)
        ax.set_ylabel("exact off-error", fontsize=9, color=MUTED)
        ax.set_title(f"W2 portability, third family: $\\rho$={rho:.3f} (n={m.sum()})",
                     fontsize=10, color=INK)
        style(ax)
        fig.tight_layout(); fig.savefig(os.path.join(RES5, "fig4_w2C.png"), dpi=160)
        plt.close(fig); print("[fig] fig4_w2C.png")
    with open(os.path.join(RES5, "scores_RC5.json"), "w") as f:
        json.dump(out, f, indent=1, default=str)
    print(json.dumps(out, indent=1, default=str))
    cks = glob.glob(os.path.expanduser("~/Documents/rl/checkpoints/*.pt"))
    for p in cks:
        os.remove(p)
    print(f"[checkpoints] remaining: {len(glob.glob(os.path.expanduser('~/Documents/rl/checkpoints/*.pt')))}")


if __name__ == "__main__":
    main()
