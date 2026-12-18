#!/usr/bin/env python3
"""SP1 analysis: SP-1..SP-6 scoring, the split figure, the criterion-ordering
figure, SAC returns, W2 scatter."""
import os, csv, json, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = os.path.expanduser("~/Documents/rl/results_SP1")
RC5 = os.path.expanduser("~/Documents/rl/results_RC5")
RC6 = os.path.expanduser("~/Documents/rl/results_RC6")
C1, C2, C3, C4, C5 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
INK, MUTED, SURF = "#1a1f29", "#7a8294", "#ffffff"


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


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


P0 = json.load(open(os.path.join(RES, "part0.json")))
PRED = json.load(open(os.path.join(RES, "predicted_residuals.json")))
EIQbar = P0["decomposition"]["E_I_Qbar"]
EIQhat = P0["decomposition"]["E_I_Qhat"]
A = {r["run"]: r for r in rows(os.path.join(RES, "partA.csv"))}


def grab(enc, cond, arm, field):
    return [float(A[f"{enc}_{cond}_{arm}_s{s}"][field]) for s in range(3)]


out = dict(E_I_Qbar=EIQbar, E_I_Qhat=EIQhat, f_V=P0["decomposition"]["f_V"],
           predicted_residuals=PRED)

# reproduction gates vs RC5 / RC6
rc5f = {"S0": [0.019543, 0.026193, 0.083423], "SP": [0.131256, 0.131305, 0.131377],
        "SL1": [0.131277, 0.131289, 0.131301]}
gates = {}
for arm in ["S0", "SP", "SL1"]:
    mine = sorted(grab("E1", "unshaped", arm, "floor"))
    gates[arm] = dict(mine=mine, disk=rc5f[arm],
                      ratios=[a / b for a, b in zip(mine, sorted(rc5f[arm]))])
    gates[arm]["within_2x"] = all(0.5 <= r <= 2 for r in gates[arm]["ratios"])
e4 = sorted(grab("E4", "unshaped", "SP", "floor"))
rc6e4 = sorted(float(r["floor"]) for r in rows(os.path.join(RC6, "fitted_fractions.csv"))
               if r["enc"] == "E4" and r["arm"] == "SP")
gates["E4_SP"] = dict(mine=e4, disk=rc6e4,
                      ratios=[a / b for a, b in zip(e4, rc6e4)],
                      within_2x=all(0.5 <= a / b <= 2 for a, b in zip(e4, rc6e4)))
out["repro_gates"] = gates

# SP-1
sp1 = {}
for arm in ["SP", "SL1"]:
    un = sorted(grab("E1", "unshaped", arm, "floor"))
    sh = sorted(grab("E1", "phi_V", arm, "floor"))
    red = [u - s for u, s in zip(un, sh)]
    sp1[arm] = dict(unshaped=un, phi_V=sh, reduction=red,
                    frac_of_EIQbar=[r / EIQbar for r in red],
                    n_ge_80pct=sum(r >= 0.8 * EIQbar for r in red))
out["SP_1"] = dict(**sp1, passed=all(sp1[a]["n_ge_80pct"] >= 2 for a in ["SP", "SL1"]))

# SP-5 (gates SP-2)
e4reach = grab("E4", "unshaped", "SP", "greedy_reach")
out["SP_5"] = dict(E4_P_reach=e4reach, n_ge_0_9=sum(v >= 0.9 for v in e4reach),
                   passed=sum(v >= 0.9 for v in e4reach) >= 2)

# SP-2
unre = grab("E1", "unshaped", "SP", "greedy_reach")
gap = float(np.mean(e4reach) - np.mean(unre))
sp2 = {}
for arm in ["SP", "SL1"]:
    fit = grab("E1", "phi_V", arm, "fitted_I_hat")
    rch = grab("E1", "phi_V", arm, "greedy_reach")
    base = np.mean(grab("E1", "unshaped", arm, "greedy_reach"))
    closed = [(r - base) / gap for r in rch] if abs(gap) > 1e-9 else [np.nan] * 3
    sp2[arm] = dict(fitted_I_hat=fit, n_fit_le_0_10=sum(v <= 0.10 for v in fit),
                    reach=rch, reach_unshaped_mean=float(base),
                    frac_gap_closed=closed, n_closed_lt_25pct=sum(c < 0.25 for c in closed),
                    n_closed_ge_50pct=sum(c >= 0.50 for c in closed))
out["SP_2"] = dict(**sp2, gap_E4P_minus_E1P=gap,
                   law_holds=all(sp2[a]["n_fit_le_0_10"] >= 2 and
                                 sp2[a]["n_closed_lt_25pct"] >= 2 for a in ["SP", "SL1"]),
                   law_insufficient=any(sp2[a]["n_closed_ge_50pct"] >= 2
                                        for a in ["SP", "SL1"]))

# SP-3
conds = ["phi_neg", "phi_rand", "unshaped", "phi_c", "phi_V"]
means = {c: float(np.mean(grab("E1", c, "SP", "floor"))) for c in conds}
resid = {c: PRED[c] for c in conds}
order_ok = (means["phi_neg"] > means["phi_rand"] > means["unshaped"] >
            means["phi_c"] >= means["phi_V"] - 1e-12)
out["SP_3"] = dict(floor_means=means, predicted_residual=resid,
                   spearman=spearman([resid[c] for c in conds],
                                     [means[c] for c in conds]),
                   predicted_order_holds=bool(order_ok))

# SP-4
redV = np.mean(grab("E1", "unshaped", "SP", "floor")) - np.mean(grab("E1", "phi_V", "SP", "floor"))
redC = np.mean(grab("E1", "unshaped", "SP", "floor")) - np.mean(grab("E1", "phi_c", "SP", "floor"))
out["SP_4"] = dict(reduction_phi_V=float(redV), reduction_phi_c=float(redC),
                   ratio=float(redC / redV) if redV else None,
                   passed=bool(redC >= 0.5 * redV))

# SP-6 (SAC)
if os.path.exists(os.path.join(RES, "snaps_B_E1_P_phic_s0.csv")):
    def ret(pref):
        return [float(rows(os.path.join(RES, f"snaps_{pref}_s{s}.csv"))[-1]["base_return"])
                for s in range(3)]
    r0, rp, rc = ret("B_E1_0"), ret("B_E1_P"), ret("B_E1_P_phic")
    gap_b = float(np.mean(r0) - np.mean(rp))
    delta = float(np.mean(rc) - np.mean(rp))
    noise = float(np.std(r0 + rp))
    out["SP_6"] = dict(E1_0=r0, E1_P=rp, E1_P_phic=rc, gap_to_E1_0=gap_b,
                       delta_phic_vs_unshaped=delta, seed_noise=noise,
                       frac_of_gap=(delta / gap_b) if abs(gap_b) > 1e-9 else None,
                       law_holds=bool(abs(delta) < noise or
                                      (abs(gap_b) > 1e-9 and delta / gap_b < 0.25)))
    W2, OFF = [], []
    for pref in ["B_E1_0", "B_E1_P", "B_E1_P_phic"]:
        for s in range(3):
            for r in rows(os.path.join(RES, f"snaps_{pref}_s{s}.csv")):
                W2.append(float(r["W2_lie"])); OFF.append(float(r["qmse_off"]))
    out["W2_rho_SAC"] = spearman(W2, OFF)
else:
    out["SP_6"] = "SAC arms not present"
    W2 = OFF = []

json.dump(out, open(os.path.join(RES, "scores_SP1.json"), "w"), indent=1, default=str)

# ---------------- figures ----------------
# (1) THE SPLIT: floor vs reach, constrained arms, all conditions
fig, ax = plt.subplots(figsize=(7.4, 4.6), facecolor=SURF)
marks = {"SP": "o", "SL1": "^"}
cols = {"unshaped": C1, "phi_V": C3, "phi_c": C4, "phi_neg": C2, "phi_rand": C5}
for cond, col in cols.items():
    for arm in ["SP", "SL1"]:
        key = f"E1_{cond}_{arm}_s0"
        if key not in A:
            continue
        f = grab("E1", cond, arm, "floor"); r = grab("E1", cond, arm, "greedy_reach")
        ax.scatter(f, r, s=70, marker=marks[arm], color=col, edgecolors=INK,
                   linewidths=0.4, alpha=0.85,
                   label=f"{cond} / {arm}" if arm == "SP" else None)
ax.scatter(grab("E4", "unshaped", "SP", "floor"), e4reach, s=120, marker="*",
           color="#111111", edgecolors=INK, label="E4 S-P (access restored)")
ax.set_xscale("log")
ax.set_xlabel("value floor vs the shaped target (log)", fontsize=9, color=MUTED)
ax.set_ylabel("greedy reach rate (policy)", fontsize=9, color=MUTED)
ax.set_title("THE SPLIT: shaping moves the value floor, not the policy\n"
             "(circles = embedding averaging, triangles = layer-1)",
             fontsize=10, color=INK)
ax.legend(fontsize=7.5, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
style(ax); fig.tight_layout()
fig.savefig(os.path.join(RES, "fig1_split.png"), dpi=160); plt.close(fig)

# (2) S-P floor vs predicted residual
fig, ax = plt.subplots(figsize=(6.4, 4.2), facecolor=SURF)
for c in conds:
    for v in grab("E1", c, "SP", "floor"):
        ax.plot(max(resid[c], 1e-4), v, "o", ms=8, color=cols[c], mec=INK, mew=0.4)
    ax.plot([], [], "o", color=cols[c], label=c)
ax.set_xscale("log")
ax.set_xlabel("predicted inaccessible residual $E_I(\\bar Q-\\Phi)$ (log; $\\Phi_V$ at 0 shown at 1e-4)",
              fontsize=8.5, color=MUTED)
ax.set_ylabel("S-P value floor", fontsize=9, color=MUTED)
ax.set_title(f"The criterion orders the floors (Spearman {out['SP_3']['spearman']:.2f})",
             fontsize=10, color=INK)
ax.legend(fontsize=8, frameon=False)
style(ax); fig.tight_layout()
fig.savefig(os.path.join(RES, "fig2_criterion.png"), dpi=160); plt.close(fig)

# (3) SAC returns
if isinstance(out["SP_6"], dict):
    fig, ax = plt.subplots(figsize=(5.8, 4.0), facecolor=SURF)
    for i, (lab, vals) in enumerate([("E1-0\nplain", out["SP_6"]["E1_0"]),
                                     ("E1-P\nunshaped", out["SP_6"]["E1_P"]),
                                     ("E1-P\n$\\Phi_c$-shaped", out["SP_6"]["E1_P_phic"])]):
        for v in vals:
            ax.plot(i, v, "o", ms=9, color=[C1, C2, C3][i], mec=INK, mew=0.4)
    ax.set_xticks(range(3)); ax.set_xticklabels(["E1-0\nplain", "E1-P\nunshaped",
                                                 "E1-P\n$\\Phi_c$-shaped"],
                                                fontsize=8, color=INK)
    ax.set_ylabel("base return (unshaped reward)", fontsize=9, color=MUTED)
    ax.set_title("SP-6: practical shaping under SAC", fontsize=10, color=INK)
    style(ax); fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig3_sac_returns.png"), dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.8, 4.2), facecolor=SURF)
    ax.scatter(W2, np.maximum(OFF, 1e-18), s=10, color=C1, alpha=0.5, edgecolors="none")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("W2 (discrete-generator variant)", fontsize=9, color=MUTED)
    ax.set_ylabel("exact off-$K^\\perp$ error", fontsize=9, color=MUTED)
    ax.set_title(f"W2 vs exact, SP1 SAC arms ($\\rho$={out['W2_rho_SAC']:.3f})",
                 fontsize=10, color=INK)
    style(ax); fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig4_w2.png"), dpi=160); plt.close(fig)

print(json.dumps({k: out[k] for k in
                  ["repro_gates", "SP_1", "SP_2", "SP_3", "SP_4", "SP_5", "SP_6"]
                  if k in out}, indent=1, default=str))
cks = glob.glob(os.path.expanduser("~/Documents/rl/checkpoints/*.pt"))
for p in cks:
    os.remove(p)
print(f"[checkpoints] {len(glob.glob(os.path.expanduser('~/Documents/rl/checkpoints/*.pt')))}")
