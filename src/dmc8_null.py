#!/usr/bin/env python3
"""Are DM-C8's spreads and orbit variances above sampling noise?

Each 5-degree bin holds only 29 starts, so even a perfectly yaw-uniform policy
produces a non-zero spread and a non-zero orbit variance. This compares every
measured statistic against the null in which success is Bernoulli(p) with p the
arm's own overall rate and no dependence on yaw at all, by simulation.

It also computes a better-powered version: six 60-degree sectors with ~341
starts each.
"""
import os, json
import numpy as np

RES = os.path.expanduser("~/Documents/rl/results_DMC8")
S = json.load(open(os.path.join(RES, "scores_DMC8.json")))
N, NSIM = S["n_starts"], 20000
rng = np.random.default_rng(20261019)
# 2048 is not divisible by 72 or by 6, so bins hold 28 or 29 starts and sectors
# 341 or 342. Build the actual assignments rather than reshaping.
deg = (np.arange(N) * 360.0 / N)
b_idx = np.minimum((deg / 5.0).astype(int), 71)
s_idx = np.minimum((deg / 60.0).astype(int), 5)
m_idx = np.minimum(((deg % 60.0) / 2.0).astype(int), 29)      # mod-60, 2-deg bins
B = np.zeros((72, N)); B[b_idx, np.arange(N)] = 1.0; B /= B.sum(1, keepdims=True)
M = np.zeros((30, N)); M[m_idx, np.arange(N)] = 1.0; M /= M.sum(1, keepdims=True)
C = np.zeros((6, N)); C[s_idx, np.arange(N)] = 1.0; C /= C.sum(1, keepdims=True)
out = {}
for arm, a in S["arms"].items():
    p = a["success"]
    # --- null simulation: 2048 Bernoulli(p) draws laid on the same yaw grid ---
    draws = (rng.random((NSIM, N)) < p).astype(np.float32)
    b5 = draws @ B.T                                            # (NSIM, 72)
    spread = b5.max(1) - b5.min(1)
    ovar = b5.reshape(NSIM, 6, 12).var(1).mean(1)
    sect = draws @ C.T                                          # (NSIM, 6)
    svar = sect.var(1)
    m2 = draws @ M.T                                            # (NSIM, 30)
    mspread = m2.max(1) - m2.min(1)
    # --- the measured sector statistic, same definition ---
    obs = np.array(a["phi5_success"], dtype=float)
    obs_sect = obs.reshape(6, 12).mean(1)
    out[arm] = dict(
        success=p,
        phi5_spread=dict(observed=a["phi5_spread"],
                         null_mean=float(spread.mean()),
                         null_p95=float(np.percentile(spread, 95)),
                         above_null=bool(a["phi5_spread"] > np.percentile(spread, 95))),
        orbit_variance=dict(observed=a["orbit_variance"],
                            null_mean=float(ovar.mean()),
                            null_p95=float(np.percentile(ovar, 95)),
                            above_null=bool(a["orbit_variance"] > np.percentile(ovar, 95))),
        sector6=dict(means=[float(x) for x in obs_sect],
                     spread=float(obs_sect.max() - obs_sect.min()),
                     variance=float(obs_sect.var()),
                     null_mean=float(svar.mean()),
                     null_p95=float(np.percentile(svar, 95)),
                     above_null=bool(obs_sect.var() > np.percentile(svar, 95)),
                     n_per_sector=[int(x) for x in np.bincount(s_idx)]),
        mod60_2deg=dict(observed_spread=a["mod60_spread"],
                        null_mean=float(mspread.mean()),
                        null_p95=float(np.percentile(mspread, 95)),
                        above_null=bool(a["mod60_spread"] > np.percentile(mspread, 95)),
                        n_per_bin=[int(x) for x in np.bincount(m_idx)][:1]))
json.dump(dict(nsim=NSIM, note="null = yaw-independent Bernoulli(p), p the arm's "
                               "own overall success rate", arms=out),
          open(os.path.join(RES, "null_check.json"), "w"), indent=1)

print(f"{'arm':6} {'succ':>6} | {'spread(5deg)':>22} | {'orbit var':>24} | {'6-sector var':>24}")
for arm, o in out.items():
    s, v, c = o["phi5_spread"], o["orbit_variance"], o["sector6"]
    print(f"{arm:6} {o['success']:6.3f} | "
          f"{s['observed']:.3f} vs null {s['null_mean']:.3f} (p95 {s['null_p95']:.3f}) "
          f"{'ABOVE' if s['above_null'] else 'within':>6} | "
          f"{v['observed']:.5f} vs {v['null_mean']:.5f} (p95 {v['null_p95']:.5f}) "
          f"{'ABOVE' if v['above_null'] else 'within':>6} | "
          f"{c['variance']:.5f} vs {c['null_mean']:.5f} (p95 {c['null_p95']:.5f}) "
          f"{'ABOVE' if c['above_null'] else 'within':>6}")
print("\nmod-60 structure (2-degree bins, ~68 starts each):")
for arm, o in out.items():
    m = o["mod60_2deg"]
    print(f"  {arm:6} spread {m['observed_spread']:.3f} vs null {m['null_mean']:.3f} "
          f"(p95 {m['null_p95']:.3f}) {'ABOVE' if m['above_null'] else 'within'}")
print("\nsix 60-degree sector success rates (~341 starts each):")
for arm, o in out.items():
    print(f"  {arm:6} {[round(x,3) for x in o['sector6']['means']]}  spread {o['sector6']['spread']:.3f}")
