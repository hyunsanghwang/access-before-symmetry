#!/usr/bin/env python3
"""SB-D: the 2x2 under TD3 at its competent horizon. Final attempt, hard stop.

SB-B showed TD3 reaches 0.992/0.969 on this task and then decays, failing a
300k gate on the decay rather than on capability. SB-D asks the registered
question at a budget where TD3 is still competent.

Everything is SB-B's: this module IMPORTS sbb and overrides only the budget,
seeds and output directory, so the environment, eval starts, extractor,
twin-critic orbit averaging and run loop are literally the same code.
TD3 config is SB3 defaults + NormalActionNoise(sigma=0.1) -- SB-B's spent
adjustment, carried here as declared config with no further changes.

BUDGET B, computed from results_SBB/ before anything ran. The rule: the
largest budget at which BOTH SB-B noise-run seeds' reach trajectories sit
>= 0.80 over the final-five-snapshot window ending at B.
  * every one of the five snapshots >= 0.80 in both seeds -> B = 132,000
  * the five-snapshot MEAN >= 0.80 in both seeds          -> B = 138,000
"Sit >= 0.80 over the window" is read as the whole window clearing the bar,
which is also the conservative choice, so B = 132,000. Both figures are
recorded in declared_SBD.json.

B was selected from SB-B's curves. That is a DESIGN CHOICE for SB-D and is
not a rescoring of SB-B: SB-B's gate was registered at 300k, it failed at
300k, and that verdict stands unchanged.
"""
import os, sys, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sbb                      # calls dmc5.install() at import
import dmc_env as V
import dmc as D

B = 132000
SNAP = 3000                     # SB-B's cadence, so curves stay comparable
ACTOR_STEPS = [26400, 52800, 79200, 105600, 132000]   # 5 evenly spaced over B
GATE_SEEDS = [90, 91]
GRID_SEEDS = list(range(50, 58))
W = 0.25

RES = os.path.expanduser("~/Documents/rl/results_SBD")
os.makedirs(RES, exist_ok=True)

# --- override SB-B's module state; sbb.run/build read these at call time ---
sbb.RES = RES
sbb.STEPS = B
sbb.SNAP = SNAP
sbb.ACTOR_STEPS = ACTOR_STEPS
sbb.ACTOR_SEED = GRID_SEEDS[0]        # first seed per cell = 50
sbb.NOISE_SIGMA = 0.1                 # carried from SB-B, declared, fixed
sbb.SEEDS = GRID_SEEDS


def budget_arithmetic():
    """Recompute B from SB-B's gate CSVs so the number is never hand-copied."""
    import csv
    cur = {}
    for sd in (50, 51):
        r = list(csv.DictReader(open(os.path.expanduser(
            f"~/Documents/rl/results_SBB/snaps_gate_n0p1_E1_0_w0p0_s{sd}.csv"))))
        cur[sd] = (np.array([int(x["step"]) for x in r]),
                   np.array([float(x["reach_success"]) for x in r]))
    st = cur[50][0]
    all5, mean5 = [], []
    for i in range(4, len(st)):
        a, b = cur[50][1][i-4:i+1], cur[51][1][i-4:i+1]
        if a.min() >= 0.80 and b.min() >= 0.80:
            all5.append(int(st[i]))
        if a.mean() >= 0.80 and b.mean() >= 0.80:
            mean5.append(int(st[i]))
    return dict(rule="largest B with both SB-B noise seeds' reach >= 0.80 over "
                     "the final-five-snapshot window ending at B",
                largest_B_all_five_ge_080=max(all5),
                largest_B_mean_of_five_ge_080=max(mean5),
                chosen=max(all5),
                chosen_reading="every snapshot in the window clears the bar "
                               "(the literal and conservative reading)",
                source="results_SBB/snaps_gate_n0p1_E1_0_w0p0_s{50,51}.csv",
                not_a_rescoring="SB-B's gate was registered and scored at 300k "
                                "and failed there; that verdict is unchanged")


def declare():
    import hashlib
    p = os.path.join(RES, "declared_SBD.json")
    if os.path.exists(p):
        return json.load(open(p))
    ev = D.EvalSet()
    blob = np.concatenate([ev.qpos.ravel(), ev.qvel.ravel(), ev.nut.ravel(),
                           ev.phi.ravel(), ev.chi.ravel()]).astype(np.float64)
    md5 = hashlib.md5(blob.tobytes()).hexdigest()
    m = sbb.build("E6", 0, False)
    rec = dict(
        question="does the 2x2 hold under TD3 at a budget where TD3 is "
                 "still competent?",
        inherits="SB-B exactly (module imported, not copied); only budget, "
                 "seeds and output dir differ",
        budget=budget_arithmetic(), B=B, snapshot_every=SNAP,
        actor_steps=ACTOR_STEPS,
        eval_starts=dict(n=ev.n, seed=777, md5=md5,
                         expected="da0dc74932a2dbc3a3599bf1af6c3f47"),
        td3=sbb.td3_config(m),
        noise=dict(sigma=0.1, provenance="SB-B's spent adjustment, carried as "
                                         "declared config; no further changes"),
        gate=dict(arm="E1-0", w=0.0, seeds=GATE_SEEDS, budget=B,
                  bar="final reach >= 0.80 in BOTH seeds AND last-ten minus "
                      "previous-ten gain > -0.02 in both",
                  adjustments_permitted=0,
                  on_fail="halt; the learner question closes unanswered after "
                          "three learners"),
        grid=dict(arms=list(sbb.ARMS), w=W, seeds=GRID_SEEDS, n_runs=32),
        registered=dict(
            M1="interaction (E6P-E1P)-(E60-E10) on success positive, CI "
               "excluding 0",
            M2="E6-P success >= 0.50 (lower than SAC's 0.70 because the "
               "horizon is roughly half; declared as such) and E6-P-E6-0 "
               "positive with CI excluding 0",
            M3="averaged arms' final W1 < 1e-8; unconstrained arms' > 0.1",
            M4="reach-floor rule for all success comparisons (both arms "
               ">= 0.30)"),
        bootstrap=dict(resamples=10000, unit="seed", interval="percentile"),
        final_value="mean of the last five snapshots AT B",
        actor_policy="first seed per cell (50) at 5 evenly spaced steps "
                     "(declared exception); critic checkpoints 0",
        hard_stop="final attempt on the learner question, either way")
    json.dump(rec, open(p, "w"), indent=1)
    return rec


def main():
    declare()
    a = sys.argv[1:]
    if a[0] == "listspecs":
        print(" ".join(f"{arm}:{W}:{s}" for s in GRID_SEEDS for arm in sbb.ARMS))
        return
    if a[0] == "gate":
        ev = D.EvalSet()
        out = {}
        for sd in (int(x) for x in a[1:]) if len(a) > 1 else GATE_SEEDS:
            rows = sbb.run("E1-0", 0.0, sd, ev, steps=B, snap=SNAP,
                           tag="gate_", save=False)
            rc = np.array([r["reach_success"] for r in rows])
            gain = float(rc[-10:].mean() - rc[-20:-10].mean())
            out[f"seed{sd}"] = dict(
                final_reach=float(rc[-5:].mean()), max_reach=float(rc.max()),
                final_success=float(np.mean([r["success"] for r in rows[-5:]])),
                last10_minus_prev10=gain,
                reach_clause=bool(rc[-5:].mean() >= 0.80),
                retention_clause=bool(gain > -0.02))
        out["passed"] = bool(all(v["reach_clause"] and v["retention_clause"]
                                 for v in out.values() if isinstance(v, dict)))
        out["B"] = B
        tag = "_".join(k[4:] for k in out if k.startswith("seed"))
        json.dump(out, open(os.path.join(RES, f"gate_{tag}.json"), "w"), indent=1)
        print(json.dumps(out, indent=1), flush=True)
        return
    ev = D.EvalSet()
    for spec in a:
        arm, w, seed = spec.split(":")
        sbb.run(arm, float(w), int(seed), ev, steps=B, snap=SNAP)
    print(f"[done] {a}", flush=True)


if __name__ == "__main__":
    main()
