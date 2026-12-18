#!/usr/bin/env python3
"""SB-B: the core 2x2 under a second learner (TD3).

Question: does the 2x2 -- encoding lift x critic orbit-averaging -- hold under
TD3, or is it SAC-specific? The environment is DM-C6's stylized reacher
EXACTLY: same module, same tuned actuator, same narrow starts, same 128 fixed
eval starts, same constants. Only the learner changes.

`dmc5.install()` is called at import and is NOT optional: it installs the
DM-C2-tuned actuator kp, switches on DM-C6's narrow starts, and sets
W_ALIGN. Building an EvalSet without it yields a DIFFERENT start
distribution -- verified by replaying DM-C9 actors, which reproduce DM-C9's
recorded reach/success/return exactly only after install().

Orbit averaging is critic-only. SB3's ContinuousCritic feeds BOTH twin
q_networks from a single features_extractor, so setting project=True there
applies the six 60-degree rotations identically to both, as registered; the
same is done to critic_target, and the actor's extractor is asserted to be
left alone.
"""
import os, sys, csv, json, time
import numpy as np
import torch
from stable_baselines3 import TD3
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.noise import NormalActionNoise

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dmc5
import dmc_env as V
import dmc as D

KP = dmc5.install()

RES = os.path.expanduser("~/Documents/rl/results_SBB")
os.makedirs(RES, exist_ok=True)
STEPS, SNAP = 300000, 3000
SEEDS = list(range(50, 58))
ACTOR_SEED = SEEDS[0]
ACTOR_STEPS = [60000, 120000, 180000, 240000, 300000]
GATE_SEEDS = [50, 51]
W = 0.25
ARMS = {"E1-0": ("E1", False), "E1-P": ("E1", True),
        "E6-0": ("E6", False), "E6-P": ("E6", True)}
# Declared deviation slot: SB3's TD3 default is action_noise=None. The
# protocol permits ONE declared noise-scale adjustment if the gate fails.
NOISE_SIGMA = None


def wtag(w):
    return f"w{str(w).replace('.', 'p')}"


def td3_config(model):
    return dict(learner="SB3 TD3", sb3_version=__import__("stable_baselines3").__version__,
                learning_rate=float(model.learning_rate), buffer_size=int(model.buffer_size),
                learning_starts=int(model.learning_starts), batch_size=int(model.batch_size),
                tau=float(model.tau), gamma=float(model.gamma),
                train_freq=str(model.train_freq), gradient_steps=int(model.gradient_steps),
                policy_delay=int(model.policy_delay),
                target_policy_noise=float(model.target_policy_noise),
                target_noise_clip=float(model.target_noise_clip),
                action_noise=(None if model.action_noise is None
                              else str(model.action_noise)),
                net_arch="SB3 default for TD3",
                features_extractor="dmc5.Encoder, GELU 256-256-64",
                share_features_extractor=False)


def build(enc, seed, project):
    an = None
    if NOISE_SIGMA is not None:
        an = NormalActionNoise(mean=np.zeros(3),
                               sigma=NOISE_SIGMA * np.ones(3))
    model = TD3("MlpPolicy", dmc5.ArmEnv(enc, seed=5000 + seed), seed=seed,
                gamma=V.GAMMA, device=dmc5.DEV, verbose=0, action_noise=an,
                policy_kwargs=dict(features_extractor_class=dmc5.Encoder,
                                   features_extractor_kwargs=dict(activation="gelu"),
                                   share_features_extractor=False))
    if project:
        model.policy.critic.features_extractor.project = True
        model.policy.critic_target.features_extractor.project = True
        assert model.policy.actor.features_extractor.project is False
        assert len(model.policy.critic.q_networks) == 2
    return model


def run(arm, w, seed, ev, steps=STEPS, snap=SNAP, tag="", save=True):
    enc, project = ARMS[arm]
    name = f"{tag}{arm.replace('-', '_')}_{wtag(w)}_s{seed}"
    V.W_ALIGN = float(w)                      # read at call time by V.reward
    t0 = time.time()
    model = build(enc, seed, project)
    cfg = td3_config(model)
    saves = set(ACTOR_STEPS) if (save and seed == ACTOR_SEED) else set()
    rows = []

    class Snap(BaseCallback):
        def _on_step(self):
            t = self.num_timesteps
            if t % snap == 0:
                ret, suc, reach = dmc5.evaluate(self.model, enc, ev)
                rows.append(dict(step=int(t), base_return=ret, success=suc,
                                 reach_success=reach,
                                 W1_Z6=dmc5.w1(self.model, enc)))
                if len(rows) == 1 and project:
                    assert rows[0]["W1_Z6"] < 1e-8, \
                        f"{name}: critic not invariant at first snapshot"
            if t in saves:
                torch.save({"actor": self.model.policy.actor.state_dict(),
                            "enc": enc, "project": project, "w": float(w)},
                           os.path.join(RES, f"actor_{name}_{t}.pt"))
            return True

    model.learn(total_timesteps=steps, callback=Snap(), log_interval=10000)
    if project:
        fin = float(np.mean([r["W1_Z6"] for r in rows[-5:]]))
        assert fin < 1e-8, f"{name}: final-window W1={fin:.1e}"
    with open(os.path.join(RES, f"snaps_{name}.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    L = rows[-1]
    print(f"[SBB] {name}: reach {L['reach_success']:.3f} succ {L['success']:.3f} "
          f"ret {L['base_return']:.2f} W1 {L['W1_Z6']:.1e} "
          f"({time.time()-t0:.0f}s)", flush=True)
    open(os.path.join(RES, f"DONE_{name}"), "w").write(time.strftime("%F %T"))
    json.dump(cfg, open(os.path.join(RES, "td3_config.json"), "w"), indent=1)
    return rows


def declare():
    import hashlib
    p = os.path.join(RES, "declared_SBB.json")
    if os.path.exists(p):
        return json.load(open(p))
    ev = D.EvalSet()
    blob = np.concatenate([ev.qpos.ravel(), ev.qvel.ravel(), ev.nut.ravel(),
                           ev.phi.ravel(), ev.chi.ravel()]).astype(np.float64)
    m = build("E6", 0, False)
    rec = dict(
        question="does the 2x2 hold under TD3, or is it SAC-specific?",
        environment="DM-C6's stylized reacher, unchanged (dmc_env/dmc/dmc5)",
        install=dict(kp=KP, narrow_starts=True,
                     note="dmc5.install() is required; without it the start "
                          "distribution differs"),
        eval_starts=dict(n=ev.n, seed=777,
                         md5=hashlib.md5(blob.tobytes()).hexdigest(),
                         verified="replaying results_DMC9 actors reproduces "
                                  "DM-C9's recorded reach/success/return "
                                  "exactly on these starts"),
        env_constants=dict(NSYM=V.NSYM, D_TOL=V.D_TOL,
                           ANG_TOL_deg=float(np.rad2deg(V.ANG_TOL)),
                           EP_LEN=V.EP_LEN, SIGMA=V.SIGMA, KAPPA=V.KAPPA,
                           ACT_COST=V.ACT_COST, BLIND_BOUND=V.BLIND_BOUND),
        td3=td3_config(m),
        orbit_averaging="critic-only; one features_extractor feeds both twin "
                        "q_networks, so the six 60-deg rotations apply "
                        "identically to both; critic_target likewise; actor "
                        "asserted untouched",
        budget=STEPS, snapshot_every=SNAP, seeds=SEEDS, w=W,
        gate=dict(arm="E1-0", w=0.0, seeds=GATE_SEEDS, steps=STEPS,
                  bar="reach >= 0.80 in BOTH seeds",
                  on_fail="halt; at most ONE declared noise-scale adjustment"),
        registered=dict(
            L1="interaction (E6P-E1P)-(E60-E10) on success positive, CI "
               "excluding 0",
            L2="E6-P success >= 0.70, and E6-P-E6-0 positive with CI "
               "excluding 0",
            L3="averaged arms' final W1 < 1e-8; unconstrained arms' > 0.1",
            L4="E6-P reach >= 0.80",
            floor_rule="no success comparison unless both arms' reach >= 0.30"),
        bootstrap=dict(resamples=10000, unit="seed", interval="percentile"),
        final_value="mean of the last five snapshots",
        actor_policy="first seed per cell (50) at 5 evenly spaced steps "
                     "(declared exception); critic checkpoints 0")
    json.dump(rec, open(p, "w"), indent=1)
    return rec


def main():
    declare()
    a = sys.argv[1:]
    if a[0] == "listspecs":
        print(" ".join(f"{arm}:{W}:{s}" for s in SEEDS for arm in ARMS)); return
    if a[0] == "gate":
        global NOISE_SIGMA
        rest = a[1:]
        if rest and rest[0] == "--noise":
            NOISE_SIGMA = float(rest[1]); rest = rest[2:]
        ntag = "dflt" if NOISE_SIGMA is None else \
            "n" + str(NOISE_SIGMA).replace(".", "p")
        gtag = f"gate_{ntag}_"
        ev = D.EvalSet()
        out = {}
        for sd in (int(x) for x in rest) if rest else GATE_SEEDS:
            rows = run("E1-0", 0.0, sd, ev, tag=gtag, save=False)
            rc = np.array([r["reach_success"] for r in rows])
            out[f"seed{sd}"] = dict(
                final_reach=float(rc[-5:].mean()), max_reach=float(rc.max()),
                final_success=float(np.mean([r["success"] for r in rows[-5:]])),
                last10_minus_prev10=float(rc[-10:].mean() - rc[-20:-10].mean()))
        out["passed"] = bool(all(v["final_reach"] >= 0.80 for v in out.values()
                                 if isinstance(v, dict)))
        out["noise_sigma"] = NOISE_SIGMA
        tag = "_".join(k[4:] for k in out if k.startswith("seed"))
        json.dump(out, open(os.path.join(RES, f"{gtag}{tag}.json"), "w"), indent=1)
        print(json.dumps(out, indent=1), flush=True)
        return
    ev = D.EvalSet()
    for spec in a:
        arm, w, seed = spec.split(":")
        run(arm, float(w), int(seed), ev)
    print(f"[done] {a}", flush=True)


if __name__ == "__main__":
    main()
