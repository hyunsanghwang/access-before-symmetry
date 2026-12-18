#!/usr/bin/env python3
"""SB-C: the 2x2 under PPO -- the third learner.

Same question as SB-B: is the result SAC-specific? Environment is DM-C6's
stylized reacher exactly. `dmc5.install()` is mandatory (SB-B section 1): it
installs the DM-C2-tuned actuator and DM-C6's narrow starts, and without it
the eval starts are a different distribution.

PPO has V(s), not Q(s,a), so orbit averaging is VALUE-FUNCTION-only: the
value extractor averages features over the six rotations of the
(cos phi, sin phi) slots, exactly as DM-C6's Encoder does, and the policy
extractor is asserted untouched. SB3's ActorCriticPolicy with
share_features_extractor=False gives distinct pi_features_extractor and
vf_features_extractor, so project=True on the latter alone is the whole
intervention.

W1 here is the orbit variance of V(s), not of min(Q1,Q2): same 512 sampled
states and same six rotations as dmc5.w1, with the action draw dropped since
V takes no action. The state sampling is therefore identical.

BUDGET ARITHMETIC, declared. PPO counts env steps across its vectorized
envs. This runs n_envs=1, so total_timesteps=300,000 IS 300,000 single-env
steps -- directly comparable to DM-C9's SAC and SB-B's TD3 budgets. With
n_steps=2048 that is 146 rollouts and, at n_epochs=10 and batch_size=64,
146 * 10 * ceil(2048/64) = 46,720 gradient steps.

DEVICE, declared. SB3 warns that MlpPolicy PPO belongs on CPU, and this box's
single GPU is busy with DM-C10, so SB-C runs on CPU while DM-C9 and SB-B ran
on CUDA. Device affects wall-clock and floating-point detail, not the
cross-learner comparison, which is over seed means.
"""
import os, sys, csv, json, time
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dmc5
import dmc_env as V
import dmc as D

KP = dmc5.install()
DEV = "cpu"
G = dmc5.G

RES = os.path.expanduser("~/Documents/rl/results_SBC")
os.makedirs(RES, exist_ok=True)
STEPS, SNAP = 300000, 3000
SEEDS = list(range(50, 58))
ACTOR_SEED = SEEDS[0]
ACTOR_STEPS = [60000, 120000, 180000, 240000, 300000]
GATE_SEEDS = [50, 51]
W = 0.25
ARMS = {"E1-0": ("E1", False), "E1-P": ("E1", True),
        "E6-0": ("E6", False), "E6-P": ("E6", True)}
# Declared adjustment slot: entropy coefficient OR learning rate, one, once.
ENT_COEF = None          # None -> SB3 default
LEARNING_RATE = None     # None -> SB3 default


def wtag(w):
    return f"w{str(w).replace('.', 'p')}"


def w1_v(model, enc, n=512, seed=123):
    """Orbit variance of V(s) under Z/6, on dmc5.w1's state sample."""
    rng = np.random.default_rng(seed)
    s = np.zeros((n, 11), np.float32)
    s[:, :3] = rng.uniform(-2.5, 2.5, (n, 3))
    s[:, 3:6] = rng.uniform(-2, 2, (n, 3))
    rr = rng.uniform(V.R_IN, V.R_OUT, n); th = rng.uniform(-np.pi, np.pi, n)
    s[:, 6] = rr * np.cos(th); s[:, 7] = rr * np.sin(th)
    s[:, 8] = rng.uniform(-np.pi, np.pi, n)
    vs = []
    with torch.no_grad():
        for j in range(V.NSYM):
            sj = s.copy(); sj[:, 8] += j * G
            o = torch.from_numpy(V.obs(sj, enc)).to(DEV)
            vs.append(model.policy.predict_values(o).cpu().numpy().ravel())
    return float(np.stack(vs).var(0).mean())


def ppo_config(model):
    import stable_baselines3 as sb3
    return dict(learner="SB3 PPO", sb3_version=sb3.__version__, device=DEV,
                n_envs=int(model.n_envs), n_steps=int(model.n_steps),
                batch_size=int(model.batch_size), n_epochs=int(model.n_epochs),
                learning_rate=(LEARNING_RATE if LEARNING_RATE is not None
                               else "SB3 default 3e-4"),
                ent_coef=(ENT_COEF if ENT_COEF is not None
                          else f"SB3 default {model.ent_coef}"),
                gamma=float(model.gamma), gae_lambda=float(model.gae_lambda),
                clip_range="SB3 default 0.2", vf_coef=float(model.vf_coef),
                max_grad_norm=float(model.max_grad_norm),
                total_timesteps=STEPS,
                budget_note=f"n_envs=1 so total_timesteps == {STEPS} "
                            f"single-env steps; {STEPS//model.n_steps} rollouts; "
                            f"{STEPS//model.n_steps * model.n_epochs * -(-model.n_steps//model.batch_size)}"
                            f" gradient steps",
                features_extractor="dmc5.Encoder, GELU 256-256-64",
                share_features_extractor=False,
                orbit_averaging="value-function only (vf_features_extractor)")


def build(enc, seed, project):
    kw = {}
    if ENT_COEF is not None:
        kw["ent_coef"] = ENT_COEF
    if LEARNING_RATE is not None:
        kw["learning_rate"] = LEARNING_RATE
    model = PPO("MlpPolicy", dmc5.ArmEnv(enc, seed=5000 + seed), seed=seed,
                gamma=V.GAMMA, device=DEV, verbose=0,
                policy_kwargs=dict(features_extractor_class=dmc5.Encoder,
                                   features_extractor_kwargs=dict(activation="gelu"),
                                   share_features_extractor=False), **kw)
    if project:
        model.policy.vf_features_extractor.project = True
        assert model.policy.pi_features_extractor.project is False
        assert model.policy.vf_features_extractor is not \
            model.policy.pi_features_extractor
    return model


def run(arm, w, seed, ev, steps=STEPS, snap=SNAP, tag="", save=True):
    enc, project = ARMS[arm]
    name = f"{tag}{arm.replace('-', '_')}_{wtag(w)}_s{seed}"
    V.W_ALIGN = float(w)
    t0 = time.time()
    model = build(enc, seed, project)
    cfg = ppo_config(model)
    saves = set(ACTOR_STEPS) if (save and seed == ACTOR_SEED) else set()
    rows = []

    class Snap(BaseCallback):
        def _on_step(self):
            t = self.num_timesteps
            if t % snap == 0:
                ret, suc, reach = dmc5.evaluate(self.model, enc, ev)
                rows.append(dict(step=int(t), base_return=ret, success=suc,
                                 reach_success=reach, W1_Z6=w1_v(self.model, enc)))
                if len(rows) == 1 and project:
                    assert rows[0]["W1_Z6"] < 1e-8, \
                        f"{name}: value fn not invariant at first snapshot"
            if t in saves:
                torch.save({"policy": self.model.policy.state_dict(),
                            "enc": enc, "project": project, "w": float(w)},
                           os.path.join(RES, f"actor_{name}_{t}.pt"))
            return True

    model.learn(total_timesteps=steps, callback=Snap())
    if project:
        fin = float(np.mean([r["W1_Z6"] for r in rows[-5:]]))
        assert fin < 1e-8, f"{name}: final-window W1={fin:.1e}"
    with open(os.path.join(RES, f"snaps_{name}.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    L = rows[-1]
    print(f"[SBC] {name}: reach {L['reach_success']:.3f} succ {L['success']:.3f} "
          f"ret {L['base_return']:.2f} W1 {L['W1_Z6']:.1e} "
          f"({time.time()-t0:.0f}s)", flush=True)
    open(os.path.join(RES, f"DONE_{name}"), "w").write(time.strftime("%F %T"))
    json.dump(cfg, open(os.path.join(RES, "ppo_config.json"), "w"), indent=1)
    return rows


def smoke(steps=6000, snap=2000):
    """Required before anything else: averaged vs unaveraged W1 separation."""
    ev = D.EvalSet()
    out = {}
    for arm in ("E6-P", "E6-0"):
        rows = run(arm, 0.25, 99, ev, steps=steps, snap=snap,
                   tag="smoke_", save=False)
        out[arm] = [r["W1_Z6"] for r in rows]
    out["separated"] = bool(max(out["E6-P"]) < 1e-8 and min(out["E6-0"]) > 1e-8)
    json.dump(out, open(os.path.join(RES, "smoke_W1.json"), "w"), indent=1)
    print(json.dumps(out, indent=1), flush=True)
    return out


def main():
    a = sys.argv[1:]
    if a[0] == "listspecs":
        print(" ".join(f"{arm}:{W}:{s}" for s in SEEDS for arm in ARMS)); return
    if a[0] == "smoke":
        smoke(); return
    if a[0] == "gate":
        global ENT_COEF, LEARNING_RATE
        rest = a[1:]
        while rest and rest[0] in ("--ent", "--lr"):
            if rest[0] == "--ent":
                ENT_COEF = float(rest[1])
            else:
                LEARNING_RATE = float(rest[1])
            rest = rest[2:]
        ntag = "dflt"
        if ENT_COEF is not None:
            ntag = "ent" + str(ENT_COEF).replace(".", "p")
        if LEARNING_RATE is not None:
            ntag = "lr" + str(LEARNING_RATE).replace(".", "p").replace("-", "m")
        gtag = f"gate_{ntag}_"
        ev = D.EvalSet()
        out = {}
        for sd in (int(x) for x in rest) if rest else GATE_SEEDS:
            rows = run("E1-0", 0.0, sd, ev, tag=gtag, save=False)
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
        out["adjustment"] = dict(ent_coef=ENT_COEF, learning_rate=LEARNING_RATE)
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
