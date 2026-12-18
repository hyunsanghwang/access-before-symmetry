# Access before Symmetry

Code and scored result artifacts for the *access before symmetry*
experiments: when does imposing a known symmetry on a reinforcement
learner's critic help, and when does it hurt?

The finding: the deciding variable is *access* — whether the input encoding
exposes the modes the symmetry preserves. Imposition with access takes final
success from 0.258 to 0.906; imposition without it does nothing (+0.005);
averaging over the wrong group lands below the blind rate.

## Layout

- `src/` — the experiment scripts, exactly as run. Each experiment's
  registered predictions are declared inside its script (or a `declare_*.py`)
  before training starts, and scored as written.
- `results/<SESSION>/` — the scored artifacts (JSON/CSV) that every reported
  number comes from. Model checkpoints are excluded for size; the scripts
  regenerate them.

## Experiment → artifact map

| What | Entry script | Scored artifact |
|---|---|---|
| 2×2 (encoding lift × imposition), w=1 | `src/dmc5.py`, `src/dmc6.py` | `results/DMC6/scores_DMC6.json` |
| interaction +0.644 (registered re-analysis) | `src/dmc7_partA.py` | `results/DMC7/partA_interaction.json` |
| wrong group (Z/8) 0.090; budget ceiling | `src/dmc7.py` | `results/DMC7/` |
| Z/12 replication, interaction +0.184 | `src/dmd1.py` | `results/DMD1/scores_DMD1.json` |
| matched-dose d=6 interaction +0.4355 | `src/dmc11.py` | `results/DMC11/scores_DMC11.json` |
| dose–response in w | `src/dmc9.py` | `results/DMC9/` |
| critic λ-mix (channel), Spearman +0.697 | `src/dmc10.py` | `results/DMC10/figure_channel_curve.csv`, `score_DMC10.json` |
| compensation test (refuted), threshold (0.625, 0.70] | `src/dmc13.py` | `results/DMC13/` |
| 8-seed dose replication | `src/dmc12.py` | `results/DMC12/` |
| behavioural signature + null test | `src/dmc8.py`, `src/dmc8_null.py` | `results/DMC6/` |
| supervised accessibility ladder CI(d) | `src/rc5.py` | `results/RC5/` |
| shaping invariance | `src/sp1.py`, `src/sp1_part0.py` | `results/SP1/` |
| Franka Panda arc (2×2 untested) | `src/dme1*.py`, `src/dme2.py`, `src/dme3.py` | `results/DME1b…DME3/` |
| learner gates: SAC/TD3/PPO | `src/sba.py`–`src/sbd.py` | `results/SBA…SBD/` |

`analyze_*.py` scripts recompute the reported statistics from the artifacts;
`src/make_figure_channel.py` regenerates the channel-curve figure from
`results/DMC10/figure_channel_curve.csv`.

## Running

Python 3.10+, `torch`, `stable-baselines3`, `gymnasium`, `mujoco`, `numpy`,
`scipy`. Scripts write to `~/Documents/rl/results_<SESSION>/` (paths via
`os.path.expanduser`); create that directory or adjust the `RES` constant at
the top of the `*_env.py` modules. Training runs use the seeds hardcoded in
each script; evaluation uses 128 fixed starts. The 2×2 (`dmc6.py`) is
8 seeds × 4 arms × 300k steps.
