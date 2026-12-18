# Scored result artifacts

One directory per experimental session, named by the session code the paper's
experiments were run under (DMC6 = the 2×2, DMC9 = the dose sweep, DMC10 =
the critic λ-mix, DMD1 = the Z/12 replication, and so on — the table in the
top-level README maps paper sections to these codes).

Artifact conventions, common across sessions:

- `scores_*.json` / `score_*.json` — the scored registrations: each
  pre-declared prediction with the measured value, its CI, and a pass/fail
  verdict. These are the files the paper's numbers are quoted from.
- `snaps_<ARM>_s<SEED>.csv` — evaluation snapshots taken during training
  (one row per snapshot over the 128 fixed evaluation starts). "Final"
  values in the paper are the mean of the last five rows.
- `partA_*.json` / `partA_*.csv` — read-only re-analyses of an earlier
  session's runs (e.g. `DMC7/partA_interaction.json` recomputes the 2×2
  interaction and its bootstrap CI from DMC6's runs).
- `figure_*.csv` — the per-run tables figures and correlations are computed
  from (e.g. `DMC10/figure_channel_curve.csv`: one row per run with λ,
  reach, and critic yaw content).
- `*_check.json` — manipulation and sanity checks (orbit-averaging validity,
  encoding-level operator identities, null tests).

Predictions were registered in the scripts before training and scored as
written; failed predictions are reported as failures, both here and in the
paper. Absolute paths inside some JSONs record where the run originally
executed and can be ignored.

Model checkpoints (`actor_*.pt`) are excluded for size; rerunning the
`src/` scripts regenerates them.
