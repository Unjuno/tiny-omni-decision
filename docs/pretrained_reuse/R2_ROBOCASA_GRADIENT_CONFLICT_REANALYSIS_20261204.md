# RoboCasa shared-trunk gradient snapshots — reanalysis (2026-12-04)

## Question and scope

Do the distinct action, future-state, simulator-stage, and future-video losses
show strong gradient conflict on the shared representation, as suggested by
the multi-output architecture proposal? This is a read-only reanalysis of the
already saved cross-attention multi-task training history. It does not reload
the model, train or update weights, select a checkpoint, or read validation
examples. The source run remains the previously exposed, single-seed RoboCasa
development experiment; this is not independent confirmation.

The training code recorded one gradient snapshot from the first minibatch at
epochs 1, 5, 10, 20, and 30. Each cosine compares two objective gradients over
the same shared non-head parameters. The 30-epoch snapshots do not represent
the full epoch distribution or all independent scene groups.

## Results

| Objective pair | Mean cosine over 5 snapshots | Negative snapshots |
|---|---:|---:|
| action / future state | +0.0145 | 1 / 5 |
| action / future video | +0.0032 | 2 / 5 |
| action / stage | +0.0341 | 1 / 5 |
| future state / future video | +0.0154 | 2 / 5 |
| future state / stage | -0.0313 | 4 / 5 |
| stage / future video | +0.0422 | 1 / 5 |

The mean shared-gradient norms varied substantially by objective and epoch.
In particular, stage-gradient norm declined from 2.4615 at epoch 1 to 0.00145
at epoch 30, while action-gradient norm was 0.5013 and 0.1947 at those points.
This indicates changing objective scale / saturation is at least as visible
as persistent direction conflict in these sparse snapshots.

## Interpretation

- There are occasional negative pairwise cosines, but five first-minibatch
  observations do not establish pervasive conflict across training data.
- Future-state versus stage was negative in four snapshots; this is a narrow
  signal to inspect on a better grouped, multi-target cohort, not evidence that
  PCGrad will improve Decision quality.
- The stage gradient's large early norm and near-zero late norm make loss
  scaling and label saturation plausible confounds. The current run used equal
  scalar loss weights, not gradient normalization.
- The existing matched action-only control remains slightly better than the
  multi-task cross-attention model on action MAE. No optimizer change is
  justified from this reanalysis.
- The fixed ensemble's gain remains an exposed validation observation and
  does not isolate the effect of auxiliary losses.

The next useful multi-output study needs independent scene/session groups,
valid aligned targets for every output, a strong persistence/baseline control,
and per-objective gradient summaries across multiple minibatches. Keep the
current readouts as development references; do not tune again on their exposed
validation cohort. Output-feedback still lacks a validated closed-loop target
protocol.

## Reproduction

Source run commit: `1d6319dbf0313703ecb9a04d5c9c8b583ffc4139`.
Run config SHA-256: `afe0dc48ea7e62de931f07c9488b5c76347e781c4606cc31a3c57290b7153a43`.
Selected cross-attention checkpoint SHA-256:
`4f075dab778f6d2829da2f93edad9da31c73bff230c26d272ff0fe9cf509954e`.
Source history is read-only at
`C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-expanded-multitask-fit-20261201-attempt-01\cross_attention_multitask\history.jsonl`.
Its SHA-256 is
`c58ddc55b790e5cd4faf58664dec810ce3671dab48ff37465ff5dbc158a387b0`.
Run the CPU-only summarizer with that file as `--history`, the original
`config.json` and `best.pt` as `--config` and `--checkpoint`, and a new output
path as `--output`; do not overwrite the original artifact. The derived
receipt records these exact hashes and snapshot values.

No GPU, cloud compute, data download, model reload, training, or evaluation
was performed. Existing model, data, fit, and validation artifacts were not
modified.
