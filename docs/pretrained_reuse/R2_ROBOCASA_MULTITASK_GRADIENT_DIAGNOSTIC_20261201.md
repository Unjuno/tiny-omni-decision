# RoboCasa multi-output shared-gradient diagnostic — 2026-12-01

## Scope and disposition

This is a post-hoc, train-minibatch diagnostic derived only from gradient
cosines already written during the RoboCasa cross-attention multi-output fit.
It asks whether the four task losses provided identical directions to the
trainable shared readout. It does not rerun training, load weights or data,
compute new validation metrics, choose a checkpoint, or change the earlier
experiment. The JSONL also contains validation summaries; those fields were
not included in this calculation or used for model selection. No sealed audit
was opened.

The diagnostic finds **some mixed task pressure, including a recurring
future-state/stage conflict, but not broad strong conflict** in the sampled
batches. This neither establishes useful functional specialization nor
justifies PCGrad: the matched action-only cross-attention control still had
slightly better action error than the multi-output arm, and the future-video
target mostly lost to persistence. The measured gradients cover video,
proprioception, and text inputs; there is no audio branch in this dataset.

## Frozen source artifacts

- Original fit commit: `1d6319dbf0313703ecb9a04d5c9c8b583ffc4139`.
- Run summary at `C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-expanded-multitask-fit-20261201-attempt-01\summary.json`:
  SHA-256 `a5794b2d0d7e2a7f7617124ca5cc9baca2aa222949b4d2d89399ca603980be44`.
- Cross-attention multi-output history at
  `C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-expanded-multitask-fit-20261201-attempt-01\cross_attention_multitask\history.jsonl`:
  SHA-256 `c58ddc55b790e5cd4faf58664dec810ce3671dab48ff37465ff5dbc158a387b0`.
- The recorded runner checks shared-parameter gradients only on the first
  minibatch of epochs 1, 5, 10, 20, 30 and 40. Training stopped at epoch 37,
  so five snapshots exist. The shared parameter set excludes all four output
  branches; it includes the shared projections, temporal encoders, fusion,
  and shared queries. Each reported cosine is the cosine between two flattened
  per-loss gradients over that parameter set.

## Results

| Loss pair | Mean cosine across 5 snapshots | Negative snapshots |
|---|---:|---:|
| action / future state | 0.0145 | 1 / 5 |
| action / future video | 0.0032 | 2 / 5 |
| action / stage | 0.0341 | 1 / 5 |
| future state / future video | 0.0154 | 2 / 5 |
| future state / stage | -0.0313 | 4 / 5 |
| stage / future video | 0.0422 | 1 / 5 |
| **All pairs** | **0.0130** | **11 / 30** |

Across all 30 pairwise observations the mean absolute cosine is 0.0443; the
minimum is -0.0900 and the maximum is 0.1030. This is mostly weak alignment or
weak conflict, not evidence of severe universal gradient opposition. The
future-state/stage pair is the only pair negative in four of five sampled
epochs.

Shared-gradient norms also changed materially. At the sampled batches for
epochs 1, 5, 10, 20, and 30, respectively, stage-loss norms were
`2.4615, 1.4793, 0.1769, 0.5346, 0.0014`, while action-loss norms were
`0.5013, 0.1622, 0.1899, 0.2064, 0.1947`. This suggests the stage objective
strongly shaped the shared readout early and had almost no shared gradient by
epoch 30. It does not establish why; task sparsity, class mapping, batch
composition, saturation, and objective scale are not separated here.

## Interpretation limits and decision

- Five first-minibatch snapshots are a sparse diagnostic, not an epoch-level
  estimate or confidence interval. Minibatch composition and model parameters
  differ across snapshots.
- The negative cosine counts are descriptive and do not show that gradients
  caused the multi-output arm's action trade-off.
- Branch-specific losses do not by themselves prove that outputs learned
  distinct useful functions. The earlier task metrics remain the quality
  evidence; no additional quality claim follows here.
- Do not add PCGrad or change loss weights from this record. A meaningful
  gradient intervention would require a newly admitted cohort and a matched,
  predeclared control.

## Reproduction boundary

The source JSONL and run summary were read read-only; the five existing
`gradient_conflict` entries were selected by epoch and aggregated. No training
examples, features, checkpoints, validation predictions, or per-example labels
were read by this post-hoc calculation. No GPU or cloud compute was used.
The original run artifacts remain unchanged.
