# RoboCasa three-task data preflight — 2026-11-30

## Decision

Three official human-pretraining archives are now byte-verified and their
episode metadata and action/state Parquet tables have been audited. They can
support a **narrow video + proprioception + English-instruction action
Decision study**. They do not supply audio, drawing/speech targets, or a broad
world model benchmark. No feature extraction, model fit, or GPU operation has
started.

The user's branch-specific-loss proposal will be tested with these available
targets: action-option scoring / action imitation, future-state prediction,
and (where present) simulator-annotated stage prediction. This is a limited
engineering test of shared-representation learning. It cannot validate the
proposed speech/drawing outputs or all four product modalities.

## Pinned archive receipts

All sources are the official `robocasa/robocasa` repository at
`e1e5355827e76b937255d252d053017e9a225bbd`. The pinned README declares dataset
and asset licensing as CC BY 4.0; attribution is required, and this does not
resolve provenance of every third-party object asset.

| Task / split | Bytes | Box SHA-1 | SHA-256 | Episodes | Rows | Video streams |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| PrepareCoffee / human pretrain | 232,806,400 | `71e878a5b25ef18ac787fa0492180170f114f31a` | `d140b24618542291a2662269eb05ec2fc2919959ba3ea73fce51d1c867cdfd93` | 102 | 81,835 | 306 |
| PickPlaceCounterToCabinet / human pretrain | 101,980,160 | `ac61a76d53a8ac200e53d90546d29ccf115c5e84` | `505319a18432c186f6f7d20b1e75771c84b2019a5efd7c2c5de6446f4c54fe78` | 108 | 24,225 | 324 |
| PrepareDishwasher / human pretrain | 242,462,720 | `cad21a79988fb6110f95501519d556894e60d0ff` | `4d188f71d82c1b09a6e46cb8fa4458dbacb8c484ae1260b48d580b58d5fcfe54` | 105 | 57,284 | 315 |

The archives are outside Git under
`C:\CodexArtifacts\pretrained-reuse-r2\`. Combined, they contain 315 episodes
and 163,344 rows at 20 Hz. Each episode has three 256×256 H.264 camera streams,
16-value float64 state, 12-value float64 action, task text, and timestamps.
The three camera views are synchronized; the archives contain no audio.

The four files verified for each episode were its Parquet table and three
camera videos. There were no missing camera streams, unsafe tar paths, repeated
file SHA-256s, or exact duplicate episode payloads within/across these three
archives. All observed Parquet episodes had one consistent episode index,
contiguous frame indices, one task index per row, and equal action/state/table
row counts.

## Task and label quality

- PickPlaceCounterToCabinet metadata exposes 68 distinct human task-description
  IDs in this archive. It has human action demonstrations but no simulator
  subtask annotation columns.
- PrepareCoffee has one composite instruction and per-frame simulator-derived
  stage annotations. Its stage IDs follow the same fixed ordered progression
  in all episodes; these labels are not independent human judgments.
- PrepareDishwasher has one composite instruction and no simulator subtask
  annotation columns.
- State and action trajectories are observed human demonstrations, not
  correctness labels for arbitrary candidate actions. Any option-choice
  adaptation must clearly define its options and retain continuous action
  imitation as a separate metric.

This data offers more task and scene variety than the first PrepareCoffee-only
archive, but still has only three task identities, 315 episodes and no audio.
It is not sufficient to claim general multimodal performance or infer a
capacity ceiling. The subtask head will be masked where labels are absent, and
its score will be reported only for the Coffee cohort and explicitly labeled
simulator-derived.

## Frozen split

Scene groups are keyed globally by `(layout_id, style_id)`, including across
tasks because 22 scene-pair keys occur in more than one task archive. The
deterministic SHA-256 ordering with seed 17 assigns 57 of the 285 distinct
scene pairs to validation and 228 to train. All episodes sharing a scene pair
stay together.

| Task | Train episodes | Validation episodes | Total scene groups |
| --- | ---: | ---: | ---: |
| PrepareCoffee | 79 | 23 | 98 |
| PickPlaceCounterToCabinet | 83 | 25 | 106 |
| PrepareDishwasher | 89 | 16 | 104 |

The frozen episode manifest is
`manifests/pretrained_reuse/robocasa-multitask-scene-split-20261130.json`;
its split SHA-256 is
`439eede7bc72f36dd08bdb81da30a50284f18cc535f152dafc82602127797228`.
These are source-train demonstrations partitioned into development train and
validation, not a publisher test or sealed audit.

## Next controlled architecture test

Before feature extraction or fitting, freeze the per-episode temporal sampling,
candidate-action construction, and validation metrics. The intended input path
reuses the already audited, Apache-2.0 DINOv2-small image encoder
(`ed25f3a31f01632728cabb09d1542f84ab7b0056`, 22,056,576 frozen parameters) and
MiniLM-L3 English encoder
(`4ca70771034acceecb2e72475f72050fcdde4ddc`, 17,389,824 frozen parameters),
plus the measured robot-state sequence. The frozen encoders total 39,446,400
parameters; trainable fusion and output layers will be counted separately and
must remain within the provisional 200M resident-parameter budget.

Compare only two matched readouts on the exact same frozen features and scene
split:

1. Late-fusion temporal baseline with three task heads.
2. Shared cross-attention latent with one branch decoder per output task.

Both use the same pretrained inputs and supervision. Separate losses are
action imitation, masked Coffee-only stage CE, and next-state prediction. For
the action Decision output, candidate construction must be train-only and
frozen before validation scoring. Normalize continuous targets using train
statistics only. Record per-loss gradient norms and pairwise gradient cosines
on shared parameters to check conflict; do not add PCGrad unless the measured
conflict warrants a separate predeclared experiment. Report choice Accuracy,
NLL, Brier, ECE, action error, future-state error, Coffee-only stage metrics,
scene-grouped uncertainty, modality ablations, train/validation gap, trainable
parameters, artifact size, runtime, and VRAM.

There are no speech or drawing supervision targets in these archives, so those
branches are out of scope for this run. Do not add a large pretrained decoder
just to simulate missing data. This study is not an ensemble or product
promotion; it tests whether the shared cross-attention path earns its added
complexity over late fusion on a concrete human-action task.

## Reproduction and status

- Split generator: `scripts/pretrained_reuse/freeze_robocasa_scene_split.py`
- Tests: `tests/test_freeze_robocasa_scene_split.py` — 4 passed.
- Ruff check and formatting pass on the generator and tests.
- Training archives and metadata remain external; no target archive or sealed
  audit was accessed. At inspection, C: had about 18.4 GiB free. The RTX 3080
  was left untouched during this preflight.
- This preflight creates no accuracy result and makes no claim that the
  proposed architecture is better.
