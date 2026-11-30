# RoboCasa target human holdout protocol — 2026-11-30

## Purpose and decision

The current RoboCasa development result is weak evidence for useful visual
information: zeroing video did not hurt on the source validation split. Before
changing the model or collecting more training data, this protocol tests whether
the already-frozen video/state/text readouts predict human actions in previously
unseen target kitchens for the same atomic task.

This is a one-shot, task-specific **action-imitation generalization** check. It
does not measure calibrated option probabilities, policy success, broad
multimodal reasoning, or product quality. The target archive is evaluation-only:
no target examples, labels, statistics, features, or predictions may be used to
fit, calibrate, select, or revise a model. Once target predictions are produced,
the archive is considered opened and must not be used for further tuning.

## Pinned source and data admission

- Repository: `robocasa/robocasa`, source revision
  `e1e5355827e76b937255d252d053017e9a225bbd`.
- Registry path: `v1.0/target/atomic/PickPlaceCounterToCabinet/20250811`.
- Publisher share: `https://utexas.box.com/s/ersnvqs6rcy6yge2fy5hmna7d954v9ty`.
- Publisher file ID: `2142221788745`; expected archive size: `561387520` bytes;
  expected publisher SHA-1: `6e6afc84af5880360476c55af9fdeb0955a20f40`.
- Pinned registry source blob: `box_links_ds.json` at the source revision,
  blob `e5c149541121ec6cb1e3c9d4c6b5a99ee572156e`.
- The pinned upstream README states CC BY 4.0; retain attribution. No target
  data is redistributed in this repository.
- Publisher documentation describes 500 human teleoperation demos per target
  task in 10 target kitchens distinct from pretraining kitchens. The target
  archive must independently confirm the task, episode count, and scene IDs.
- The official leaderboard restricts training to the unaltered `pretrain_human300`
  data. This project will not train on target data or add target annotations to
  training. This local evaluation is not a leaderboard submission.

The target source is admitted only if the downloaded archive matches both
publisher size and SHA-1, its computed SHA-256 is recorded, all archive paths are
safe, the task and episode metadata are consistent, and all target
`(layout_id, style_id)` groups are disjoint from every pretraining scene group.
The published overview says 500 demos per task. If the byte-identical publisher
archive contains a different count, retain and inspect every episode and report
the discrepancy; never remove rows to force the stated count.

## Frozen data and model protocol

- Evaluate all available target episodes; do not sample or remove difficult
  episodes. Create one fixed query at every 20 Hz frame returned by the existing
  `sample_query_frames` rule: four left-agentview observations at indices
  `query-60, query-40, query-20, query`, predict the action at `query`, and the
  state 20 frames later. This preserves the prior model's 3-second context and
  1-second horizon.
- Keep the original camera stream, 224-pixel preprocessing, DINOv2-small
  checkpoint, MiniLM-L3 checkpoint, feature pooling, and 20 Hz indexing exactly
  as in the pretraining run.
- Freeze and hash before reading target payloads the already-selected
  `cross_attention_multitask/best.pt` and `cross_attention_action_only/best.pt`
  checkpoints from
  `C:\CodexArtifacts\pretrained-reuse-r2\robocasa-multitask-shared-branches-20261130-attempt-01`.
  They are fixed comparison arms, not candidates to select using target results.
- Recompute state/action normalization solely from the original pretraining
  `train` episodes and cache. Never derive normalization or calibration values
  from target examples.
- Primary metrics: action MAE, RMSE, and normalized MAE, overall and per action
  channel; report the same metrics per episode and per target scene. Also report
  future-state MAE/RMSE where the checkpoint has that output. Report all target
  episodes, frame windows, missing/invalid rows, and each scene's support.
- Predeclared input controls on the multitask checkpoint: full inputs, zeroed
  video, zeroed state, and zeroed text. These are fixed sensitivity diagnostics;
  do not choose a winner or tune on the target set. Report delta against full
  inputs rather than a target-selected model.
- Uncertainty: paired bootstrap by the archive's independent target scene
  groups (10,000 replicates, seed 17, percentile 95% interval). Ten clusters
  are few; intervals are descriptive and cannot establish a broad population
  guarantee. Also show all per-scene values so a few large scenes cannot hide
  weak scenes.
- No retraining, target-based checkpoint selection, post-hoc filtering,
  calibration, hyperparameter changes, option construction, or sealed-audit
  claim. Keep the distinction between this target holdout and the already-used
  source validation explicit.

## Data-quality checks before inference

1. Verify archive size, publisher SHA-1, local SHA-256, safe tar paths, and
   expected data/video members.
2. Verify all 500 episodes (or report the publisher mismatch), row counts,
   20 Hz timestamps/frame indices, 12-D action and 16-D state values, finite
   targets, instruction IDs, and required camera streams.
3. Resolve `(layout_id, style_id)` for every episode; report the number and
   support of groups and prove zero overlap with all source pretraining groups.
4. Reject duplicate episode IDs, duplicate temporal sample IDs, inconsistent
   episode lengths, and missing/undecodable selected frames. Do not silently
   drop failures.
5. Freeze sample-order hash and target record hash before model inference.
6. Verify frozen encoder/checkpoint and source-train normalization hashes;
   require finite features and exact checkpoint reload.

## Metadata-only amendment before target feature extraction

The official archive was downloaded from the pinned public share and passed the
publisher's exact size and SHA-1 checks. Its LeRobot metadata reports 502
episodes, IDs 0–501 without gaps or duplicates, 131,904 frames, 1,506 video
streams, and 10 scene groups, each represented by 40–59 episodes. The publisher
overview describes 500 demos per task. Keep all 502 episodes: the archive is the
exact pinned publisher payload, and dropping two records would introduce
unjustified selection. The ten target scene keys are `(1,1)` through `(10,10)`;
they have zero key overlap with the 285 scene groups in the frozen three-task
pretraining manifest. Target instructions appear as 106 distinct task strings
in publisher metadata; exact and Unicode-normalized exact instruction overlap
with source-train instructions for this same task will be recorded as a
descriptive data-coverage diagnostic, not used to select or modify the model.
No model prediction or target feature has been generated.

## Interpretation boundary

The dataset is a strong source-disjoint human action test for one robot task,
but it contains only video, proprioception, and a task instruction. It does not
test audio, sensor modalities beyond robot state, broad task transfer, or
probability calibration. Even a strong score would justify only the next
predeclared task-specific test; a weak score should trigger data/label/input
diagnosis before architecture expansion.

Official context: [RoboCasa dataset overview](https://robocasa.ai/docs/build/html/datasets/datasets_overview.html),
[dataset use](https://robocasa.ai/docs/build/html/datasets/using_datasets.html),
and [leaderboard data rules](https://robocasa.ai/leaderboard.html).
