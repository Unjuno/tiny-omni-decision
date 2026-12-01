# RoboCasa human target task-transfer one-shot protocol — 2026-11-30

## Purpose and evidence boundary

This protocol tests two distinct data questions with the already-frozen
RoboCasa action readouts:

1. `PrepareCoffee` target-human demos measure same-task transfer to target
   kitchens not used in source pretraining.
2. `LoadDishwasher` target-human demos measure transfer to a task absent from
   source training, while a related `PrepareDishwasher` task is present.

This is one-shot human-action imitation evaluation. It does not measure
supplied-option selection, calibrated decision probabilities, physical task
success, audio, or general Omni quality. No target rows may be used for
training, normalization, calibration, checkpoint selection, or later tuning.
The target task and archive choices are frozen from the pinned registry before
payload acquisition. The previously evaluated `PickPlaceCounterToCabinet`
archive and its predictions are excluded.

## Pinned source, tasks, and rights

- Repository: `robocasa/robocasa`, commit
  `e1e5355827e76b937255d252d053017e9a225bbd`.
- Pinned upstream README declares the RoboCasa assets and datasets CC BY 4.0;
  attribution is required. The upstream downloader does not publish per-archive
  cryptographic digests. The local SHA-1/SHA-256 and exact source registry
  entries will therefore be recorded after acquisition; local hashes prove
  artifact identity from that point onward, not publisher-authenticated
  integrity by themselves.
- `PrepareCoffee`: registry path
  `v1.0/target/composite/PrepareCoffee/20250812`, Box share ID
  `6h5x8zxnzdd20h9kz7h85mz1bfo3u1lv`, expected response size
  `943380480` bytes.
- `LoadDishwasher`: registry path
  `v1.0/target/composite/LoadDishwasher/20250811`, Box share ID
  `k1qxg8rgjs0le1cnv98xylysh9t0dd8z`, expected response size
  `1658961920` bytes.
- Direct publisher download endpoint pattern from the pinned downloader:
  `https://utexas.box.com/shared/static/{share_id}.tar`.
- No archive SHA-1 or SHA-256 is asserted before download. The exact response
  byte count, computed SHA-1/SHA-256, safe-member audit, metadata audit, and
  full sample coverage are mandatory gates.

## Fixed models and evaluation

- Source run and two selected checkpoints remain read-only:
  `C:\CodexArtifacts\pretrained-reuse-r2\robocasa-multitask-shared-branches-20261130-attempt-01`.
- Compare the source-selected `cross_attention_multitask` and
  `cross_attention_action_only` checkpoints. Do not choose between them from
  target results.
- For the multitask checkpoint, evaluate `full`, `zero_video`, `zero_state`,
  and `zero_text` controls on both tasks. The action-only checkpoint gets its
  declared full-input output only. Future-state prediction is reported only
  for the checkpoint trained with that output.
- Use the existing fixed temporal sampler: 20 Hz source frames; context at
  query offsets `[-60,-40,-20,0]`; predict action at the query and state 20
  frames later. Retain every valid sampled window from every target episode.
- Use only the original source-training means/stds. Do not fit or update
  preprocessing statistics on either target archive.
- Primary metrics: raw action MAE/RMSE and source-normalized action MAE, overall,
  by action channel, by episode, and by `(layout_id, style_id)` scene group.
  Report future-state metrics for the multitask checkpoint. Report results
  separately for each task; never pool the two tasks as independent examples.
- Fixed uncertainty diagnostic: paired bootstrap by target scene group,
  10,000 replicates, seed 17, percentile 95% interval. Show all scene-level
  values. If the two task archives share target scene keys, disclose the
  dependence and do not combine them into one independent-cluster interval.
- Do not derive an option set from actions after seeing predictions. This task
  is continuous action imitation and has no Accuracy/NLL/Brier/ECE decision
  claim.

## Data admission gates before feature extraction

1. Both downloaded archives match the pinned registry task and exact expected
   byte count. Record local SHA-1 and SHA-256 and preserve the originals.
2. Reject unsafe/duplicate tar paths and unsupported member types.
3. Verify dataset metadata task identity, 20 Hz frame rate, unique contiguous
   episode IDs, complete per-episode metadata, Parquet roster agreement,
   finite 12-D actions and 16-D states, and required left-agentview videos.
4. Retain every episode. Report actual counts even if they differ from the
   publisher's overview; never trim to a stated count.
5. Verify target `(layout_id, style_id)` keys are disjoint from all 285 frozen
   source pretraining scene keys. Separately report scene-key overlap between
   the two target archives and the already-opened PickPlace target set.
6. Report task-instruction overlap with source-train instructions. This is
   descriptive; repeated task wording is not itself media leakage.
7. Verify every selected frame decodes, every sample ID is unique, no
   non-finite targets occur, no samples are dropped, and freeze sample-order,
   records, feature-cache, and prediction hashes before publishing results.
8. If any safety, roster, scene, or decoder gate fails, stop before model
   inference and document the failure. Do not repair by silently dropping data.

## Interpretation

`PrepareCoffee` and `LoadDishwasher` are distinct, task-specific checks on
human-demonstrated actions. They are not blind audits: the archives are public,
the source checkpoint and metrics are known, and the target kitchens may be
shared across task archives. Results can diagnose transfer and input reliance
for these two target distributions only. They cannot prove the 95–98% supplied-
option Decision goal or justify a product architecture change by themselves.
