# RoboCasa365 TRAIN media/action alignment sample — 2026-12-08

## Result

A bounded, source-pinned sample check passed for one internally group-split
TRAIN episode in each of the 40 previously selected PRETRAIN task directories.
For all 40 examples, the selected `robot0_agentview_left` MP4 and its local
Parquet were verified against the LFS SHA-256 values exposed at the pinned
NVIDIA dataset revision. Decoded video frame count equaled Parquet row count;
relative frame presentation timestamps agreed with Parquet timestamps to at
most `6.104e-6` seconds. Sampled action (12D) and state (16D) targets were
finite.

This provides evidence that the selected media and frame-indexed labels are
not obviously corrupted or misaligned in this sample. It is not a corpus-wide
media audit, a human check of label correctness, or evidence of model quality.
The internal validation split remains unopened.

## Frozen inputs and sampling

- Dataset: [`nvidia/PhysicalAI-Robotics-Manipulation-Kitchen-Demos`](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Manipulation-Kitchen-Demos), revision
  `522e4ffa3bb9d9729f79b241c65fc9e589f2659c`.
- Group and task selection: the existing seed-17, 40-task inventory and its
  combined split; only group IDs in the frozen 805-group TRAIN set were
  eligible. One episode per task was selected deterministically from the
  already audited local TRAIN Parquet set.
- 40 `robot0_agentview_left` videos represented `29,317,600` source bytes.
  These were fetched in an isolated external attempt and reused by SHA-256 in
  the final audit attempt.
- Total synchronized rows/frames: `37,302`; per-video length ranged from 102
  to 3,636 frames at 20 FPS.
- Maximum absolute difference between relative video PTS and Parquet time:
  `0.000006103516` seconds.
- In the one-episode-per-task sample, 19/40 episodes had more than one control
  mode value, 35/40 had more than one gripper value, and 19/40 had active base
  motion. These are presence checks for potential typed output targets, not
  evidence that each task has adequate independent validation support.

The established action schema separates continuous motion/pose dimensions,
categorical control mode, and binary gripper close. It supports implementing
type-appropriate output losses in a future experiment. The previous five-task
readout used one 12D regression loss and a future-state auxiliary loss; that
multi-output comparison should not be generalized to the wider task set.

## Reproduction and preserved attempts

- Code: [`audit_robocasa365_train_media_alignment.py`](../../scripts/pretrained_reuse/audit_robocasa365_train_media_alignment.py)
- Tests: [`test_audit_robocasa365_train_media_alignment.py`](../../tests/test_audit_robocasa365_train_media_alignment.py)
- Source commit before this change: `236cfb2cc9d91bb44b0ba29bc026fd206a8da24a`.
- Final report: `C:/CodexArtifacts/pretrained-reuse-r2/robocasa365-train-media-alignment-20261208-attempt-08/report.json`, SHA-256 `e7398d10821cbe5ac24b25c647e0092c20b6132b59325c302c7dffa9559de84f`.
- Final run reused SHA-verified media from attempt 03; it downloaded 0 bytes.
  Attempt 01 is preserved as a partial single-video attempt, attempt 02 as a
  40-item run stopped by an audit-code `zip(strict=True)` bug, attempt 03 as
  the complete 40-video acquisition whose report serialization hit a NumPy
  boolean issue, and attempts 04–07 as intermediate replays. Attempt 08 is
  the final report using the recorded code hash after optional ML imports
  were moved into the media-audit functions for CI compatibility. No attempt
  was overwritten or deleted.
- The final report records exact source and local hashes for each sampled
  MP4/Parquet, row counts, frame counts, FPS, timestamps, and target support.
- Ruff passed; focused CPU tests: 3 passed. No checkpoint/model was loaded,
  no fitting or validation evaluation was run, and no GPU was used.

## Admission decision

The sample supports proceeding with broader TRAIN media preparation if a
cohort is frozen. It does **not** close the data-admission gate: `layout_id`
and `style_id` are still only a group proxy, no explicit scene key has been
verified, and the 202 global validation groups provide only 5–15 groups per
task. Those limits are too weak for task-specific model-selection claims.
The separate [full-cohort video metadata audit](R2_ROBOCASA_VIDEO_MEDIA_INTEGRITY_AUDIT_20261208.md)
already verified 6,393 expected MP4 paths and zero exact TRAIN/validation
video-hash overlap; that check should be reused, not repeated. Before fitting
the proposed shared-latent/multiple-head candidate, define whether a pooled
40-task result is only exploratory or whether a narrower cohort with adequate
task-specific support is available. Do not use the existing five-task exposed
validation split again.
