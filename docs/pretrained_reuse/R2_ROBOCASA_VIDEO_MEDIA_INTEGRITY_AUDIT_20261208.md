# RoboCasa365 video media integrity audit — 2026-12-08

## Decision

The fixed 40-task RoboCasa cohort has complete pinned video-file metadata for
all selected TRAIN and validation episodes, no exact SHA-256 media identity
overlap across the frozen split, and synchronized video/action timestamps in a
bounded one-episode-per-task TRAIN decode sample. This supports a **video plus
sensor action-prediction data pilot**, not a quality claim or a both-input
necessity result. No audio tracks were present in the decoded files, and task
instruction text was not inspected.

## Pinned split media inventory

- Source: `nvidia/PhysicalAI-Robotics-Manipulation-Kitchen-Demos`, revision
  `522e4ffa3bb9d9729f79b241c65fc9e589f2659c`, CC BY 4.0 per the
  [official dataset card](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Manipulation-Kitchen-Demos).
- The audit used the existing seed-17 PRETRAIN group inventory, 40-task
  selection and group-first split: 805 TRAIN groups / 1,700 episodes and 202
  validation groups / 431 episodes. It read metadata only for validation.
- Pinned `info.json` declares the same three video streams for all 40 tasks:
  `robot0_agentview_left`, `robot0_agentview_right`, and `robot0_eye_in_hand`,
  all at 20 fps.
- All 6,393 expected MP4 paths exist and have a pinned LFS SHA-256 and size:
  5,100 TRAIN files and 1,293 validation files. There are zero exact
  train/validation video SHA-256 overlaps and no duplicate SHA-256 across
  distinct episode/stream identities within this selected cohort.
- Metadata-estimated media size is 4,180,042,374 bytes for TRAIN and
  1,080,428,508 bytes for validation. The full media corpus was not downloaded.

## TRAIN-only decode sample

A deterministic seed-17 one-to-one task/group assignment selected one episode
from a unique frozen TRAIN group for each of the 40 tasks. The 40 episodes used
40 distinct group IDs and yielded 120 camera files (one per task/view),
97,993,031 bytes total. Every file was downloaded at the pinned revision and
matched its advertised LFS SHA-256 and byte size before decoding.

All 120 MP4s decoded fully on CPU with PyAV 18.1.0 / FFmpeg. Each had one video
stream at exactly 20 fps; no audio streams were present. For all 120 files, the
decoded frame count exactly matched the corresponding TRAIN Parquet action
row count, all sensor frame indices increased, and relative frame timestamps
matched within one frame. The maximum observed timestamp deviation was
`0.000006104` seconds; all stream start offsets were zero. This is a bounded
integrity sample, not proof that every frame in every episode is semantically
correct or that video improves prediction.

The sample's 97.99 MB was stored under
`C:/CodexArtifacts/pretrained-reuse-r2-local/robocasa365-train-video-sample-qc-20261208-attempt-01`.
C: had 2.99 GiB free before and 2.89 GiB after, above the preserved 2 GiB
reserve. Validation media was not downloaded. No validation labels, model,
GPU, or training run were used.

## Interpretation and next data gate

RoboCasa now has stronger evidence for finite ordered action labels, complete
camera-file availability, split-level exact-media separation, and
video-to-action timestamp alignment. The remaining dataset risk is task
meaning and independent task-level support: only 5–15 validation groups are
available per task, and the action distribution differs by task. Before fitting
a new multi-input Decision, freeze a task-conditioned instruction/video/state
input contract, verify the instruction-to-action mapping, and design
task-macro group-level evaluation with unimodal and missing/shuffled-input
controls. Do not call this an audio/video or general Omni benchmark.

## Reproduction and receipts

- Source code base commit: `08d1c75dbb79a9b078b9a2e7f3258d8eafe0ef0a`.
- Full metadata result:
  `D:/CodexArtifacts/pretrained-reuse-r2-local/robocasa365-video-identity-audit-20261208-attempt-02/result.json`, SHA-256
  `c680a079fcb22b49adbc1df87a27099e1b1f1ca4015cf2cc18745a6e7e4cb3be`.
- Bounded decoded-sample result:
  `C:/CodexArtifacts/pretrained-reuse-r2-local/robocasa365-train-video-sample-qc-20261208-attempt-01/result.json`, SHA-256
  `fa2bf732d26c90a3deac076209fc72069266db109781ecace93a97a83ddb1c28`.
- Deterministic sample file inventory SHA-256:
  `315df7a048112fe2efdcafccffb16370916afea9d86d0f88f7e09eac9f648b54`.
- Scripts/tests:
  `scripts/pretrained_reuse/audit_robocasa_video_identity.py`,
  `scripts/pretrained_reuse/qc_robocasa_train_video_samples.py`, and
  `tests/test_audit_robocasa_video_identity.py`.
- Python 3.11.9, Windows 10, PyArrow 25.0.1. GPU was not used.
- The machine-readable evidence is in
  `manifests/pretrained_reuse/robocasa365-video-media-integrity-20261208.json`.
