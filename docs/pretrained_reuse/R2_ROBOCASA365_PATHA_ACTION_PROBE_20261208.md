# RoboCasa365 frozen Path A action probe — 2026-12-08

## Why this probe exists

The proposed shared-latent, separate-loss design has already been tested on a
smaller RoboCasa source. There, adding a future-gripper auxiliary loss to a
cross-attention shared latent did not improve the action-related readout over
the action-only variant; the group-bootstrap interval included zero. A second
four-task comparison found the multi-output variant slightly worse on action
normalized MAE than action-only. Those results argue against assuming that
more output heads or losses help by themselves.

This follow-up uses the frozen five-task RoboCasa365 TRAIN source revision
`522e4ffa3bb9d9729f79b241c65fc9e589f2659c` and its existing seed-17
layout/style-group split. It asks a narrower data-first question: do frozen
VideoPrism features add useful information for one-second action prediction
when combined with proprioception, and does an auxiliary future-state loss
help the shared representation?

The source has no audio, no user-supplied options, and no calibrated choice
probabilities. This probe therefore cannot measure the desired general
multimodal Decision quality or justify a product architecture.

## Identity and source integrity

The older four-task Path A source has 695 frozen scene groups across
CloseBlenderLid, LoadDishwasher, NavigateKitchen, and StirVegetables. The new
cohort has 243 frozen scene groups across five different tasks. The groups are
normalized to `layout:style` before comparison; overlap is zero.

All source TAR files were rehashed against their receipts. The exact encoded
video payloads for selected episodes were then hashed and compared across the
two cohorts. The new cohort contributes 831 selected camera files across its
277 episodes; there is zero exact media-hash overlap with any of the four prior
archives, and zero exact media-hash overlap among the five new task archives.
The machine-readable result is kept outside Git at
`D:/CodexArtifacts/pretrained-reuse-r2-local/robocasa365-five-task-union-20261208-attempt-06/patha-identity-reconciliation.json`
and is bound by
[`robocasa365-prior-patha-overlap-reconciliation-20261208.json`](../../manifests/pretrained_reuse/robocasa365-prior-patha-overlap-reconciliation-20261208.json).

This establishes disjoint scene and encoded-video identities from the listed
local Path A runs. It does not establish that the data were absent from the
pretraining corpus of VideoPrism or any other external model.

## Fixed task and model comparison

- Source inputs: exactly the five pinned archive files and frozen scene split.
- Sample selection: three deterministic query frames per eligible episode,
  rounded from equally spaced positions between frame 20 and `length - 21`.
- Input context: eight frames sampled from the one second ending at query frame
  `q`, plus the 16D proprioceptive state at those same frames.
- Targets: 12D action and 16D proprioceptive state at `q + 20` (one second
  later at 20 Hz). Future frames and future state are never read as inputs.
- Visual encoder: frozen VideoPrism-B at revision
  `be719a406d563b66f0ac969e7c94bab8e997c81a`, checkpoint SHA-256
  `61fa62eedbe4f8d4ba76a99a8b79abd0137426a4931c48204ab70446b6411f29`.
- Sensor/input fusion: task-family ID is available; natural-language task
  instruction text is not encoded in this first pass.
- Readouts: state-only, video-only, concatenation, bidirectional
  cross-attention, a fixed 50/50 arithmetic ensemble of video-only and
  state-only action predictions, and the same cross-attention model with an
  auxiliary future-state-delta head.
- Primary quality metric: macro across five tasks of mean absolute action
  error standardized by per-task, per-dimension TRAIN standard deviation.
  Raw action MAE and per-task results are secondary. The auxiliary state loss
  is mean squared error after TRAIN-only state-dimension normalization.
- Training: seed 17, CPU, AdamW at 1e-3, batch size 64, at most 120 epochs,
  early stopping after 15 epochs without at least 1e-4 macro normalized-MAE
  improvement. Best weights are selected only by the fixed validation split.
- No encoder weights are updated; no sealed/target split is accessed.
- For the selected auxiliary-head model, action-loss vs future-state-loss
  gradient cosine is measured at the shared latent on a fixed TRAIN-only
  diagnostic of at most ten scene groups per task.

The action-plus-state model uses an equal sum of action Smooth-L1 loss and
future-state-delta MSE. It is a deliberately small test of whether a second,
different objective helps the shared cross-attention latent. It is not a claim
that this loss weighting is generally optimal.

## Status

The identity reconciliation and the 10-episode CPU feature-extraction smoke
passed. The smoke covered all five task archives and both split sides, giving
15 examples per side with feature shapes `[N,8,768]` for VideoPrism and
`[N,8,16]` for state. It used no GPU and did not update pretrained weights.
The full 277-episode feature extraction is currently running as a separate CPU
attempt; readout fitting will begin only after the cache integrity checks pass.
No quality result is available yet.

The small validation sets contain 8–14 scene groups per task. Any measured
gain must be reported with scene-group uncertainty and treated as pilot
evidence. Regardless of score, this experiment cannot stand in for a
four-modality option-probability benchmark.
