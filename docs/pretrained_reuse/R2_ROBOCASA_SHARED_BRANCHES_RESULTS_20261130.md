# RoboCasa shared-latent branch comparison (2026-11-30)

## Scope and status

This is a seed-17, scene-grouped **development-validation** experiment on three
RoboCasa human-pretraining tasks. It tests whether distinct action, future-state,
and simulator-stage losses on branches from a shared latent help a frozen-feature
readout, and compares shared cross-attention with late fusion. It does not test
audio, speech, drawing, human-annotated stage semantics, closed-loop control, or
the product Decision contract. No publisher target, test, or sealed audit was
loaded. No product artifact was created or promoted.

The source split and task contract are recorded in
[`R2_ROBOCASA_MULTITASK_DATA_PREFLIGHT_20261130.md`](R2_ROBOCASA_MULTITASK_DATA_PREFLIGHT_20261130.md)
and [`robocasa-multitask-scene-split-20261130.json`](../../manifests/pretrained_reuse/robocasa-multitask-scene-split-20261130.json).
Train/validation split is globally grouped by `(layout_id, style_id)` scene key:
228 train groups / 57 validation groups, 251 / 64 episodes. The sample builder
produced 5,597 train and 1,455 validation windows (PickPlace 637/192, Coffee
2,853/876, Dishwasher 2,107/387). Windows use four observations spaced 1 second
apart, current action targets, and next-state targets 1 second ahead. This is a
short temporal horizon and overlapping windows from an episode are not
independent; bootstrap resampling therefore uses scene groups.

## Frozen inputs and implementation

- Frozen DINOv2-small, pinned at
  `facebook/dinov2-small@ed25f3a31f01632728cabb09d1542f84ab7b0056`, SHA-256
  `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1`;
  22,056,576 parameters.
- Frozen MiniLM-L3, pinned at
  `sentence-transformers/paraphrase-MiniLM-L3-v2@4ca70771034acceecb2e72475f72050fcdde4ddc`,
  SHA-256 `cf1e4e2d420c664973037c3c73125d7a8fc69952495093ef8f50596f8943a433`;
  17,389,824 parameters.
- Feature cache SHA-256:
  `caaf2324a678452c9fc525503963591f0de1a418a0009b878e3e20f95246fd01`.
  It contains 7,997 unique frame features and 70 instruction features.
- The shared representation receives video-frame, proprioceptive-state, and
  instruction features. The multi-task arms have separate action Huber,
  1-second future-state Huber, and masked simulator-derived Coffee stage CE
  outputs. Each loss backpropagates into the shared representation. All loss
  weights are 1.0. The stage vocabulary is learned from train only; stage labels
  exist only for Coffee and are simulator-derived.
- Matched arms: late-fusion multi-task (653,376 trainable readout parameters),
  cross-attention multi-task (736,320), and cross-attention action-only
  (736,320). Frozen encoders add 39,446,400 parameters. These are readout
  experiments, not a deployable 200M-class model.
- Seed 17, batch 64, AdamW (`lr=0.001`, `weight_decay=0.0001`), maximum 40
  epochs, early-stopping patience 6, `min_delta=1e-4`. Best checkpoint is
  selected by minimum validation macro-task normalized action SmoothL1.

## Results

Lower is better for all action error metrics. Values are validation metrics.

| Arm | Best / completed epoch | Updates to best / total | Macro action MAE | Normalized MAE | Macro SmoothL1 | Future-state MAE | Coffee stage accuracy / NLL |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cross-attention, action only | 22 / 28 | 1,936 / 2,464 | **0.07535** | **0.33527** | 0.18877 | — | — |
| Cross-attention, multi-task | 25 / 31 | 2,200 / 2,728 | 0.07780 | 0.33587 | **0.18469** | **0.09458** | **0.97603 / 0.09791** |
| Late fusion, multi-task | 27 / 33 | 2,376 / 2,904 | 0.08211 | 0.34861 | 0.19433 | 0.10262 | 0.95320 / 0.22174 |

Stage metrics use 876 Coffee validation windows: cross-attention Brier 0.03830,
ECE-15 0.01912, mean confidence 0.99347, and observed-class macro accuracy
0.88829. High confidence and a gap between sample and macro-class accuracy
remain relevant; labels reflect simulator progression, not independent human
judgment. Per-task action MAE for cross-attention multi-task was PickPlace
0.08837 (n=192), Coffee 0.04104 (n=876), Dishwasher 0.10399 (n=387).

### Scene-group paired bootstrap

The paired analysis maps saved predictions by exact validation sample order and
resamples the 57 validation scene groups (Coffee stage comparison: 23 groups),
10,000 replicates, seed 17, percentile 95% intervals. The contrast is
right-minus-left, macro-averaged over tasks. Results are descriptive only:
these validation data selected checkpoints, and the intervals are not blind
test evidence.

| Contrast | Metric | Difference | 95% interval |
|---|---|---:|---:|
| Cross-attention multi-task vs late-fusion multi-task | Raw action MAE | -0.00431 | [-0.00675, -0.00196] |
|  | Normalized action MAE | -0.01274 | [-0.02036, -0.00541] |
|  | Normalized SmoothL1 | -0.00963 | [-0.01540, -0.00379] |
| Cross-attention multi-task vs cross-attention action-only | Raw action MAE | +0.00245 | [+0.00022, +0.00472] |
|  | Normalized action MAE | +0.00060 | [-0.00592, +0.00691] |
|  | Normalized SmoothL1 | -0.00407 | [-0.00927, +0.00102] |
| Cross-attention multi-task vs late fusion, Coffee stage accuracy | Error rate | -0.02283 | [-0.04211, -0.00791] |

Thus the shared cross-attention multi-task readout is consistently better than
late fusion on this selected validation for action and future-state prediction.
Adding future-state/stage losses to the same cross-attention model is mixed:
SmoothL1 improves slightly, but raw action MAE is worse than action-only and
normalized MAE is inconclusive. The task-specific losses do not establish that
multiple branches generally produce specialized cognition.

## Input and data-quality controls

On the selected cross-attention multi-task checkpoint, zeroing video slightly
worsened action MAE (0.07893 vs 0.07780 intact), normalized action MAE
(0.34037 vs 0.33587), and future-state MAE (0.10755 vs 0.09458). Coffee stage
accuracy improved (0.98288 vs 0.97603), with lower NLL/Brier but no paired
uncertainty interval for this ablation. Shuffling video within task also
worsened action MAE to 0.08051 and future-state MAE to 0.09906, while stage
accuracy stayed at 0.97603. Reversing time degraded action MAE to 0.15339 and
stage accuracy to 0.86530. Zeroing state degraded action MAE to 0.17189 and
stage accuracy to 0.35274. Zeroing text degraded action MAE to 0.08898 while
stage accuracy remained 0.97717.

This is evidence that state and temporal order matter strongly for this task
and checkpoint, while removing video causes small point-estimate regressions
on action and future-state prediction but improves the simulator-stage head.
The video ablation has no paired scene uncertainty interval, and stage is
simulator-derived; do not generalize these mixed effects into a robust
video-necessity claim. The dominant state signal, three task identities, mostly
fixed instructions, and short history horizon limit the experiment's
relevance to a general multimodal world model. Improve the task/data design
before expanding architecture search: use held-out scenes where visual
information has a grounded causal role, audit state/task shortcuts, and add
independently sourced targets for other output skills before comparing their
losses. Do not infer that cross-attention or multi-branch training solves
multimodal reasoning from this run.

**Correction (2026-11-30):** The original paragraph reversed the interpretation
of the action MAE ablation. Lower MAE is better, so 0.07893 with zero video is
slightly worse than 0.07780 with video intact. The stage accuracy direction
was read correctly. The saved validation aggregate SHA-256 is
e2e341ed98c76a8b66b01f419b562e93a9f657805ec270ca5ed6047da53a33c9.
The correction does not change the independent target-human one-shot result;
see its separate report for that task and cohort.

Gradient cosines sampled at epochs 1, 5, 10, 20, and 30 showed mostly near-zero
or positive pairwise alignment, with occasional mild negative values (minimum
about -0.054). Stage gradients were much larger early and nearly vanished after
the stage head fit. This single run does not justify PCGrad; the result instead
suggests the simulator-stage auxiliary saturates early.

## Run, artifacts, and reproducibility

- Source commit: `00de4c3987055bd88c52c851bcb28c7a43a0c87b`.
- Run started `2026-11-30T05:45:07Z`, finished `2026-11-30T05:47:35Z`; elapsed
  148.84 seconds. Device: NVIDIA GeForce RTX 3080 Laptop GPU; readout peak
  allocation 89,793,024 bytes. The frozen-feature extraction separately took
  about 89 seconds and peaked at 362,429,952 bytes allocated. No cloud compute;
  no cost incurred.
- Run summary SHA-256:
  `4d43e7520611d38e768547f3a3195b915a6cfbac9b6e2ad70a87664058e25c9c`.
- Sample records SHA-256:
  `23e0eab66898744ca3a1765f68c0813d0d24e0b30feabcafa7ee36673e8e063d`.
- Scene split SHA-256:
  `439eede7bc72f36dd08bdb81da30a50284f18cc535f152dafc82602127797228`.
- Paired bootstrap result is external at
  `C:\CodexArtifacts\pretrained-reuse-r2\robocasa-multitask-shared-branches-20261130-attempt-01\paired-scene-bootstrap.json`.
- Full run outputs (per-arm best and final checkpoints, histories, predictions,
  configs and result JSON) remain outside Git at
  `C:\CodexArtifacts\pretrained-reuse-r2\robocasa-multitask-shared-branches-20261130-attempt-01`.
  Feature cache and sample arrays/records also remain outside Git. Existing
  v1/v2 runs, corpora and checkpoints were not modified.
- Best checkpoint reloads were exact for all three arms. No second seed,
  external test, shared-Lens merge, audio branch, or closed-loop action test was
  performed.

## Reproduction

From the repository root, with the audited frozen cache and sample paths:

```powershell
python -m scripts.pretrained_reuse.prepare_robocasa_samples --help
python -m scripts.pretrained_reuse.fit_robocasa_multitask `
  --samples C:\CodexArtifacts\pretrained-reuse-r2\robocasa-multitask-samples-20261130-attempt-01 `
  --features C:\CodexArtifacts\pretrained-reuse-r2\robocasa-frozen-features-20261130-attempt-01 `
  --output <new-output-directory> --device cuda
```

Do not reuse the existing output directory or alter the fixed split/config for
an attempted reproduction. The saved run itself should be analyzed from its
existing predictions rather than rerun.
