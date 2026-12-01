# RoboCasa target-human one-shot evaluation — 2026-11-30

## Result and scope

The predeclared [target-holdout protocol](R2_ROBOCASA_TARGET_HUMAN_ONESHOT_PROTOCOL_20261130.md)
was executed once using two already-selected, frozen readouts. This is an
action-imitation test for one RoboCasa task on held-out target kitchens. It is
not option selection, calibrated probability quality, robot success, or a
general multimodal Decision result. No target examples were used for training,
normalization, calibration, checkpoint selection, or configuration changes.

The quality result is mixed and points back to data/task validity before more
architecture work:

- Removing video slightly **improved** target action MAE for the fixed
  multi-task checkpoint.
- Removing proprioceptive state substantially worsened action MAE.
- Removing the instruction had an uncertain, near-zero aggregate effect.
- The action-only checkpoint had lower action MAE than the multi-task
  checkpoint. The multi-task checkpoint's 1-second future-state predictions
  are reported separately; the action-only model's untrained future-state head
  is not scored.

These outcomes do not support a useful visual contribution to action prediction
in this setup. They do not establish that video is generally unhelpful: the
target contains only one task, the state stream is highly informative, the
readouts were trained on a different set of scenes, and there are only ten
independent target scene groups.

## Data admission and quality

- Source: RoboCasa `robocasa/robocasa` at
  `e1e5355827e76b937255d252d053017e9a225bbd`, registry entry
  `v1.0/target/atomic/PickPlaceCounterToCabinet/20250811`. The pinned upstream
  repository states CC BY 4.0; retain attribution. The archive and extracted
  media remain outside this Git repository.
- The exact publisher archive passed the expected size (561,387,520 bytes) and
  SHA-1 (`6e6afc84af5880360476c55af9fdeb0955a20f40`). Its SHA-256 is
  `48bc68e96b4604780fce39c87f7b30e6c2194098cebb357220e0ec3c00e697d3`.
- Publisher overview text says 500 target demos. The pinned archive contains
  502 episodes, IDs 0–501, with no gaps or duplicate IDs. All 502 were retained;
  no rows were discarded to match the overview.
- The archive contains 131,904 20 Hz frames, 1,506 video streams, and ten
  `(layout_id, style_id)` scene groups with 40–59 episodes each. None of these
  scene keys overlaps the 285 scene groups in source pretraining. This is a
  scene-group check; a separate byte-level cross-archive frame deduplication
  was not performed.
- Fixed temporal sampling produced 4,825 query windows across all episodes,
  with 4–28 windows per episode. Every window has four left-agentview RGB
  features, four proprioceptive state vectors, a task instruction, a 12-value
  action target, and a 16-value state target 20 frames later. Invalid windows
  dropped: zero. Duplicate sample IDs: zero.
- There are 105 unique instructions in the sampled target records; 57 exactly
  match a source-training instruction for this task and 48 are new strings.
  The task itself is intentionally the same as source training. Thus this
  checks held-out scenes and human demonstrations, not task transfer or
  instruction novelty in isolation.
- All selected video frames decoded and the frozen feature extraction passed
  finite-value and shape checks. No target data entered model fitting.

This is substantially better data for checking human action imitation in new
scenes than the source validation windows, but it still cannot establish
general Decision quality. The targets are recorded human actions, not
independently adjudicated correct actions or task-completion outcomes. Windows
from one episode overlap and are correlated; uncertainty is grouped by the ten
scene groups.

## Frozen models and evaluation

The model arms and controls were fixed before target inference. Both checkpoints
were reloaded strictly from the source run, with SHA-256 verification and zero
trainable parameters:

| Arm | Source-selected epoch | Target action MAE | RMSE | Train-normalized MAE |
|---|---:|---:|---:|---:|
| Cross-attention, action-only | 22 | **0.091411** | **0.231519** | **0.384235** |
| Cross-attention, multi-task, full inputs | 25 | 0.100202 | 0.240752 | 0.385285 |
| Multi-task, zero video | 25 | 0.098802 | 0.239686 | 0.379801 |
| Multi-task, zero state | 25 | 0.174393 | 0.406374 | 0.542910 |
| Multi-task, zero text | 25 | 0.101004 | 0.250962 | 0.376287 |

Each action metric is averaged over all 4,825 windows and 12 action channels.
Normalized MAE divides each channel's error by its source-training standard
deviation. It is not a percentage accuracy.

For the multi-task model, 20-frame-ahead future-state MAE / RMSE /
train-normalized MAE were:

| Input condition | MAE | RMSE | Normalized MAE |
|---|---:|---:|---:|
| Full | 0.120301 | 0.261677 | 0.271995 |
| Zero video | 0.131037 | 0.281148 | 0.275569 |
| Zero state | 0.334609 | 0.714826 | 0.623135 |
| Zero text | 0.107044 | 0.238877 | 0.249472 |

The future-state pattern differs from the action pattern: removing video
increased future-state MAE by 0.010736, while removing text reduced it. These
are descriptive results without a predeclared uncertainty interval for that
output; do not interpret them as proof of visual forecasting ability.

### Scene-paired control uncertainty

The contrast is `control MAE − full-input MAE`; negative values mean the
ablated control has lower error. Each bootstrap resamples the ten independent
scene groups 10,000 times (seed 17, percentile 95% interval). Intervals are
descriptive and coarse with only ten clusters.

| Control | Mean scene-macro difference | Descriptive 95% interval | Reading |
|---|---:|---:|---|
| Zero video | −0.001388 | [−0.001802, −0.000992] | Slightly lower action error without video |
| Zero state | +0.074179 | [+0.071860, +0.076576] | Much higher action error without state |
| Zero text | +0.000782 | [−0.000700, +0.002527] | Aggregate effect uncertain |

Across the ten scenes, full-input multi-task action MAE ranges from 0.08747 to
0.12562. The worst scene's normalized MAE is 0.69085, compared with 0.29285 in
the best scene. This spread matters more than treating 4,825 overlapping
windows as independent evidence.

Overall full-input multi-task action MAE by channel (0–11) is
`[0.0160, 0.0102, 0.0068, 0.0000, 0.0716, 0.2800, 0.1094, 0.1934, 0.0320,
0.0750, 0.0343, 0.3736]`. The larger errors concentrate in channels 5, 7, and
11; inspect their physical meaning and target distribution before changing the
model.

## Execution and provenance

- Source branch commit: `01a2046b0a15c7c2ce0053d640cdeefcae9adc8a`.
- Source training run: seed 17; best checkpoints selected on the original
  scene-grouped validation. The multi-task readout had 736,320 trainable
  parameters; frozen DINOv2-small and MiniLM-L3 add 39,446,400 encoder
  parameters, for 40,182,720 total unquantized parameters in this
  video/state/text experiment. This count excludes packaging/runtime overhead;
  this is not a four-modality or packaged product model.
- The target archive, samples, features, predictions, and per-episode metrics
  remain under
  `C:\CodexArtifacts\pretrained-reuse-r2\robocasa-target-human-holdout-20261130-attempt-01`.
  No large media, model weights, or per-example predictions were added to Git.
- One-shot evaluation ran on the RTX 3080 Laptop GPU with Python 3.11.9,
  PyTorch 2.6.0+cu124, Transformers 5.6.2, NumPy 2.4.6, Pillow 10.4.0, and
  PyAV 18.1.0. Wall time was 3.158 seconds; peak allocated VRAM was 49,005,056
  bytes. This was inference only; no cloud compute or cost.
- The Orbitune process PID 167772 remained present after the evaluation. No
  process was stopped or modified.
- The fixed preflight record SHA-256 is
  `8a0c602cce2647c9d337963f4656a38b2d67113ef88c35d5a351e00e0a927559`.
  Target sample config/records/order SHA-256 values are
  `f7b4ca30c664b16ce025ea335c69a384e65f11461469bf26cde69d8e2043669d`,
  `82523e12d17440bad070f563136d7bf97845d0e1b31dc64e06d6cbb0291db743`, and
  `3d25157a3d21c6c292484c3da42582ff97830cd76ebaf054ac4f65189629f724`.
  The frozen feature cache SHA-256 is
  `a7f6fe277808b142c86e4c450807c88ea1715f9a13ecde47f1e155fde08bd7e3`.
  The source train/validation feature-and-target archive used to derive
  train-only normalization has SHA-256
  `4e7761ad2b8b4866a7b2f4c05ba51612fae9662601231387cd44426ba1332815`; only
  the 5,597 rows marked `train` contributed to the statistics.
- Checkpoint SHA-256: multi-task
  `790184eaf6191541f0630ac9bb3cf08bff71b82c10fea36c37d82f9f9ffeae24`;
  action-only
  `123b8ebdea101c5a2223c7758433342866bdfd38fe6b30a76dec829d4f96967f`.
- The target evaluation runtime result SHA-256 is
  `d92ae449783f34728df3527f23fb0456f7a94d5c25f5d22b9753dbd3607828c2`;
  target-prediction SHA-256 is
  `b6aaffb9879ddf9fc7298a3b1a81f74aa693a6f0ca209daf46b6d44a896072cb`;
  per-scene metrics SHA-256 is
  `52adf11b85d5486cb5d56b378bec9b3b0aa398bae14b022a5eeac85055b276ca`;
  per-episode metrics SHA-256 is
  `e50ff618f67c5e5db39175086b90009f7957a48ebab5cb6f2218736a75921c25`.

Run the fixed command only to reproduce the already-exposed result; do not use
this target set for tuning or candidate selection:

```powershell
python -m scripts.pretrained_reuse.evaluate_robocasa_target_human `
  --target-samples C:\CodexArtifacts\pretrained-reuse-r2\robocasa-target-human-holdout-20261130-attempt-01\preprocessing\samples `
  --target-features C:\CodexArtifacts\pretrained-reuse-r2\robocasa-target-human-holdout-20261130-attempt-01\preprocessing\features `
  --target-audit C:\CodexArtifacts\pretrained-reuse-r2\robocasa-target-human-holdout-20261130-attempt-01\target-audit.json `
  --pretraining-samples C:\CodexArtifacts\pretrained-reuse-r2\robocasa-multitask-samples-20261130-attempt-01 `
  --source-run C:\CodexArtifacts\pretrained-reuse-r2\robocasa-multitask-shared-branches-20261130-attempt-01 `
  --output C:\CodexArtifacts\pretrained-reuse-r2\robocasa-target-human-holdout-20261130-attempt-01\evaluation `
  --device cuda --batch-size 64
```

## Decision for the research plan

Do not add another fusion layer or a larger audio/video branch on the basis of
this result. The human target is scene-disjoint and contains all available
episodes, but its labels answer only “what action did a demonstrator take at
this frame?” The current data do not establish a decision target that requires
video, nor do they demonstrate calibrated option probabilities. Prioritize a
rights-cleared dataset with independently meaningful task outcomes or choices,
scene/person/source grouping, and an explicit test that visual evidence is
needed. Keep this target result fixed and exposed; it is not a sealed audit.

The broader R0–R8 gates remain open. No shared-Lens merge, model promotion,
quantization, or product-quality claim follows from this one task.
