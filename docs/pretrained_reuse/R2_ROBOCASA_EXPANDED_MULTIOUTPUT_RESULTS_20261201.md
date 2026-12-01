# R2 RoboCasa expanded frozen-feature multi-output results (2026-12-01)

## Question and protocol

Does a small shared representation with task-specific outputs benefit from
cross-attention and multiple supervised targets on a broader RoboCasa cohort?
The experiment compared a late-fusion multi-output readout, a matched
cross-attention multi-output readout, and a cross-attention action-only
control. Each used seed 17, the same frozen samples, same feature cache, same
scene split, same optimization code and validation IDs. The multi-output arms
trained action imitation, future proprioceptive state, simulator stage where
present, and the next aligned DINO visual feature. The action-only arm trained
only continuous action imitation.

This is development validation on robot demonstration data, not a supplied-
option Decision test. It has no speech, drawing, audio, or external human
outcome target. No sealed audit or target archive was loaded. Product promotion
is false in the run metadata.

Source commit: `1d6319dbf0313703ecb9a04d5c9c8b583ffc4139`. The run used the
stage-frozen feature cache SHA-256
`b6f1bbf6176bda0e8c0b9b7bc77f7eb4c3cc62cf27521d654f4c1259089445fd`, sample
config SHA-256
`7439580ea9f2d8d5f5eb00775538fcb936138f6160bfb7bfb81c12175c5854af`, records
SHA-256
`ab2f026862794c229b83d2d9459e20be27a1fdfaa0cb801db13838b80d67330a`, and
split hash `49335e3cd50a7a4fb24e525099e702f9e9e91934ce66bf1933ce5698ea27302d`.
The effective run config SHA-256 is
`afe0dc48ea7e62de931f07c9488b5c76347e781c4606cc31a3c57290b7153a43`, the
fit runner SHA-256 recorded at run time is
`fe94a19b94c2a2696c487ae8a26fd081435052b62cb19985743af99bea7dc7a3`, and
the model source SHA-256 recorded at run time is
`30c29cd5680172984766ef63e84ae4fe1290e4e9d7fad23500ab4e0ea6a6693b`.
The recorded command was:

```powershell
python -m scripts.pretrained_reuse.fit_robocasa_multitask `
  --samples C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-expanded-stage-samples-20261201-attempt-01 `
  --features C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-expanded-stage-frozen-features-20261201-attempt-01 `
  --output C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-expanded-multitask-fit-20261201-attempt-01 `
  --device cpu
```

## Frozen encoders and compute

- DINOv2-small, revision `ed25f3a31f01632728cabb09d1542f84ab7b0056`,
  22,056,576 parameters, Apache-2.0, checkpoint SHA-256
  `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1`.
- MiniLM-L3, revision `4ca70771034acceecb2e72475f72050fcdde4ddc`,
  17,389,824 parameters, Apache-2.0, checkpoint SHA-256
  `cf1e4e2d420c664973037c3c73125d7a8fc69952495093ef8f50596f8943a433`.
- Frozen encoder total: 39,446,400 parameters. Trainable readout: 835,908
  late-fusion parameters or 918,852 cross-attention parameters (3.34 / 3.68
  MB FP32 tensor payload respectively).
- Feature extraction used a local NVIDIA RTX 3080 Laptop GPU and took 214.2 s;
  peak allocated VRAM was 362,429,952 bytes. Fit used CPU, Python 3.11.9,
  PyTorch 2.6.0+cu124, NumPy 2.4.6, Transformers 5.6.2, Pillow 10.4.0, and
  PyAV 18.1.0. Fit took 602.2 s and used no GPU (peak VRAM 0). No paid/cloud
  compute was used.

The full artifacts are in
`C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-expanded-multitask-fit-20261201-attempt-01\`.
Summary SHA-256: `a5794b2d0d7e2a7f7617124ca5cc9baca2aa222949b4d2d89399ca603980be44`.

## Selected validation results

The selector was minimum validation macro-task normalized action SmoothL1.
Best checkpoints were reloaded and exactly matched the saved validation
outputs.

| Arm | Trainable params | Best epoch / total epochs | Best update / total updates | Macro task action normalized MAE | Macro action Huber | Future-state Huber | Future-video normalized MSE | Stage accuracy / NLL / Brier / ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Late fusion, multi-output | 835,908 | 19 / 25 | 2,926 / 3,850 | 0.3478 | 0.1909 | 0.0774 | 0.6316 | 0.8787 / 0.7659 / 0.2216 / 0.1006 |
| Cross-attention, multi-output | 918,852 | 31 / 37 | 4,774 / 5,698 | 0.3249 | 0.1738 | 0.0557 | 0.6125 | 0.8810 / 0.7873 / 0.2155 / 0.1019 |
| Cross-attention, action-only | 918,852 | 20 / 26 | 3,080 / 4,004 | 0.3189 | 0.1743 | — | — | not trained |

The cross-attention multi-output arm improves the action normalized MAE over
late fusion by 0.0229, but the action-only cross-attention control is slightly
better (0.3189 vs 0.3249). Their action Huber scores are close. This does not
show that adding output branches improves the main action objective. Stage
accuracy is high but calibration is weak: the cross-attention multi-output
stage head has 98.25% mean confidence, NLL 0.787, and ECE 0.102. Stage results
are limited to two tasks and simulator-derived labels.

Best selected-to-final curves show modest late overfitting: cross-attention
multi-output action normalized MAE goes 0.3249 at epoch 31 to 0.3285 at epoch
37; late fusion goes 0.3478 at epoch 19 to 0.3539 at epoch 25. Train action
normalized MAE continues to be lower (0.2343 and 0.2737 at each final epoch),
so it is a descriptive fit/validation gap, not a fixed-example generalization
gap estimate. Cross-attention stage accuracy is 0.8810 at its selected epoch
and 0.8856 at the final epoch while calibration does not improve in lockstep.

## Data baselines and ablations

At best checkpoint, next-query normalized video-feature MSE was 0.6125 for
cross-attention and 0.6316 for late fusion. The same-scene previous-query
feature persistence baseline is 0.3673, and the train-mean baseline is 1.0065.
Per-task saved-prediction reconciliation gives cross-attention / persistence:

| Task | Targets | Learned MSE | Persistence MSE |
|---|---:|---:|---:|
| CloseBlenderLid | 301 | 0.5217 | 0.2920 |
| LoadDishwasher | 824 | 0.6245 | 0.2380 |
| NavigateKitchen | 401 | 0.7230 | 0.8553 |
| StirVegetables | 1,306 | 0.5807 | 0.3165 |

The learned visual predictor improves over persistence only on NavigateKitchen
among these four tasks; it remains worse on the other three. This is direct
evidence that the current video-target/task formulation or training signal
needs investigation before increasing model capacity. Persistence is a strong
data baseline and must remain in future comparisons.

On the selected cross-attention multi-output model, zeroing state increases
action normalized MAE from 0.3249 to 0.4604; zeroing text to 0.4100; zeroing
video to 0.4099. Shuffling video within task changes it to 0.3559; reversing
time changes it to 0.4953. These interventions indicate input sensitivity,
not causal necessity or robust multimodal complementarity. Stage Accuracy is
0.8824 with video zeroed, close to 0.8810 with full inputs; the stage target
does not establish video reliance.

Per-task cross-attention action normalized MAE is CloseBlenderLid 0.2732,
LoadDishwasher 0.3232, NavigateKitchen 0.3617, and StirVegetables 0.3415.
Action-only values are 0.2508, 0.3171, 0.3782, and 0.3295 respectively. The
action-only control wins on three of four tasks; multi-output wins on
NavigateKitchen. More output heads are not uniformly beneficial.

## Metric reconciliation

The original `result.json` contains an implementation error in the nested
`task_loss[*].future_video_mse` fields: each task was assigned the last task's
mask. Do not use those nested values. The top-level macro and
`task_metrics[*].future_video_normalized_mse` values were computed with the
correct masks. The corrected task values above were independently recomputed
from the saved per-example selected-checkpoint predictions, joined by sample
ID to the frozen records; no model was rerun and the original artifact was
not modified. Reconciliation JSON SHA-256:
`9f8a4ba683d878c0a28580817a1c7fd5c77c8a5e74a8b72d0f51d97a24b416fc` at
`C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-expanded-multitask-metric-reconciliation-20261201-attempt-01\future-video-per-task-reconciliation.json`.

The fit code now computes each task's future-video metric with an explicit
task mask, and a unit test covers that grouping. Future changes must keep
per-task prediction IDs and masks aligned and rerun saved prediction checks.

## Decision

This data-first experiment supports retaining frozen pretrained features and
keeping cross-attention as a small task-specific reference. It does not justify
expanding the model, adding PCGrad, adopting a shared universal decoder, or
claiming that multi-output training improves Decision quality. The action-only
readout slightly outperforms multi-output action MAE; future-video prediction
mostly loses to persistence; instruction/task composition and action channel
semantics remain important dataset limitations.

Keep these artifacts as development references only. Do not tune on the same
validation cohort again. The next useful work is a new rights-cleared cohort
with a frozen valid outcome/option contract, task/source-balanced support,
independent held-out scene groups, and a strong metadata/state/persistence
baseline. R2's synchronized four-modality Decision gate, 95–98% task-specific
quality, compact full-runtime package, and release conditions remain unmet.
