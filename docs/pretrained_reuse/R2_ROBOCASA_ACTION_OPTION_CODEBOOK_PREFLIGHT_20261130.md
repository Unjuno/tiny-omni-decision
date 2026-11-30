# RoboCasa action-option codebook preflight — 2026-11-30

## Scope and result

This is a CPU-only, train-only feasibility probe for turning the frozen RoboCasa continuous action targets into a small fixed set of candidate-action prototypes. It is not a trained policy, model Accuracy, calibrated option probability, task-success result, or evidence for broad multimodal quality. No model/video was loaded or decoded; no training, GPU use, validation-row read, sealed-audit access, or checkpoint selection occurred. Validation records were consulted only through the frozen split manifest to enforce group separation; only TRAIN Parquet episodes were opened.

The script read 5,597 one-second action targets from 251 train episodes and 228 scene groups in the three pinned task archives. Five deterministic folds were assigned by scene group (seed 17). For each fold, action scaling and joint prototypes were fit on the other four TRAIN folds; held-out TRAIN-fold rows were assigned to nearest prototypes. Candidate counts 4, 8, and 16 were fixed before running. The feature vector uses 11 active dimensions (base motion 0–2, end-effector pose 5–10, control mode 4, and gripper 11); constant channel 3 is excluded. Per-task figures below describe the pooled-across-task prototypes' fold behavior, not a selected action bank.

## Out-of-fold descriptive results

“Prior Accuracy” is the held-out fraction of the most frequent nearest-prototype label in that task/fold. “Prior NLL” scores these unsupervised nearest-prototype assignments using the corresponding training-fold prototype frequencies with add-one smoothing. Neither is a model's prediction score or action correctness.

| Task | Options | OOF rows | Prior Accuracy | Prior NLL | Continuous action MAE | Control-mode sign agreement | Gripper sign agreement |
|---|---:|---:|---:|---:|---:|---:|---:|
| PickPlaceCounterToCabinet | 4 | 637 | 0.6436 | 1.0599 | 0.1316 | 0.9984 | 0.3281 |
| PickPlaceCounterToCabinet | 8 | 637 | 0.4757 | 1.7359 | 0.1285 | 0.9984 | 0.3595 |
| PickPlaceCounterToCabinet | 16 | 637 | 0.2575 | 2.5016 | 0.1220 | 0.9984 | 0.5369 |
| PrepareCoffee | 4 | 2,853 | 0.9243 | 0.3695 | 0.0474 | 0.9905 | 0.5584 |
| PrepareCoffee | 8 | 2,853 | 0.7638 | 0.9032 | 0.0472 | 0.9905 | 0.5580 |
| PrepareCoffee | 16 | 2,853 | 0.4487 | 1.6373 | 0.0446 | 0.9905 | 0.7757 |
| PrepareDishwasher | 4 | 2,107 | 0.7067 | 0.9438 | 0.1173 | 0.9544 | 0.8643 |
| PrepareDishwasher | 8 | 2,107 | 0.4869 | 1.7000 | 0.1093 | 0.9544 | 0.8529 |
| PrepareDishwasher | 16 | 2,107 | 0.3654 | 2.4360 | 0.1014 | 0.9544 | 0.8757 |

At 16 prototypes, some scene folds had prototype IDs absent from the held-out fold or absent from the fitting fold's nearest-label assignments: PickPlace had 1–3 held-fold empty options, Coffee had 6 in every fold, and Dishwasher had 0–1. This is a warning about finite-sample support and prototype-ID stability, not evidence that a learned policy would fail. Four prototypes lower reconstruction error less than larger banks but yield concentrated nearest-label distributions, especially on Coffee. The tasks have visibly different action distributions, so one pooled codebook is not justified as a universal candidate set.

## Decision and next evidence needed

This probe confirms the data can be numerically quantized, but does not establish that the prototypes are meaningful, safe, or useful options. Do not train or claim a Decision model from these pseudo-labels. First define task-specific action semantics and executable success/validity checks; separate discrete control/gripper decisions from continuous motion; specify how users supply candidate actions; and obtain an independent, rights-cleared scene cohort. If those criteria are established, compare a task-specific codebook against meaningful human-defined options and a simple behavioral baseline before fitting a representation model. Do not use the already exposed development validation as a blind claim.

## Reproduction and artifacts

Source commit: `6d7fd906941dced3a10992e8c2f46bf18062bfd7`; source revision: RoboCasa `e1e5355827e76b937255d252d053017e9a225bbd`. The split manifest and archive SHA-256 receipts are documented in [the TRAIN label audit](R2_ROBOCASA_TRAIN_ACTION_LABEL_QUALITY_20261130.md). All three archive receipts were checked before reading. CPU environment: Python 3.11.9, NumPy 2.4.6, PyArrow 25.0.1; `CUDA_VISIBLE_DEVICES=''`. No GPU/cloud cost. Output was written to a new external directory; C: had about 19.63 GiB free after the run.

```powershell
$env:CUDA_VISIBLE_DEVICES=''
python -m scripts.pretrained_reuse.preflight_robocasa_action_option_codebooks `
  --manifest manifests/pretrained_reuse/robocasa-multitask-scene-split-20261130.json `
  --archive 'PrepareCoffee=C:\CodexArtifacts\pretrained-reuse-r2\robocasa-preparecoffee-20261130-attempt-01\preparecoffee-pretrain-human.tar' `
  --archive 'PickPlaceCounterToCabinet=C:\CodexArtifacts\pretrained-reuse-r2\robocasa-multitask-pretrain-20261130-attempt-01\pickplace-counter-to-cabinet-pretrain-human.tar' `
  --archive 'PrepareDishwasher=C:\CodexArtifacts\pretrained-reuse-r2\robocasa-multitask-pretrain-20261130-attempt-01\prepare-dishwasher-pretrain-human.tar' `
  --output D:\CodexArtifacts\pretrained-reuse-r2\robocasa-action-option-codebook-20261130-attempt-02\result.json
```

Machine receipt: `D:\CodexArtifacts\pretrained-reuse-r2\robocasa-action-option-codebook-20261130-attempt-02\result.json`, SHA-256 `63e0cb2e1883da502742641c53992e4b0d4d6280f6b1989b898f63dd0937c557`. Script SHA-256: `eb32785ad2a63c017feb2786fa396cdd123d59ab790dacdc81d36fd9719151e5`. The first run is retained at attempt-01; attempt-02 refreshes the embedded script hash after a wording-only scope clarification. Tests exercise deterministic group folds, fit-only scaling, duplicate-vector handling, and a guard proving validation Parquet is not opened.
