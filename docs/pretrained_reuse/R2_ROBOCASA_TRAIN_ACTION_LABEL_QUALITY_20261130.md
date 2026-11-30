# RoboCasa TRAIN action-label quality audit — 2026-11-30

## Result and scope

This CPU-only, train-only audit inspects action/state Parquet rows from the three pinned RoboCasa human-pretraining archives. It measures target distribution and temporal repetition before another model or feedback experiment. It does not decode video, load a model, score validation, train, select a checkpoint, or access a sealed audit. Validation contributes only scene/episode counts from the immutable split manifest; **no validation Parquet is opened**.

The audit covers 315 episodes and 285 scene groups in the frozen manifest (228 train, 57 development-validation; zero scene groups cross splits). It reads only the 251 TRAIN episodes: 83 PickPlaceCounterToCabinet, 79 PrepareCoffee, and 89 PrepareDishwasher. Action targets follow the existing Path A sampler: the action at 20 Hz query frames starting at frame 60, with one-second spacing and a one-second future target. These are continuous 12-value human demonstration actions, not supplied-option decision labels or verified task-success labels.

## Data integrity and reproduction

Source: official `robocasa/robocasa` revision `e1e5355827e76b937255d252d053017e9a225bbd`; source README declares the human-demo datasets/assets CC BY 4.0. This report makes no redistribution or per-object rights claim.

| Archive | Bytes | SHA-256 |
|---|---:|---|
| PrepareCoffee | 232,806,400 | `d140b24618542291a2662269eb05ec2fc2919959ba3ea73fce51d1c867cdfd93` |
| PickPlaceCounterToCabinet | 101,980,160 | `505319a18432c186f6f7d20b1e75771c84b2019a5efd7c2c5de6446f4c54fe78` |
| PrepareDishwasher | 242,462,720 | `4d188f71d82c1b09a6e46cb8fa4458dbacb8c484ae1260b48d580b58d5fcfe54` |

Frozen scene-split hash: `439eede7bc72f36dd08bdb81da30a50284f18cc535f152dafc82602127797228`; manifest file SHA-256: `67d8d6d65680b09ac3d06b346d71f8f843a57ac80e739ddba2a5268ec4c4061f`.

The authoritative aggregate receipt is `docs/pretrained_reuse/R2_ROBOCASA_TRAIN_ACTION_LABEL_QUALITY_20261130.json`; its SHA-256 is `69fb7838b4bd1ce68e4ad3ae08af97b971cf50eab55965536eb98518cf56e364`. The audit script SHA-256 is `a58510b0502824ddf4d65c673cff97926a6cbbc13c5c1c76dca0146c93789382`. Local Python 3.11.9, NumPy 2.4.6, PyArrow 25.0.1; CUDA was hidden. Wall time was not instrumented. No GPU or cloud compute was used.

Reproduction from repository root (writes only to a new output directory):

```powershell
$env:CUDA_VISIBLE_DEVICES=''
python -m scripts.pretrained_reuse.audit_robocasa_pretrain_action_labels `
  --manifest manifests/pretrained_reuse/robocasa-multitask-scene-split-20261130.json `
  --archive 'PrepareCoffee=C:\CodexArtifacts\pretrained-reuse-r2\robocasa-preparecoffee-20261130-attempt-01\preparecoffee-pretrain-human.tar' `
  --archive 'PickPlaceCounterToCabinet=C:\CodexArtifacts\pretrained-reuse-r2\robocasa-multitask-pretrain-20261130-attempt-01\pickplace-counter-to-cabinet-pretrain-human.tar' `
  --archive 'PrepareDishwasher=C:\CodexArtifacts\pretrained-reuse-r2\robocasa-multitask-pretrain-20261130-attempt-01\prepare-dishwasher-pretrain-human.tar' `
  --output D:\CodexArtifacts\pretrained-reuse-r2\robocasa-train-action-label-audit-20261130-attempt-06\result.json
```

Use a new output path because the audit refuses to overwrite an existing result; the authoritative run is attempt-05 described above.

Attempt 01 initially read validation Parquet rows and is explicitly marked `SUPERSEDED_INVALID_SCOPE` in its external folder. It was not used for model selection. Attempts 02–04 are preserved with supersession notes as train-only implementation refinements; attempt 05 is authoritative. One attempt-05 invocation used a malformed manifest path and failed before opening the file; the successful rerun above produced the recorded receipt.

## Findings on the sampled TRAIN action targets

The upstream `modality.json` maps action dimensions 0–3 to `base_motion`, 4 to `control_mode`, 5–7 to `end_effector_position`, 8–10 to `end_effector_rotation`, and 11 to `gripper_close`.

| Task | TRAIN episodes / scene groups | 1 Hz action targets | base-motion dims 0/1/2 exactly zero | dim 3 constant | `control_mode=+1` | `gripper_close=+1` |
|---|---:|---:|---:|---:|---:|---:|
| PickPlaceCounterToCabinet | 83 / 81 | 637 | 636/637 each (99.84%) | 637/637 | 1/637 (0.16%) | 428/637 (67.19%) |
| PrepareCoffee | 79 / 75 | 2,853 | 99.12% / 99.19% / 99.30% | 2,853/2,853 | 27/2,853 (0.95%) | 1,260/2,853 (44.16%) |
| PrepareDishwasher | 89 / 88 | 2,107 | 96.87% / 96.25% / 96.06% | 2,107/2,107 | 96/2,107 (4.56%) | 286/2,107 (13.57%) |

The base-motion dimensions are mostly zero for these fixed-kitchen tasks. The control-mode and gripper dimensions are two-valued endpoints (`−1/+1`), rather than continuous outputs; the control-mode positive class is especially rare in PickPlace. Endpoint saturation here is not automatically a defect: those dimensions have discrete semantics and should not be interpreted as ordinary continuous regression targets. The frozen report also records channel-wise means, variances, distinct-value counts, endpoint rates, temporal transitions, and full-vector repetition counts.

At 20 Hz, adjacent full action vectors are identical in 68/18,626 PickPlace pairs, 2,447/62,675 Coffee pairs, and 449/48,380 Dishwasher pairs. In the one-second sampled targets, the corresponding counts are 0/636, 4/2,852, and 0/2,106. Samples remain clustered within episodes/scenes even where exact adjacent vectors differ; 20 Hz row counts must not be treated as independent observations.

PrepareCoffee alone has the publisher's simulator-derived stage labels: 2,853 sampled TRAIN labels and 237 within-episode stage transitions across 79 train episodes. These are not human correctness judgments and encode a largely fixed task progression. The other two tasks have no such stage target.

## Decision for subsequent model work

This is evidence of **task-specific target imbalance and target-type mismatch**, not proof that the pretrained representations or model architecture are incapable. A scalar macro MAE can look good when some action dimensions are constant or near zero; a decision model that must return calibrated probabilities needs a frozen, train-derived action-option set and an explicit mapping from demonstrated actions to options. Continuous motion, discrete control mode, and gripper state should be evaluated separately, with task/scene-level metrics and meaningful frequency baselines. Any option construction must be train-only, and no already exposed validation scene may be reused as a blind quality claim.

RoboCasa remains a narrow video/state/instruction robotics probe, with no audio and no broad decision-quality target. This audit does not qualify it as the Omni task battery or justify BERT/Lens/merging work. Before another fit, define the operational candidate actions and task-success semantics, then obtain a fresh independent scene evaluation or keep the result explicitly developmental.

Focused tests: `tests/test_audit_robocasa_pretrain_action_labels.py` (5 passed; includes a guard that validation Parquet is never loaded); Ruff and formatting pass. Full suite is to be run before commit.
