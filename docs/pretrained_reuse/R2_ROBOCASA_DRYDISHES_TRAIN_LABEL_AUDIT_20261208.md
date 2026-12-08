# RoboCasa365 DryDishes TRAIN-label audit — 2026-12-08

## Decision

The pinned `DryDishes` PRETRAIN data has mechanically valid labels for a
short-horizon video/state-to-action task, but the selected task alone is too
small for a reliable high-quality Decision evaluation. Keep it as a data
candidate; **do not fit or report a task-quality score from this split yet**.
It has 38 fresh TRAIN group IDs and 14 validation group IDs. The validation
labels and payloads were not read.

## Source, license, and frozen split

- Dataset: `nvidia/PhysicalAI-Robotics-Manipulation-Kitchen-Demos`
- Revision: `522e4ffa3bb9d9729f79b241c65fc9e589f2659c`
- Task: `pretrain/composite/DryDishes/20250714`
- Source card license tag: CC BY 4.0 on the official [dataset card](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Manipulation-Kitchen-Demos).
- The seed-17 global layout/style group split was frozen before loading any
  action values. The combined split receipt is SHA-256
  `c858c096f324e97acf5096a4b374eb87010a9ff0d8148de06943208560d7844a`.
- Only 40 episode Parquet files whose `layout_id:style_id` belonged to the
  frozen TRAIN groups were fetched. Fifty candidate episodes in prior or
  reserved groups were excluded; 15 validation episodes were left unopened.

The task was chosen from the preselected task list by its household
multi-step action meaning, before looking at its action values. Its
validation-group count (14) was already known from the metadata-only split;
this is a development data-quality inspection, not a blind evaluation.

## What the TRAIN data contains

The 40 TRAIN episodes contain 30,094 rows at 20 Hz and 4,621,499 Parquet
bytes. Their episode lengths range from 546 to 1,328 frames, with a median of
729. Every selected action and state value is finite; timestamps and frame
indices increase strictly within each episode. No video or image payload was
downloaded or decoded.

Each observation has 16 proprioceptive values and each action has 12 values.
The action schema is typed rather than a flat continuous vector:

| Action component | Observed TRAIN support |
|---|---|
| `base_motion[0:4]` | All four dimensions constant at zero |
| `control_mode[4]` | Constant at −1 for all 30,094 frames |
| `end_effector_position[5:8]` | Finite, varying continuous values |
| `end_effector_rotation[8:11]` | Finite, varying continuous values |
| `gripper_close[11]` | Both command values, −1: 17,980 (59.74%); +1: 12,114 (40.26%) |

The gripper command changes 160 times within the 40 TRAIN episodes, and every
episode contains both values. This supports a candidate binary output over
the signed gripper command. It does not yet establish human-facing
calibration, task success, or perception quality. Treating all 12 dimensions
with one MSE/Smooth-L1 objective would also misrepresent the categorical and
binary parts of the action schema.

The selected rows map to one task instruction describing picking a cup and
bowl from the sink and placing them on a counter to dry. This is one fixed
instruction context, so it cannot test generalization to new text conditions.
The task provides three RGB camera streams at 256×256 and 20 Hz, with no audio;
the streams were not read. A video-plus-proprioception gripper Decision is a
plausible Path A probe, but this candidate does not cover the broader audio,
image, or text product requirements.

## Why it is not ready for quality evaluation

The frozen validation has only 14 independent layout/style groups (15
episodes). It is far below the roadmap's provisional 200-group floor for a
temporal evaluation. Although the full 40-task identity inventory has 202
global validation groups, it has only 5–15 validation groups per task and
label support has not been inspected across that task mix. The `layout_id` ×
`style_id` key is a conservative grouping proxy, not a publisher-provided
unique scene identifier.

This audit is about target validity and support, not model quality: no model
or checkpoint was loaded, no features were extracted, no fit or evaluation
was run, no sealed/audit/target data was accessed, and no GPU was used.

## Next data gate

Before fitting, audit the same typed action fields in the remaining selected
TRAIN task rows and decide whether a pooled binary `gripper_close` Decision,
conditioned on the task instruction and current video/state, is a coherent
task across them. Use TRAIN only to check label semantics, class balance,
transition count, and missingness. Preserve the existing frozen split; if the
task mix does not provide a clear common target or the held-out support is
inadequate, reject this source for that Decision task. Do not convert
continuous action regression into a classification-accuracy claim.

## Reproduction and retained artifacts

The retrieval and audit are reproducible with
[`audit_robocasa_train_action_quality.py`](../../scripts/pretrained_reuse/audit_robocasa_train_action_quality.py)
and the typed-action re-summary with
[`summarize_robocasa_train_action_modes.py`](../../scripts/pretrained_reuse/summarize_robocasa_train_action_modes.py).
Both refuse to overwrite an existing attempt or summary and verify the
retained TRAIN Parquet hashes before re-summarizing. The raw files and results
remain outside Git under
`D:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-drydishes-train-label-audit-20261208-attempt-03\`;
the receipt binds the exact hashes. Validation examples are not present in
that directory.
