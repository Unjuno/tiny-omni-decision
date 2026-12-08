# RoboCasa365 reward / terminal-target support audit — 2026-12-08

## Finding

The frozen TRAIN Parquet cache has additional candidate outputs, but the
observed labels do not by themselves justify treating reward and termination
as independent cognitive capabilities. Across 1,700 demonstrations and
1,564,992 frames, `next.done` is true exactly once at the final frame of every
episode. `next.reward` is binary in the inspected TRAIN data: 27,723 positive
frames (1.77%) and 1,537,269 zero frames. Every episode has positive reward,
and its final frame has reward 1. The first positive reward appears late in
each trajectory (63.5%–99.6% of episode duration; median 98.1%).

This is compatible with an outcome/progress signal, but its semantic meaning
and whether each positive frame marks success, subtask completion, or another
reward rule are not established by this audit. The terminal flag is an episode
boundary label and would be an especially weak standalone auxiliary objective.
Do not present either as independently verified task success or as proof that
additional loss branches improve a shared representation.

## Scope and integrity

- Source: NVIDIA PhysicalAI RoboCasa365 Kitchen Demos, revision
  `522e4ffa3bb9d9729f79b241c65fc9e589f2659c`, declared CC BY 4.0. The source
  card describes the collection as human-teleoperated demonstrations and
  documents LeRobot trajectories; it does not define the semantics of these
  reward values: [pinned source card](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Manipulation-Kitchen-Demos/tree/522e4ffa3bb9d9729f79b241c65fc9e589f2659c).
- Exactly the existing 1,700 TRAIN-only Parquet files from the frozen 40-task
  seed-17 cohort were read. Every file SHA-256 and row count matched its prior
  action-audit receipt. No validation or reserved/prior labels were opened.
- Only `next.reward` and `next.done` were read from Parquet. No model, image,
  video, training, checkpoint selection, or GPU was used.
- The report is a support/structure audit, not an evaluation of reward
  correctness or model quality.

## Measured support

| Signal | TRAIN observation |
| --- | ---: |
| Episodes / groups / tasks | 1,700 / 805 / 40 |
| Frames | 1,564,992 |
| `next.reward == 1` | 27,723 (1.77%) |
| `next.reward == 0` | 1,537,269 (98.23%) |
| `next.reward < 0` or other observed values | 0 |
| Episodes with at least one positive reward | 1,700 / 1,700 |
| Episodes with final-frame reward 1 | 1,700 / 1,700 |
| Episodes with `next.done` only on final frame | 1,700 / 1,700 |
| First positive reward position / episode duration | min 63.5%, median 98.1%, max 99.6% |

Every one of the 40 tasks has positive-reward episodes; each task's entire
selected episode set has at least 34 and at most 51 episodes. This is not
evidence of independent success-label support: all selected records are
demonstrations, and the group proxy remains `layout_id:style_id`.

## Consequence for the multi-output proposal

The current file provides aligned RGB, proprioception, language instruction,
and action trajectories. The action vector itself has semantically distinct
components (continuous motion/pose, categorical control mode, binary gripper)
and should use type-appropriate losses if fitted. Reward and done could be
additional targets only after their task semantics and evaluation protocol
are fixed. In particular:

- `done` should not be counted as an independent output capability when it
  merely marks the final row of every demonstration.
- A reward head must be compared with a late-trajectory / time-to-end baseline
  and scored by held-out scene groups; otherwise the model may learn episode
  position or demonstration structure rather than reusable outcome knowledge.
- The existing five-task future-state auxiliary loss worsened action error.
  This reward/done audit does not overturn that result or justify adding heads
  by default.
- RoboCasa has no audio and no supplied-option probability labels. Even a
  successful action/outcome probe would remain a narrow video + sensor + task
  instruction result, not general Omni Decision quality.

The dataset is therefore useful for a carefully bounded typed-action / outcome
diagnostic, but this audit alone does not admit a new training run. Before
fitting, freeze a target contract, baselines, sampling, and an evaluation plan
that does not tune repeatedly on the current sparse per-task validation
groups. Prefer independently labeled or mechanically defined outcomes whose
meaning can be verified over merely adding more target columns.

## Reproduction and attempts

- Auditor: `scripts/pretrained_reuse/audit_robocasa365_multitask_outcome_support.py`.
- Focused CPU tests: `tests/test_audit_robocasa365_multitask_outcome_support.py`.
- Final read-only result: `D:/CodexArtifacts/pretrained-reuse-r2-local/robocasa365-reward-done-support-audit-20261208-attempt-05/report.json`, SHA-256 `fb8bb26cfdff09ca719c2b48b34b5114c3835d794e5c99bfa2d75328096c907e`.
- Earlier attempt directories remain preserved. Attempt 02 had a reporting-only double count of the final-frame reward boolean; it is invalid for aggregate counts. Attempt 05 is the corrected result with reward-value histograms and all receipt hashes checked.
- Tests: 6 passed; Ruff passed. No source Parquet, run, checkpoint, or prior artifact was changed.

## Admission decision

`NOT_ADMITTED_FOR_NEW_FIT_FROM_THIS_AUDIT_ALONE`. The label support is
real and broad enough to motivate a small data-contract study, but reward
semantics, demonstrated-task success quality, group identity, and validation
power remain unresolved. Keep the product objective and R0–R8 quality gates
unchanged.
