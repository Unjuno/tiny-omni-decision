# RoboCasa365 TRAIN instruction support audit — 2026-12-08

## Finding

The action corpus exposes a usable natural-language task-description channel:
all annotation IDs referenced by the selected 1,700 TRAIN episodes resolve to
the pinned task text, and every episode has exactly one description ID. The
support is highly uneven, however. TRAIN contains 463 distinct descriptions
across 40 task directories; 321 descriptions occur in only one episode and one
layout/style group. This is evidence that the eventual readout must consume the
actual instruction text if it is meant to act on object-specific commands. It
also shows that text-to-action generalization is data-limited for many command
variants. No text model or Decision model was evaluated.

## Scope

- Source revision: `522e4ffa3bb9d9729f79b241c65fc9e589f2659c` of NVIDIA
  PhysicalAI RoboCasa365 Kitchen Demos (CC BY 4.0, per the
  [official dataset card](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Manipulation-Kitchen-Demos)).
- Exact cohort: the existing seed-17 40-task selection; only its frozen TRAIN
  groups and already downloaded TRAIN Parquet action rows were read.
- The audit fetched 40 small pinned `meta/tasks.jsonl` files and checked
  `task_index`, `annotation.human.task_name`, and
  `annotation.human.task_description` IDs for all 1,700 TRAIN episodes.
- All 40 task lists resolved every observed TRAIN ID. The 1,700 episodes cover
  805 TRAIN groups and 1,564,992 rows. Each has one description ID; no episode
  had multiple description IDs.
- Validation instruction/target values, video payloads, models, and GPU were
  not read or used. Validation remains 202 groups (5–15 per task), below the
  200-independent-group requirement per task for a provisional PASS.

## Support profile

| Measure | Result |
| --- | ---: |
| Selected tasks | 40 |
| TRAIN episodes / groups | 1,700 / 805 |
| TRAIN rows | 1,564,992 |
| Instruction metadata files | 40 |
| Referenced instruction IDs / distinct text strings | 463 / 463 |
| Instructions in exactly one episode and one group | 321 (69.3%) |
| Episodes with one mapped description ID | 1,700 / 1,700 |
| Annotation IDs unresolved against the task list | 0 |

The task description is not interchangeable with the dataset's coarse task
name. For example, `CloseDrawer` has both “Close the right drawer.” and “Close
the left drawer.”; `CreateChildFriendlyFridge` has 40 distinct observed
object-specific instructions in 44 TRAIN episodes. Several composite tasks
also have many one-episode object combinations. These cases require the model
to ground text against state/video rather than memorize the coarse task ID.

Because descriptions are condition inputs, their repetition across independent
scene groups is not automatically answer leakage. But a scene-group split alone
does not measure performance on unseen instruction combinations. A future
evaluation should preserve the primary group split and add a separately
reported instruction-composition stress condition, with IDs and scene groups
frozen before fitting. The current audit did not read validation descriptions,
so it does not establish whether those prompts are known or novel.

## Consequence for Path A

The source has a concrete video/state/action path and a text instruction
channel, but it has no audio. It can support a bounded text + video + sensor
exploratory task, not the four-modality Omni product claim. Before fitting,
freeze the action component, time horizon, supplied option vocabulary, and
whether the target is the same-frame control or a future control. Compare
text-only/task-name-only, state-only, video-only, and fused controls under the
same scene-group IDs; report per-task metrics and instruction-frequency bands.
Because task-level validation groups are sparse and instructions are mostly
singletons, any resulting score would remain exploratory and low-power.

## Reproduction

- Source code base commit: `762d6d59435b021b4d709531cab73d0a6bd1fef8`.
- External TRAIN-only result:
  `C:/CodexArtifacts/pretrained-reuse-r2-local/robocasa365-train-task-instruction-audit-20261208-attempt-02/result.json`, SHA-256
  `207c82dd9fa3458b3f9f7f96ab2eb3fabd382335026a688bb6371e1b452f49a7`.
- Script/test:
  `scripts/pretrained_reuse/audit_robocasa_train_task_instructions.py`,
  `tests/test_audit_robocasa_train_task_instructions.py`.
- CPU-only, no validation/media read, no model/GPU; focused tests: 5 passed;
  Ruff: passed.
- Machine-readable receipt:
  `manifests/pretrained_reuse/robocasa365-train-instruction-support-20261208.json`.
