# RoboCasa365 multi-task TRAIN action support audit — 2026-12-08

## Decision

The frozen 40-task sample has substantial, finite action data, but a pooled
gripper label is task-dependent. Treat task/instruction identity as required
input for a future action readout, and report task-macro as well as frame-level
metrics. This audit does **not** admit the candidate for fitting or establish
model quality: the frozen validation allocation is only 5–15 groups per task,
with 202 groups across the 40-task sample, and video/image payloads have not
been inspected.

## Scope and protected data

- Source: NVIDIA PhysicalAI RoboCasa365 Kitchen Demos, fixed revision
  `522e4ffa3bb9d9729f79b241c65fc9e589f2659c` (CC BY 4.0; see the
  [official dataset card](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Manipulation-Kitchen-Demos)).
- Selection and split: the seed-17, 40-task inventory and global group-first
  split from the pinned input manifests. The audit read only the 1,700 selected
  TRAIN episode parquet files from 40 PRETRAIN task/version directories.
- The 805 TRAIN and 202 validation group IDs were disjoint. Validation
  parquet/labels and prior/reserved episode labels were not opened. The audit
  has `validation_payloads_read=false` in its machine result.
- No image/video payload, model, GPU, or training run was used. These are
  sensor/action support statistics, not video-input or Decision accuracy.
- Each of the 1,700 selected episode paths exists at the pinned revision,
  verified via 40 targeted Hub directory listings. The initial attempt used an
  incorrect 100-episode chunk assumption; actual exported parquet paths use
  1,000-episode chunks. The attempt failed on HTTP 404 after 33 episodes and
  is preserved as a partial, non-result directory. The corrected mapping is
  covered at episode IDs 999/1000. Targeted Hub file listings confirmed all
  1,700 corrected expected paths exist. The 33 reused files from the partial
  attempt each matched their pinned LFS SHA-256 and file size exactly.

## Observed TRAIN support

| Measure | Result |
| --- | ---: |
| Selected tasks | 40 |
| Episodes | 1,700 |
| Unique layout/style groups | 805 |
| Frames | 1,564,992 |
| Parquet bytes | 240,540,635 |
| Finite action values | 18,779,904 / 18,779,904 |
| Strictly increasing timestamps / frame indices | 1,700 / 1,700 each |
| Frames with nonzero base-motion component (action[0:4]) | 716,855 |
| Control mode action[4] | -1: 1,259,306; +1: 305,686 |
| Gripper action[11] | -1: 899,778 (57.49%); +1: 665,214 (42.51%); zero: 0 |
| Episodes containing both gripper values | 1,489 / 1,700 |
| Within-episode gripper sign transitions | 6,127 |

Thirty-six of the 40 tasks contain both gripper signs in TRAIN. Four atomic
tasks are negative-only in this sample: `CloseDrawer`, `StartCoffeeMachine`,
`TurnOffSinkFaucet`, and `TurnOnBlender`. No task is positive-only. Episode
counts range from 34 to 51 per task; distinct TRAIN groups range from 32 to 50
per task. Full per-task/per-episode counts and parquet hashes are in the
machine result.

These counts expose a data-design issue: millions of adjacent frames are not
millions of independent examples, and the pooled class balance hides
task-specific command support. A state/action model trained without the task
instruction or task identity would see commands with different task contexts
collapsed together. Any admitted Path A dataset should condition on task text,
split and bootstrap by the frozen group identity, sample/balance at task and
group level, and report task-macro scores. The current validation group count
does not support a high-confidence 40-task quality claim.

## Reproduction and artifacts

- Source code base commit: `17c927609f2a8ddebbad0570b4f53e75bac4d811`.
- Audit command used the fixed group inventory, two group-row receipts, the
  pinned action-schema result, and `--workers 8`; the corrected run is attempt
  02. It reused only matching TRAIN parquet files from the preserved failed
  attempt 01. No validation file was reused or fetched.
- Audit code and tests:
  `scripts/pretrained_reuse/audit_robocasa_multitask_train_action_support.py`
  and `tests/test_audit_robocasa_multitask_train_action_support.py`.
- Focused CPU tests: 4 passed. Ruff: passed.
- Result: `D:/CodexArtifacts/pretrained-reuse-r2-local/robocasa365-multitask-train-action-audit-20261208-attempt-02/result.json`, SHA-256
  `f59bce9e39a91a5c58fd08f6822fe668c0d7e738e0e811829d14f90b091625cb`.
- Parquet inventory: 1,700 files, 240,540,635 bytes; deterministic inventory
  SHA-256 `9f936e634cdba03a458f203e1addc165a221d00cadb7c28edac24052b641b35c`.
- The external result contains source/input hashes and per-episode receipts.
  The audit decision and bounds are also recorded in
  `manifests/pretrained_reuse/robocasa365-multitask-train-action-support-20261208.json`.

## Next data gate

Before any Path A fitting, define and validate the actual input/target tuple:
task instruction plus synchronized observation/state to the 12D action. Audit
task-balanced group availability and the 202-group validation support; inspect
TRAIN-only media samples for missing/corrupt synchronization; then confirm the
pretrained feature extractor can represent the required input at the intended
frozen resolution. Do not use this action-only audit to claim video or
multimodal competence, and do not use validation for repeated checkpoint or
architecture tuning until a fit-admission plan is frozen.
