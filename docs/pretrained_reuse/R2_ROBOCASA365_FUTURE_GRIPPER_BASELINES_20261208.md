# RoboCasa365 future gripper command baselines — 2026-12-08

## Result

This is a data and target diagnostic, **not** a pretrained-representation,
video, task-success, or product-quality result. It uses the already acquired,
hash-pinned 40-task PRETRAIN Parquets only. The 161-group holdout is an
internal split inside the selected PRETRAIN TRAIN cohort, not an upstream
official validation split. No upstream non-PRETRAIN validation partition or
its labels, media, checkpoints, or GPU were accessed.

The target is the sign of the demonstrated gripper command at frame `q+20`.
Queries are fixed at `q=0,20,40,...`, so each row predicts a command about one
second later at the source's 20 Hz frame rate. A single deterministic
scene-group holdout was made *inside* the 805 TRAIN groups: 644 fit groups and
161 holdout groups. It contains 77,348 non-overlapping query intervals, of
which 15,464 are held out. All 1,700 input Parquets were size- and SHA-256-
verified against the prior TRAIN-only audit receipt. There are zero duplicate
query IDs and no group crosses the split.

| Baseline on 161 held-out TRAIN groups | Accuracy | Balanced accuracy | NLL | Binary Brier | ECE (15 bins) |
|---|---:|---:|---:|---:|---:|
| Training-set pooled prevalence | 56.88% | 50.00% | 0.684 | 0.245 | 0.001 |
| Smoothed task-ID prior | 58.34% | 54.67% | 0.664 | 0.237 | 0.013 |
| Current gripper qpos + task-ID logistic readout | 84.92% | 84.43% | 0.406 | 0.123 | 0.077 |
| Full 16-D state + task-ID logistic readout | 84.93% | 84.48% | 0.404 | 0.122 | 0.074 |
| Previous command held constant (privileged history proxy) | 92.33% | 92.14% | 0.583 | 0.077 | 0.076 |

The previous-command line uses `action[q,11]` itself. It is a shortcut bound or
an ablation only if the deployed decision contract explicitly supplies that
command history; it is not counted as an admissible sensor-only model input.
The dataset's pinned `modality.json` maps `observation.state[14:16]` to
`gripper_qpos` and `action[11]` to `gripper_close`. All 40 task-version
`modality.json` files at source revision
`522e4ffa3bb9d9729f79b241c65fc9e589f2659c` were inspected; they have the same
schema and each hashes to
`59589093ca5f946ed06328319cb43d0609492dbd6c583b1c2617803ae3e473fb`.
The sorted 40-path list combined with these per-file hashes is
`44bbbf320d47f392648ceb1f978820954a4905a7e28cfd92f57d65ccb1a15cdc`.

The small 0.13 percentage-point Accuracy difference between the qpos-only and
full-state readouts is not evidence that additional state channels help. The
full state lowers NLL by about 0.003 on this one split; task/group uncertainty
and a second split have not been measured. The task-ID prior alone is weak.
Four atomic tasks have only one gripper-command class in this TRAIN cohort,
which the pooled score obscures; per-task metrics and denominators are
preserved in the external result JSON.

For full-state plus task-ID logistic, pooled Accuracy is 84.93%, while
task-macro Accuracy is 82.13%, task-macro NLL is 0.424, task-macro binary
Brier is 0.134, and group-macro Accuracy is 83.84%. The worst task Accuracy
is 49.25% for `atomic/OpenDishwasher` (67 query windows), followed by 54.69%
for `atomic/PickPlaceCounterToSink` (64) and 60.42% for
`atomic/OpenToasterOvenDoor` (48). Four other tasks have 100% Accuracy because
their held-out labels are all negative (`CloseDrawer`, `StartCoffeeMachine`,
`TurnOffSinkFaucet`, `TurnOnBlender`; 28–67 windows each). Those single-class
scores do not demonstrate discrimination. This per-task view further
disqualifies the pooled number as evidence of a reliable general decision
target; the 5–15 group counts per task in the broader candidate inventory
also remain too small for task-level confidence claims.

## Interpretation for data design

This makes the demonstration-command target too easy to treat as a general
Decision benchmark without stronger controls. Current gripper state carries
substantial information about the next demonstrated command, and prior command
history raises Accuracy further. A high score on this target would not establish
that the system selects a correct action for a new situation, improves task
success, or uses video. The next data-quality gate should define a decision or
outcome target that cannot be solved by command persistence or present gripper
state alone, and predefine instruction, state-only, video-only, and fused
controls on independent groups. Do not add a fusion head or auxiliary losses
to this cohort based on the current numbers.

This result does not rule out a useful future-state/action prediction task.
It is restricted to one generated benchmark revision, one command component,
one 80/20 group split inside TRAIN, and `layout:style` as the available group
identity. It does not measure physical task success or human decision labels.

## Reproduction and artifacts

- Source data: NVIDIA PhysicalAI RoboCasa365, revision
  `522e4ffa3bb9d9729f79b241c65fc9e589f2659c`, publisher-declared CC BY 4.0.
- Source TRAIN audit receipt:
  `D:/CodexArtifacts/pretrained-reuse-r2-local/robocasa365-multitask-train-action-audit-20261208-attempt-02/result.json`,
  SHA-256 `f59bce9e39a91a5c58fd08f6822fe668c0d7e738e0e811829d14f90b091625cb`.
- Auditor: `scripts/pretrained_reuse/audit_robocasa365_future_gripper_baselines.py`.
- Command:

  ```powershell
  python scripts/pretrained_reuse/audit_robocasa365_future_gripper_baselines.py `
    --train-receipt D:\CodexArtifacts\pretrained-reuse-r2-local\robocasa365-multitask-train-action-audit-20261208-attempt-02\result.json `
    --parquet-root D:\CodexArtifacts\pretrained-reuse-r2-local\robocasa365-multitask-train-action-audit-20261208-attempt-02\train-parquet `
    --output D:\CodexArtifacts\pretrained-reuse-r2-local\robocasa365-future-gripper-baselines-20261208-attempt-04\result.json
  ```

- External result: 72,639 bytes, SHA-256
  `0270706a0400d4105206818d1c0812cd720895370c199ae3b5862e34ba828869`.
  Earlier attempts are preserved and recorded in the manifest. `attempt-04`
  reproduces the same result bytes using the final executable, which has
  fail-closed TRAIN-only receipt and source-path checks covered by tests.
- Input hashes, group and sample-order hashes, per-task metrics, fixed logistic
  schedule, and limitations are in the result JSON. The compact receipt is
  `manifests/pretrained_reuse/robocasa365-future-gripper-baselines-20261208.json`.
- CPU-only. The readout used 600 Adam updates, batch size 2,048, learning rate
  0.02, fixed L2 `1e-4`; there was no validation-based model or checkpoint
  selection. No model checkpoint or new media was created.
