# RoboCasa 60-task extended TRAIN instruction support

## Finding

All 880 PRETRAIN TRAIN episodes in the 20 added tasks have exactly one
`annotation.human.task_description` ID, and all referenced IDs resolve to
instruction text in the pinned task metadata. The cohort has 195
task-scoped instruction forms; 113 (58.0%) appear in only one episode and one
layout/style group. One additional form occurs in multiple episodes but only
one group. The rest recur across at least two groups.

This establishes a usable text-condition channel in the inspected TRAIN data,
but not broad text-to-action generalization. The high singleton rate, sparse
per-task validation groups, and layout/style identity proxy remain limitations.

## Scope and integrity

- Dataset: `nvidia/PhysicalAI-Robotics-Manipulation-Kitchen-Demos`, pinned
  revision `522e4ffa3bb9d9729f79b241c65fc9e589f2659c`, publisher-declared CC BY
  4.0.
- Read only the 880 TRAIN Parquets already verified against the pinned source
  LFS SHA-256 receipts. Their 777,694 rows contain task index, task-name ID,
  task-description ID, action, state, reward and done fields.
- The 20 official `tasks.jsonl` metadata files were fetched at the same pinned
  revision. Their byte sizes and Git blob SHA-1 values from the pinned Hub tree
  were verified, and content SHA-256 values were recorded.
- The fixed 60-task group split assigns these episodes to TRAIN. No validation
  descriptions or labels, prior/reserved labels, video payloads, model,
  checkpoint, or GPU were accessed. No fit or model evaluation was run.

## Result and interpretation

| Measure | Result |
|---|---:|
| Added tasks | 20 |
| TRAIN episodes / groups | 880 / 569 |
| TRAIN frames | 777,694 |
| Episodes with exactly one description ID | 880 / 880 |
| Unresolved task or description IDs | 0 |
| Task-scoped instruction forms | 195 |
| Forms in exactly one episode and one group | 113 (58.0%) |

RoboCasa can support a narrow language-conditioned video/state-to-action
imitation study. It has no audio. These rows do not define a supplied-option
decision target, verified task-success outcomes, or calibrated choice labels.
Do not treat action imitation as generic Decision quality or as evidence that
separate output heads improve a shared latent. A future fit would need a
predeclared action target/horizon, instruction- and group-stratified reporting,
and an independently frozen validation protocol.

## Reproduction

- Auditor: [`audit_robocasa60_extended_train_instructions.py`](../../scripts/pretrained_reuse/audit_robocasa60_extended_train_instructions.py)
- External full result JSON:
  `D:\CodexArtifacts\pretrained-reuse-r2-local\robocasa60-extended-train-instruction-audit-20261208-attempt-01\result.json`
- Full result SHA-256: `f3c413a2b9db99d399c33ba59b22f399b740b586a29ed918ba1f48c0e414b18b`
- The machine-readable receipt records every instruction-support row and each
  task-list Git blob SHA-1/content SHA-256 pair.
- CPU-only; the focused test and Ruff pass are recorded with the code change.
