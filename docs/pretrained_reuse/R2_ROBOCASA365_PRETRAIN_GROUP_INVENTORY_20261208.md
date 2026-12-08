# RoboCasa365 PRETRAIN group inventory — 2026-12-08

## Decision

This metadata-only screen found enough globally distinct group IDs to cross
the provisional 200-group validation-count gate, but **does not admit data for
fitting**. The 40-task sample has only 5–15 validation group IDs per task,
and the available `ep_meta.json` identity fields expose `layout_id` and
`style_id` but no explicit scene key. Label support, action/event quality,
temporal coverage, and task utility have not been checked. Treat the result as
candidate identity coverage, not as 1,007 proven independent scenes or as a
quality estimate.

## Pinned source and selection

- Dataset: `nvidia/PhysicalAI-Robotics-Manipulation-Kitchen-Demos`
- Revision: `522e4ffa3bb9d9729f79b241c65fc9e589f2659c`
- Source scope: `pretrain/composite` and `pretrain/atomic` only.
- Selection: seed 17; order task directories by
  `SHA256(seed:partition:task_name)` after the fixed prior-use exclusions;
  inspect ranks 1–40. The work was split into two non-overlapping batches of
  20 solely to keep each metadata request bounded.
- The accidental target-directory name listing documented in the preceding
  task-tree audit was excluded from selection and was not queried again.

## Global group reconciliation

The two batches contain 4,204 episode identity records. Their candidate set
has 1,973 distinct `layout_id:style_id` pairs. Reconciliation against the 14
previously audited local RoboCasa archives excludes 966 pairs; the one
previously exposed pair (`24:15`) is separately reserved. The resulting
candidate split is:

| Quantity | Count |
|---|---:|
| Fresh candidate group IDs | 1,007 |
| Train group IDs | 805 |
| Validation group IDs | 202 |
| Prior archive group IDs | 1,221 |
| Prior-overlap pairs in this sample | 966 |
| Reserved exposed pair in this sample | 1 |

The global split is deterministic: sort fresh group IDs by
`SHA256("17:<group_id>")`, assign the first `ceil(20% × N)` to validation,
and the remainder to train. All records sharing a pair remain in one split.
The train and validation group sets are disjoint from each other, the prior
archive groups, and the reserved pair.

The validation set reaches the provisional global floor by only two groups.
Across the 40 task directories, validation support ranges from 5 to 15 group
IDs per task. That is too thin for dependable task-specific quality claims,
and task IDs here are not 40 independently validated capabilities. A later
task-specific cohort must set support requirements before inspecting labels.

## What was read

At the pinned revision, the audit read task tree listings, one small
`info.json` and `extras` directory listing per selected task, and each listed
PRETRAIN episode's `ep_meta.json`. From the episode metadata it retained only
`layout_id`, `style_id`, and the source JSON SHA-256. One representative file's
top-level key names were inspected to determine whether another explicit
scene-identity field exists; no field values beyond the group pair were
exposed.

The prior comparison read only `ep_meta.json` from 14 existing local archives
and verified archive byte counts and metadata/group counts against prior
receipts. It did not open labels, Parquet tables, video, image, sensor, or
action payloads. No model/checkpoint, fitting, evaluation, or GPU was used.
Raw source responses, group rows, and the combined machine-readable result
remain outside Git under `D:\CodexArtifacts\pretrained-reuse-r2-local\`;
their paths and SHA-256 values are in the receipt.

## Next data gate

Do not start a Path A fit from these counts alone. First choose a narrow task
cohort from the frozen PRETRAIN-only selection using task semantics and
license evidence, then audit the actual TRAIN label schema and its support,
missingness, temporal/action coverage, and source/group IDs. Determine whether
`layout_id:style_id` is a sufficiently strict identity key or whether an
additional source field is needed. Freeze group-disjoint train/validation
membership before measuring a model. If the chosen task cannot supply the
predeclared validation support and useful learning targets, reject it and
record the data limitation rather than tuning the model around it.

See the [task-tree inventory](R2_ROBOCASA365_PRETRAIN_TASK_TREE_AUDIT_20261208.md)
for the earlier directory-level screen and exposure correction.
