# RoboCasa Pick-and-Place Metadata Split Audit (2026-12-01)

## Purpose and scope

This is a data-quality gate for a possible frozen-feature Decision probe, not a
model result. The audit used only four pinned RoboCasa `pretrain-human` task
archives. It did not open target-human archives, load a model, decode video,
train, or evaluate a sealed audit set. Scene groups were frozen from
`(layout_id, style_id)` metadata before Parquet action/state values were read.

The upstream source is `robocasa/robocasa` at
`e1e5355827e76b937255d252d053017e9a225bbd`. The pinned README declares the
dataset/assets CC BY 4.0; provenance of third-party assets remains a separate
question and is not resolved by this audit. Keep the source and its archive
hashes attached to any future artifact.

## Reproducible source and split

The four archives were obtained from the pinned official task catalog's
pretrain-human Box registry paths. All sizes and SHA-256 hashes are in
`manifests/pretrained_reuse/robocasa-pickplace-metadata-split-20261201.json`.
Total archive size is 443,648,512 bytes.

The split is seed 17, 50% validation, grouped by the underlying layout/style
identity across tasks. It greedily stratifies task/instruction presence using
metadata only; it does not use action or state labels. The frozen split has 198
train and 198 validation scene groups. Nineteen scene identities occur in
more than one task and remain wholly on one side of the split. There are 424
episodes and 1,272 distinct exact-hash camera streams. The split manifest SHA-256
is `744a06d9f73d0a60d3c6e3db370e6d637d414cf8c97c65cf85d5fab636985f05`.

The earlier seeded-hash split had instruction types present on only one side:
CounterToStove 10, DrawerToCounter 0, SinkToCounter 12, and ToasterToCounter 0
(counted as the sum of train-only and validation-only types). The metadata
stratifier reduced those counts to 3, 0, 5, and 0. It did not remove all rare
instruction shift: CounterToStove has two train-only and one validation-only
instruction types; SinkToCounter has four train-only and one validation-only
types. Rare prompts with only one scene group cannot appear on both sides
without splitting a scene, so they remain a real limitation.

| Task | Episodes train / validation | Instruction types train / validation / shared | Train scene groups | 1 Hz train action rows |
|---|---:|---:|---:|---:|
| PickPlaceCounterToStove | 59 / 49 | 26 / 25 / 24 | 59 | 452 |
| PickPlaceDrawerToCounter | 51 / 52 | 9 / 9 / 9 | 51 | 608 |
| PickPlaceSinkToCounter | 59 / 49 | 31 / 28 / 27 | 59 | 497 |
| PickPlaceToasterToCounter | 30 / 75 | 1 / 1 / 1 | 29 | 284 |
| **Total** | **199 / 225** | — | **198 unique across tasks** | **1,841** |

Per-task scene-group counts do not sum to the global count because 19 groups
are shared across tasks and kept together.

## Label and task-quality observations

The source action metadata identifies dimension 11 as `gripper_close`. In the
train-only, 1 Hz samples selected from episode indices 60 through 20 frames
before the end, every value in that dimension is nonzero and sign-balanced
enough for a binary close/open probe. Positive/negative fractions were:

| Task | Positive | Negative |
|---|---:|---:|
| CounterToStove | 56.42% | 43.58% |
| DrawerToCounter | 35.20% | 64.80% |
| SinkToCounter | 58.35% | 41.65% |
| ToasterToCounter | 63.38% | 36.62% |

These are action-command labels, not semantic task success labels. They support
only a narrow choice between the demonstrated gripper command classes. The
task-specific differences mean a pooled system needs task/source controls and
per-task reporting. ToasterToCounter has only one instruction (“Place the
toasted item on a plate.”), so it cannot test language grounding or prompt
generalization. This dataset contains video and robot state/action, but no
audio; it cannot substantiate Omni or four-modality claims.

## Audit correction and interpretation

An earlier exploratory 20%-validation audit read action tables before the
group split was frozen. Preserve its output for provenance, but do not use its
action statistics or split for modeling. The subsequent v3 audit applied the
50% seeded-hash group split and read Parquet only for training groups. This v4
audit adds metadata-only stratification and was rerun from the pinned archives;
it is the current candidate split. No validation action/state labels were
opened in v4 and no model-selection metric was calculated. After the split was
frozen, a separate sample-corpus materialization read validation actions and
states to create fixed development examples, and frozen features were
extracted for both partitions. This validation cohort is now exposed
development data and must not be described as a blind audit set.

The data pass is not a training go-ahead by itself. Before fitting, freeze the
query-time/action-label contract and compare at least task/instruction-only,
state-only, single-frame visual, temporal visual, and combined-input baselines
on this exact group split. A multimodal/temporal claim requires an improvement
over the relevant weaker-input controls, not just raw accuracy. Report each
task separately and retain the frozen validation IDs. If the task/source
baselines explain the result, improve the data/task before changing model
capacity.

## Artifacts and verification

- External audit JSON: `C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-pickplace-cross-task-pretrain-20261201-attempt-02\pretrain-data-audit-v4-stratified.json`
- Audit JSON SHA-256: `f45f79bba459e8f39a657561ddbe50290c8d7c42de5660560808ed32f2bc29c9`
- Source split utility and CPU tests: `scripts/pretrained_reuse/audit_robocasa_pickplace_source_data.py`, `tests/test_robocasa_pickplace_source_data.py`
- The CPU tests verify deterministic split assignment, group integrity, invalid metadata rejection, and archive path safety. They do not establish model quality or license clearance.
