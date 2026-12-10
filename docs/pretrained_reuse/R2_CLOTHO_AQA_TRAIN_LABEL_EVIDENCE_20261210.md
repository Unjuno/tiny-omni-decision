# Clotho-AQA TRAIN label evidence reconciliation — 2026-12-10

## Scope

This report reconciles two existing external receipts. It does not rerun a
model, reopen data, change a checkpoint, or evaluate any held-out publisher
partition. Only original Clotho-AQA TRAIN rows were used by the underlying
label audit and uploader-group cross-validation. Publisher validation/test and
sealed-audit data were not used.

## Data quality finding

The frozen TRAIN cohort contains 3,422 eligible rows over 856 audio assets and
564 uploader groups. Every row has three explicit human votes. The votes
disagree on 1,429 rows (41.76%); 2,824 normalized question templates occur,
with 273 templates reused across two or more clips. The audit did not filter
rows or change labels. This disagreement rate makes a single majority label a
lossy representation of the available annotation evidence.

## Existing fixed-epoch comparison

Two target encodings were compared using the same frozen EfficientAT audio and
MiniLM question features, seed 17, and five folds grouped by uploader. The
comparison contains 2,312 unique TRAIN examples, 578 audio sources, and 387
uploader groups. Each fold used its final checkpoint at the prespecified
24-epoch cap; this reconciliation did not select or calibrate checkpoints.

| Training target | Accuracy | NLL | Brier | ECE |
|---|---:|---:|---:|---:|
| Three-vote majority (hard) | 0.6795 | 0.7754 | 0.4750 | 0.1645 |
| Vote fraction (soft) | 0.6830 | 0.6376 | 0.4269 | 0.0983 |
| Soft minus hard | +0.0035 | −0.1378 | −0.0481 | −0.0662 |

A 10,000-replicate paired bootstrap over the 387 uploader groups gave a 95%
interval of `[−0.0094, +0.0166]` for Accuracy, `[−0.1612, −0.1144]` for NLL,
`[−0.0602, −0.0360]` for Brier, and `[−0.0794, −0.0531]` for ECE. Thus this
fixed comparison supports a calibration/loss benefit from preserving vote
fractions; it does not establish an Accuracy gain. The original adaptive
cross-validation run showed the same direction, but is not counted as an
independent replication because it uses the same TRAIN cohort and fold family.

## Interpretation and limits

- This is evidence that annotation representation matters for this one
  audio-plus-question task. It is not evidence that architecture changes are
  unnecessary across other modalities or tasks.
- Three votes are not expert adjudication. Soft targets preserve observed
  disagreement; they do not prove which answer is objectively correct.
- The estimate is internal cross-validation on the original TRAIN partition,
  not a fresh publisher holdout, blind test, or sealed audit.
- EfficientAT pretraining overlap with these clips is unknown. The external
  publisher-validation cohort previously had only 59 uploader groups and 93
  disagreeing labels among 244 rows, so it is underpowered and selection-
  affected; its metrics are not used here.
- Do not retrofit the existing checkpoint or claim broad quality improvement
  from this evidence. A future task with vote-level labels should preregister
  soft-target versus majority-target training and evaluate once on a new,
  sufficiently grouped, rights-cleared cohort.

## Reproducibility receipts

The immutable external artifacts remain under
`C:\\CodexArtifacts\\pretrained-reuse-r2\\`:

- `clotho-aqa-train-label-quality-20261130-attempt-01/result.json`,
  SHA-256 `37afb4dd31a35e8f91135f25412a06932dfd1e8ebb151233827eb2ffcc6f8e62`.
- `clotho-softvote-traincv-20261130-attempt-03/protocol.json`, SHA-256
  `b3ced2ab5b1dd78bdaf6ee9329f10c3f2a1c5a6afcac38be74e12bd99f9bad5e`.
- `clotho-softvote-fixed-epoch-traincv-20261130-attempt-01/result.json`,
  SHA-256 `15be1bbd97d13f26638a6e412a3fc020c75d19f445e2805087fa988550ecf2dc`.

The fixed comparison records `training_performed=false`,
`publisher_validation_or_test_used=false`, and `sealed_audit_used=false`.
Machine-readable counts, metrics, intervals, and receipt hashes are in the
companion manifest.
