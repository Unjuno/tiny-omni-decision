# Clotho fixed-epoch TRAIN-fold checkpoint audit (2026-11-30)

## Purpose and scope

The earlier attempt-03 report called its predictions out-of-fold, but the
runner selected each fold's best epoch by NLL on that fold's held-out labels
and then scored the same fold. That selection makes the reported OOF metrics
optimistic. This follow-up checks a prespecified, no-selection alternative:
evaluate the already saved epoch-24 `final.pt` state from each fold and arm on
the same held-out fold. It performs no fitting, checkpoint selection, or
calibration.

This remains development-only evidence. The 2,312 rows are previously exposed
records from the original Clotho-AQA TRAIN partition, not a fresh or blind
holdout. No publisher validation/test, calibration partition, or sealed audit
was loaded. No GPU was used.

## Integrity and execution

Source run: `clotho-softvote-traincv-20261130-attempt-03`.

The evaluator requires and verifies the frozen fold-assignment hash and the
receipt SHA-256 of all ten `final.pt` checkpoints (five folds × two arms).
Each saved uploader group must remain in one fold, and the fold assignment
must cover every TRAIN ID exactly once. Predictions are emitted for the same
2,312 rows. Feature normalization is fitted only on each fold's training rows.
Paired uncertainty resamples uploader groups, not individual questions.

Command (CPU-only):

```powershell
$env:CUDA_VISIBLE_DEVICES=''
python -m scripts.pretrained_reuse.evaluate_clotho_fixed_epoch_train_cv `
  --train-json C:\CodexArtifacts\pretrained-reuse-r2\clotho-aqa-development-split-01\train.json `
  --text-feature-dir C:\CodexArtifacts\pretrained-reuse-r2\clotho-aqa-question-features-01 `
  --audio-feature-dir C:\CodexArtifacts\pretrained-reuse-r2\clotho-aqa-audio-features-01 `
  --source-run-dir C:\CodexArtifacts\pretrained-reuse-r2\clotho-softvote-traincv-20261130-attempt-03 `
  --output-dir C:\CodexArtifacts\pretrained-reuse-r2\clotho-softvote-fixed-epoch-traincv-20261130-attempt-01
```

Run receipt: `COMPLETE_FIXED_CHECKPOINT_EVALUATION`; `training_performed=false`,
`gpu_used=false`; 2,312 unique examples and 387 uploader groups; 14.27 seconds.
Prediction SHA-256:
`12d01ee68b42dcb850249455804f725e381d644363d47bd285c0cb182c9e2564`.
Source fold assignment SHA-256:
`1edf75695ef2849965d4d0aa98e6a40a97c7d13adbf0bf2e986a38ada1f48c39`.
Source protocol SHA-256:
`b3ced2ab5b1dd78bdaf6ee9329f10c3f2a1c5a6afcac38be74e12bd99f9bad5e`.
Source result SHA-256:
`28e786ef5a74a49e15ad179f4146909cf6dde05dc5feeccd33a7b06ec0d4c32d`.
The full result, per-fold metrics, bootstrap receipt, predictions, and all
checkpoint hashes are retained outside Git in the new output directory.

## Pooled fixed-epoch results

Both arms use identical held-out IDs and frozen evaluation inputs. The
fractional-vote columns score against the original three-rater vote fraction;
the other metrics use the frozen majority target.

| Fixed epoch-24 target | Accuracy | Balanced accuracy | NLL | Brier | ECE | Vote-fraction NLL | Vote-fraction Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| Majority | 67.95% | 66.88% | 0.7754 | 0.4750 | 0.1645 | 0.8506 | 0.3320 |
| Soft vote | 68.30% | 67.05% | 0.6376 | 0.4269 | 0.0983 | 0.6919 | 0.2805 |

Paired uploader-cluster bootstrap (10,000 replicates, seed 17), soft minus
majority. Accuracy difference is +0.35 percentage points (95% interval
−0.94 to +1.66 pp), and balanced accuracy difference is +0.17 pp (−1.15 to
+1.52 pp). NLL difference is −0.1378 (−0.1612 to −0.1144), Brier difference
is −0.0481 (−0.0602 to −0.0360), and ECE difference is −0.0662 (−0.0794 to
−0.0531). These intervals describe this exposed TRAIN pool only.

## What the audit changes

Relative to the earlier same-fold best-epoch-selected table, fixed epoch 24
keeps Accuracy close (majority 67.95% vs 67.86%; soft 68.30% vs 68.47%) but
has materially worse calibration/probability scores (majority NLL 0.7754 vs
0.6103 and ECE 0.1645 vs 0.0368; soft NLL 0.6376 vs 0.5993 and ECE 0.0983
vs 0.0289). This is consistent with same-fold checkpoint selection
optimistically affecting probability quality; it does not quantify a clean
generalization penalty because the data have already been exposed and the
checkpoint protocols differ.

The data-quality concern remains central: the training corpus contains
substantial annotator disagreement (the prior audit found 1,429/3,422 eligible
records with 2:1 votes), and this internal evaluation has only 387 uploader
clusters. Soft-vote targets score better on probabilistic metrics here, while
the accuracy difference is uncertain. This is a task-specific diagnostic, not
evidence for general audio reasoning or multimodal quality and not grounds to
select a product model.

## Reproduction checks

`ruff check` and `ruff format --check` pass for the new evaluator and tests;
the focused suite passes (6 tests). The tests cover exact ID coverage, group
isolation, duplicate/missing IDs, assignment hash mismatch, exact checkpoint
receipt coverage, and missing checkpoint receipts.

No legacy checkpoints, datasets, run directories, PRs, or live processes were
modified. R2 data admission and the four-modality quality gates remain open.
