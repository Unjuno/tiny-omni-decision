# Native Path A data-coverage and readiness audit

**Status: audit passed; another fit is not admitted.** This read-only audit
reconciles the frozen common corpus, feature caches, historical Path A run
receipts, and prior data interventions. It does not claim a quality pass or
authorize further tuning on the already-exposed development validation.

> **Accounting correction:** The original coverage interpretation in this
> report mislabeled a factorial cell and said selected-step consumption was
> unavailable. The saved receipts contain selected-step accounting. Corrected
> four-cell results and exact receipt/config hashes are in the
> [correction record](R2_NATIVE_DATA_ACCOUNTING_CORRECTION_20261207.md) and
> [machine-readable correction](../../manifests/pretrained_reuse/native-data-accounting-correction-20261207.json).

## Provenance and scope

- Run: `C:/CodexArtifacts/pretrained-reuse-r2/native-training-readiness-20261207-attempt-01/result.json`
- Result SHA-256: `b5f13a9b18ef545700324b993439616700de0da29d6945b0839cc2b1609e25a1`
- Audit source: preserved worktree `snapshot-serengeti-image-decision-20261206`,
  commit `aef7e831b33575b3639d5a87cefff620cdeb0334`; script SHA-256
  `e869b502f4168515fdecf7eef02fedaa4518cd5c0fe548d5d158e987dc9ba116`.
- Frozen corpus config SHA-256:
  `e23b93c358a92e5063fa5cba4aad44569336d04b1edef1c1e5c6324dfb84ea6c`.
- The source commit is from a preserved, separate worktree and is not the
  current branch HEAD. Its script is newer than the current branch copy; this
  report attributes the audit to that exact script/commit rather than implying
  it ran from the current checkout. The corpus config hash matches the current
  branch.
- Runtime: 85.054 seconds; 536 inputs pinned and rechecked before result write.
  Tokenizer only; no model weights, quality labels, sealed audit, optimizer,
  GPU, cloud compute, or corpus mutation. The result explicitly records
  `optimizer_updates=0`, `model_loaded=false`, and
  `sealed_audit_loaded=false`.

## What the data actually contain

| Modality / source | Train | Validation | Integrity and support notes |
|---|---:|---:|---|
| Text | 18,432 rows across binding (8,192), numeric (8,192), and legacy (2,048) | 10,732 rows | 4,382 unique states and 22,328 unique question/candidate pairs in the pinned language cache; all 22,328 replay exactly. Normalized text-state overlap is zero. Legacy state strings exceed 512 tokens for 28/1,090 train states and 10/1,244 validation states; actual runtime truncation behavior remains to be checked. |
| Image | 8,424 assets; 5,636 attribute signatures | 512 assets; 498 signatures | Zero exact media SHA overlap. There are 301 repeated image attribute signatures and 16 text-to-image signature matches across splits; this is state/attribute similarity, not evidence of shared media leakage. Image feature replay max absolute difference is 0. |
| Audio: Lombard | 4,080 utterances / 36 speaker groups | 889 / 9 groups | Train and validation counts are frozen and audio cache replay is exact. A one-asset parity check against the legacy encoder differs by `4.9591e-5` (within historical `1e-4` tolerance); the legacy encoder runtime version is unknown. |
| Audio: STARSS23 | 1,955 windows / 49 recordings / 6 rooms | 486 / 21 recordings / 2 rooms | Decoded PCM cross-split overlap is zero, but independent room coverage is small. Train has zero positive `bell` windows; validation has zero positive `water tap` windows. Per-label evaluation/support therefore needs explicit gates. |
| Video: CLEVRER | 256 scenes | 200 scenes | All 456 cached examples and feature-file hashes verify. This is small scene coverage relative to the other modalities. |

The common corpus contains 100,580 train question rows and 24,346 validation
rows, but only 24,950 unique question/candidate pairs (22,328 reused from the
language corpus and 2,622 independently replayed). Row count therefore
overstates independent task/content coverage.

## Measured consumption versus nominal capacity

The completed 32,768-update attention run presented 262,144 examples. The
receipt's `unique_questions` field counts distinct sample IDs, not normalized
question/candidate content. At the run endpoint it had 6,656 distinct IDs,
255,488 repeated presentations, and 3,114 unique media assets. Its selected
checkpoint was step 8,192. The receipt also records the selected-step counts;
they are shown with all four factorial arms in the correction record.

The completed 2×2 coverage/preprocessing study used the same 24,346 validation
IDs (SHA-256
`db7d0f1d09319a48a7725ed36ccb515cdcc85a409f019400cf0062be38768f30`), seed,
initial readout, optimizer schedule, and hierarchical macro-NLL selector.
The previous table incorrectly paired the full-extent repeat arm with the
center-crop fresh arm. Result SHA
`c93da50addd7e92760cfe1878b126c2fcf8953612d8afd2d106d86d9cec779bf` is
**center-crop fresh**. The actual full-extent fresh arm is attempt 04, with
result SHA `dcc2190da3167d5fdaa2f30bb166a999d3ae0104d5a08e55cc1181f855c0df54`.

| Arm | Best step | Examples at selected step | Distinct train IDs / repeated presentations | Unique media assets at selected step | Macro Accuracy | Macro NLL | Macro Brier | Macro ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Center-crop, repeat pool | 8,192 | 65,536 | 6,656 / 58,880 | 3,114 | 37.42% | 1.63025 | 0.70567 | 0.12608 |
| Center-crop, fresh pool | 8,192 | 65,536 | 12,800 / 52,736 | 5,385 | 36.38% | 1.65908 | 0.72152 | 0.13224 |
| Full-extent, repeat pool | 12,288 | 98,304 | 6,656 / 91,648 | 3,114 | 38.76% | 1.67351 | 0.71743 | 0.13535 |
| Full-extent, fresh pool | 4,096 | 32,768 | 12,800 / 19,968 | 5,385 | 33.79% | 1.64253 | 0.72099 | 0.08767 |

The `unique_questions` receipt field means distinct IDs; do not interpret it
as unique normalized wording. Corpus-level exact question/candidate
deduplication is a separate 24,950-pair audit above. At selected checkpoints,
center-crop fresh was lower on Accuracy and worse on NLL/Brier/ECE than its
center-crop repeat control. Full-extent fresh was 4.97 percentage points
lower on Accuracy than full-extent repeat, but better on NLL by 0.03098 and
ECE by 0.04768, with Brier 0.00356 worse. Both use the same exposed
validation selector, so this is a selection-exposed development comparison.

At the predeclared fixed endpoint, step 32,768, the corrected 2×2 analysis
shows a different pattern. Full-extent fresh minus full-extent repeat was
+5.55 percentage points macro Accuracy, +0.20689 macro NLL (worse), −0.08406
macro Brier, and −0.05767 macro ECE. Video Accuracy changed −0.75 points and
Video NLL worsened by 2.8411. A 10,000-replicate paired group bootstrap
estimated +5.35 points macro Accuracy (95% interval +3.17 to +8.76); macro
NLL uncertainty included zero, while Video NLL worsened by +1.741 to +3.962.
Center-crop fresh minus center-crop repeat at the same endpoint increased
macro Accuracy by 3.07 points and improved NLL, Brier, and ECE. Thus fresh IDs
helped fixed-endpoint Accuracy in this exposed single-seed study, but results
depend on preprocessing, checkpoint selection, modality, and metric. This
does not establish that data quantity alone caused a general quality gain.
All run-wide totals, selected-step accounting, hashes, and bootstrap protocol
are preserved in the correction record.

### Input-specific decision and observation coverage

A second CPU-only audit joined each saved sampler prefix back to the exact
frozen training rows and verified the receipt's selected and run-wide counts.
It defines a distinct decision input by `(modality, observation ID, NFKC /
casefold / whitespace-normalized question, sorted normalized option set)`;
option order is ignored. Every distinct sample ID in the selected pools maps
to a distinct decision input under this definition, and identical inputs do
not have conflicting targets.

| Selected arm | Best step | Presentations | Distinct decision inputs | Unique observations | Unique media assets | CLEVRER decisions / scenes |
|---|---:|---:|---:|---:|---:|---:|
| Center crop, repeat pool | 8,192 | 65,536 | 6,656 | 5,107 | 3,114 | 512 / 256 |
| Center crop, fresh pool | 8,192 | 65,536 | 12,800 | 8,417 | 5,385 | 512 / 256 |
| Full extent, repeat pool | 12,288 | 98,304 | 6,656 | 5,107 | 3,114 | 512 / 256 |
| Full extent, fresh pool | 4,096 | 32,768 | 12,800 | 8,417 | 5,385 | 512 / 256 |

The fresh pool therefore provides about 1.92× as many distinct input-specific
Decision rows and adds about 65% more observation IDs and 73% more media assets,
but contributes no additional CLEVRER decisions or scenes. The increased
coverage was in CLEVR-4, Lombard, STARSS, and text sources. The negative Video
NLL result is especially important: this factorial study changed unique coverage
outside Video while the Video pool remained fixed at 256 scenes. It cannot
answer whether adding independent, high-quality Video data improves Video
quality. Full source-by-source counts and pinned inputs are in the
[decision coverage receipt](../../manifests/pretrained_reuse/native-decision-coverage-audit-20261207.json).

On the same exposed validation, the selected attention readout had 30.71%
macro accuracy / 1.6865 macro NLL at step 1,792; LSTM had 30.19% / 1.6967 at
step 1,536. The 32,768-update attention run selected step 8,192 at 37.42% /
1.6302, minimum modality accuracy 19.25%. These are task-specific,
selection-exposed development results, not blind quality evidence.

Prior controlled data interventions do not support a blanket claim that simply
adding a particular kind of data fixed quality:

- Positive-support replacement changed 292 unique positive questions, but its
  selected macro accuracy/NLL were 31.84% / 1.6787 versus the 37.42% / 1.6302
  control. It was not retained.
- Full-field-of-view preprocessing raised selected macro accuracy to 38.76%
  and improved visual accuracy, but macro NLL worsened to 1.6735 and audio
  accuracy fell 3.10 percentage points. It was not retained.

These negative/mixed results are preserved; no labels or difficult cases were
removed. They show why data provenance, unique coverage, group support, and task
definition must be fixed before comparing more heads, losses, cross-attention,
or ensembles.

## Decision and next gate

The immediate bottleneck is **task/source/label validity and independent group
support**, not raw row count alone. The corrected full-extent comparison shows
that the fresh pool improved fixed-endpoint macro Accuracy but worsened macro
NLL and Video NLL; its validation-selected checkpoint had lower Accuracy.
Because Video stayed at 256 scenes in every arm, the comparison did not test
increasing unique Video coverage. Data quality, label support, sampling
mixture and task validity still need to be separated. This does not prove data
is the only bottleneck. No fresh, source-held-out task where audio
and video are paired on the same Decision is admitted. The next fit gate remains
closed until all of the following are
available: a newly admitted paired task with rights and source identities
resolved; independent groups and positive support for every selected label;
materially higher unique question/media consumption without hidden repetition;
encoder pretraining overlap documented; and an untouched final audit set.

Do not rerun the current exposed validation for hyperparameter selection. A
future data-coverage experiment must preregister its source/group split, label
mapping, unique-ID sampler accounting, and held-out evaluation before fitting.
The existing attention/LSTM/long-budget checkpoints and caches remain
unchanged.
