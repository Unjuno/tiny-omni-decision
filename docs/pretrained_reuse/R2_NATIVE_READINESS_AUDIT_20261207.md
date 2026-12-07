# Native Path A data-coverage and readiness audit

**Status: audit passed; another fit is not admitted.** This read-only audit
reconciles the frozen common corpus, feature caches, historical Path A run
receipts, and prior data interventions. It does not claim a quality pass or
authorize further tuning on the already-exposed development validation.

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

The completed 32,768-update attention run presented 262,144 examples, but only
6,656 were unique questions; 255,488 presentations were repeats. It saw 3,114
unique media assets, or 6.62% of the 100,580-row nominal train corpus in unique
questions. The selected checkpoint was step 8,192, while the run continued to
step 32,768. These counts must not be conflated: the available receipt does
not provide a separate unique-ID count at the selected step. Do not infer it
from the run-wide total.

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

The immediate bottleneck is **verified unique task/source coverage and label
support**, not evidence that the shared latent needs another output branch.
This audit does not prove that data is the only bottleneck. It also found no
fresh, source-held-out task where audio and video are paired on the same
Decision. The next fit gate remains closed until all of the following are
available: a newly admitted paired task with rights and source identities
resolved; independent groups and positive support for every selected label;
materially higher unique question/media consumption without hidden repetition;
encoder pretraining overlap documented; and an untouched final audit set.

Do not rerun the current exposed validation for hyperparameter selection. A
future data-coverage experiment must preregister its source/group split, label
mapping, unique-ID sampler accounting, and held-out evaluation before fitting.
The existing attention/LSTM/long-budget checkpoints and caches remain
unchanged.
