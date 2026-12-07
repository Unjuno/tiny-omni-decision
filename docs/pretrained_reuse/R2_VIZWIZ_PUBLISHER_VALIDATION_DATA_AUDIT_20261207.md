# VizWiz publisher validation data audit — 2026-12-07

## Scope

This is a CPU-only data-integrity audit of the official VizWiz publisher
validation annotations and images against the frozen Path A train and
development-validation files. It did not load the publisher test annotation,
any sealed-audit data, or a model. It did not train, select, or change a
checkpoint. The publisher validation annotations have now been opened and
summarized, so they must not be described as blind in future work. No model
score is reported.

The publisher lists 4,319 validation image/question pairs and licenses this
work under CC BY 4.0. The validation image archive is 3,488,913,457 bytes;
its HTTP ETag is `"cff49831-59b08b3044b40"`. The annotation archive is
1,711,273 bytes with HTTP ETag `"1a1ca9-5f1efd408b3bc"`. Only `val.json` was
extracted from the annotation archive. The source page and files are:

- [VizWiz Visual Question Answering dataset](https://vizwiz.org/tasks-and-datasets/vqa/)
- `https://vizwiz.cs.colorado.edu/VizWiz_final/images/val.zip`
- `https://vizwiz.cs.colorado.edu/VizWiz_final/vqa_data/Annotations.zip`

Pinned local annotation artifacts:

| Input | SHA-256 |
|---|---|
| `Annotations.zip` | `dbc32fc1e3f1b1039aea906030d569d6c238b4ddb2eea5e3453a6a565c829ec9` |
| extracted `val.json` | `f96a6a42da56fa067d023ec25a841df840d6c5989b1b0e7b0e6f0d269c617ab7` |
| frozen Path A `train.jsonl` | `7526cfeec4dd6c35ffec18816a421ea1ecb1fb12a6ca364c5b97834fc6230738` |
| frozen Path A `validation.jsonl` | `bccc5c4c92d322b6d4ee1bf56429a779e2b563b4a115979c913eb500049e414e` |

The metadata-only audit is reproducible with
[`audit_vizwiz_publisher_validation.py`](../../scripts/audit_vizwiz_publisher_validation.py).
Its JSON output is stored outside Git at
`D:\CodexArtifacts\pretrained-reuse-r2-local\vizwiz-publisher-validation-audit-20261207-attempt-01\summary.json`.
The summary JSON SHA-256 is
`5598054d5037f17139fe88ec8baa29aef98981ac6e0156506f8a7166af65b341`.

## Split and question reuse

The Path A development split contains 15,392 train and 5,131 development
validation rows from the official publisher training records. The new official
publisher validation contains 4,319 rows and 4,319 distinct image filenames.
No image filename appears in either frozen development split. A subsequent
byte-level audit (recorded below) found substantial exact-media overlap despite
the disjoint filenames.

Normalized question text is reused across these partitions:

| Comparison with official publisher validation | Shared normalized questions | Publisher validation rows with shared question |
|---|---:|---:|
| Frozen Path A train | 517 | 1,546 |
| Frozen Path A development validation | 182 | 747 |

The publisher validation contains 2,688 distinct normalized question strings.
The question-only training-majority baseline predicts the training-majority
answerability label for unseen questions and the training majority label for
seen question strings. It reaches 68.33% accuracy and 52.01% balanced accuracy
across the publisher validation; on the 1,546 rows whose normalized question
appears in train, it reaches 76.91% and 58.92%, respectively. This is a simple
shortcut diagnostic, not a model result. It shows why accuracy alone and a
random image split do not establish question-disjoint generalization.

## Crowd labels and distribution

The Path A label is binary answerability, not free-form answer correctness.
Using the same vote-status helper as the frozen training audit, publisher
validation has 4,069 agreement rows, 227 exact five-to-five ties, and 23
answerability conflicts. All 4,319 rows contain ten crowd answers.

| Split | Answerable | Unanswerable | Unanswerable share |
|---|---:|---:|---:|
| Frozen Path A train | 11,243 | 4,149 | 26.96% |
| Frozen Path A development validation | 3,748 | 1,383 | 26.95% |
| Official publisher validation | 2,934 | 1,385 | 32.07% |

The publisher validation has a 5.1 percentage-point higher unanswerable share
than the frozen train/development splits. Future fixed-model evaluation should
report classwise metrics and calibration, alongside aggregate accuracy. The
larger official validation set is useful as an exposed external assessment,
but it is not a blind audit and its question-text overlap must be disclosed.

## Exact-media overlap follow-up — 2026-12-07

The pinned validation image archive was downloaded over HTTPS with the pinned
ETag and exact size. Its SHA-256 is
`7cc829c1fbcbc9ffd0a895f9df33d4b365557289c037a578ea9f812e41422469`.
Images were read and decoded directly from the ZIP; pixels were not extracted
to disk. The validation-to-train exact JPEG-byte audit found:

| Set | Validation rows whose image bytes occur in set | Distinct shared image hashes |
|---|---:|---:|
| Entire official publisher train image archive | 157 | 149 |
| Frozen Path A train (15,392 rows) | 130 | 123 |
| Frozen Path A development validation (5,131 rows) | 27 | 26 |

The 157 validation rows have no filename overlap with the frozen splits. This
is a concrete example of why filename-based partition checks are insufficient.
Since Path A consumes image/question pairs, repeated image content across
splits contaminates the proposed external assessment even when the question
differs. The fixed evaluator's exact-hash gate rejects the assessment, and it
was not run. No checkpoint selection or tuning used these results.

Pinned media artifacts are outside Git under
`D:\CodexArtifacts\pretrained-reuse-r2-local\vizwiz-publisher-validation-audit-20261207-attempt-01`:

| Artifact | SHA-256 |
|---|---|
| Download receipt | `e97baba369e1e7d5ca862843a36c9dc8fe483100aaedb1c03ea89e18b861c32b` |
| Media-overlap summary | `6e45293108222e798bab652585f54eee11c8cd8566cd259a97c577b3ccc2d417` |
| Validation filename-to-image-hash manifest | `c792a4ec7a8915db4f0a32826c453f56776be98bc83e8e63909fd7e05b0abd47` |

## Decision and limits

- Keep the existing selected Path A checkpoint and all legacy results intact.
- Do not use this metadata audit to tune or select a new model.
- Do not score this publisher validation with the frozen Path A checkpoint:
  157 rows share exact media with frozen train/development, and the annotations
  and aggregate properties are already exposed. A future independent
  assessment needs a newly sourced, media-disjoint cohort and a predeclared
  split protocol.
- The audit does not establish 95–98% quality, multi-modality, or general
  Decision performance. It only characterizes this narrow visual
  answerability dataset and its split/label properties.
