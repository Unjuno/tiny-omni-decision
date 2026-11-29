# VizWiz train image archive audit — 2026-11-29

## Scope and pinned inputs

This is a data-integrity gate for the publisher's VizWiz answerability train
annotations. No model was trained, no publisher validation or test annotation
was loaded, and no image pixels were written to disk. The task's public source
page identifies 20,523 training image/question pairs and describes its license
and intended use: <https://vizwiz.org/tasks-and-datasets/vqa/>.

| Input | Value |
|---|---|
| Train annotation SHA-256 | `f0725d0dfa790c48ee27fc3884a2a5d39dd79594da7b40a3a02e0612614ab351` |
| Image archive URL | `https://vizwiz.cs.colorado.edu/VizWiz_final/images/train.zip` |
| Archive bytes | `11,298,421,598` |
| Archive ETag | `"2a1703b5e-59afdc1e58080"` |
| Archive SHA-256 | `f31d712fe0bd6b136b100b7d5677b0006dcda64704f0b5f7af2f5f1373215d74` |
| Download receipt | `D:\CodexArtifacts\pretrained-reuse-r2-local\vizwiz-train-images-20261129-attempt-01\downloads\download-receipt.json` |
| Audit summary / identity map | `D:\CodexArtifacts\pretrained-reuse-r2-local\vizwiz-train-image-audit-20261129-attempt-01\audit-summary.json`, `image-identities.json` |
| Frozen split manifest | `D:\CodexArtifacts\pretrained-reuse-r2-local\vizwiz-splits-20261129-attempt-01\manifest.json` |

The downloaded archive's independent SHA-256 matched its receipt. All 20,523
annotation-referenced JPEGs decoded and passed ZIP CRC validation.

## Archive membership finding

The official archive contains 23,954 JPEGs, while the train annotations
reference 20,523. It also contains 3,431 extra members named consecutively
`train/VizWiz_train_00020000.jpg` through
`train/VizWiz_train_00023430.jpg`. These files have no rows in the pinned train
annotation file. Their role is not inferred, and their contents were not read,
hashed, or used. The audit records their paths and excludes them from all
identities and splits. It still fails if any annotation-referenced image is
missing, invalid, unsafe, or corrupt. This narrowly changes archive handling
to match the observed official package without admitting unlabeled images to
the dataset.

## Exact-media and label audit

- Annotated image references: 20,523.
- Exact-byte duplicate groups: 355, containing 776 image references.
- Unique image assets after exact-byte grouping: 20,102.
- Publisher answerability label vs. strict majority of ten crowd answers:
  748 train ties and 49 conflicts; 244 internal-validation ties and 6
  conflicts. These are disagreement signals, not independent relabeling.
- Publisher validation/test annotation files were not loaded.

The identity map hashes image bytes, not visual meaning. Perceptual similarity,
question correctness, answerability observability from pixels, and shortcut
reliance still require separate checks.

## Frozen development split

The split was materialized once with seed
`vizwiz-train-source-group-seed17-v3`, after incorporating exact image-byte
identities. Rows connected by normalized question text or exact image hash stay
together.

| Split | Rows | Question groups | Unique media assets | Answerable / unanswerable | Largest question group |
|---|---:|---:|---:|---:|---:|
| Train | 15,392 | 8,843 | 15,081 | 11,243 / 4,149 | 2,965 |
| Internal validation | 5,131 | 1,169 | 5,021 | 3,748 / 1,383 | 262 |

Normalized-question, image-reference, and exact-media-identity overlap are all
zero. Train and validation JSONL hashes and ordered image-ID hashes are in the
external split manifest. This internal validation is for development only;
it is not a sealed audit or publisher-held evaluation.

## Decision and next data checks

The archive and split are usable for train-only experiments after this audit
code change is committed and CI passes. Keep all 3,431 unannotated archive
members excluded. Before interpreting model quality, measure question-only,
image-only, and paired image-question baselines on this frozen split, then run
fixed-image shuffle/zero controls. Examine errors by answerability, crowd
agreement, question group, and image quality. A train score alone cannot show
that the model uses the image or that labels are visually decidable.

No Teacher or product-quality claim follows from this data gate.
