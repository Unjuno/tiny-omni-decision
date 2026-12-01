# BSD10k v1.2 audio Decision data preflight — 2026-12-01

## Disposition

`METADATA_AUDIT_PASS; LICENSE-FILTERED_AUDIO_CANDIDATE; NOT_ADMITTED_FOR_FIT`.
This is a promising new environmental-audio source for a task-specific Path A
probe. It is not a multimodal dataset and does not establish the user's wider
audio/video/image/text product quality. No audio or precomputed model features
were downloaded or opened, and no model or GPU was used.

The public BSD10k development labels are already visible and the dataset was
used by DCASE 2026 systems. Its group-held-out validation can be development
data, but it is not a blind audit. DCASE's separate evaluation release is a
possible future blind audio audit because its labels are withheld and the
publisher says it does not overlap BSD10k development; its per-file rights,
checkpoint overlap conditions, and an evaluation route still need to be
verified before use.

## Pinned source and rights

- Zenodo record `19868804`, DOI `10.5281/zenodo.19868804`, version `1.2`,
  published 2026-04-28. The official record marks the dataset compilation
  CC BY 4.0. Its README states that the audio files retain their individual
  Freesound licenses and that NC files must be excluded in commercial use.
- The record describes 10,956 manually labeled sounds, 35.25 hours, 23
  second-level classes, an annotator confidence score, and source uploader and
  license metadata. Audio lengths vary from about 0.01 to 30 seconds.
- The current repository audio allowlist is CC0-1.0 and CC-BY-4.0. It admits
  **7,148** source rows (3,334 CC0 and 3,814 CC BY 4.0) for possible product
  work. It excludes 2,156 CC BY 3.0 rows because that version is outside the
  current code allowlist, plus 1,240 NC rows and 412 Sampling+ rows. The
  dataset-level CC BY grant does not override individual sound licenses.
- Confidence scores on the 7,148 allowlisted rows: 59 score 1, 498 score 2,
  2,210 score 3, 3,961 score 4, and 420 score 5. Scores 4–5 cover 4,381 rows
  (61.3%). These are the annotator's self-reported confidence, not independent
  multi-rater agreement.
- The metadata ZIP is 2,726,927 bytes (Zenodo MD5
  `4c62c705fc39b83cd351098ab314274c`, SHA-256
  `c090b97e5cdac221f867d5a970b0a8326833e57cfe586c5886494170b25413f1`). Its
  BSD10k CSV member is 4,436,641 bytes, SHA-256
  `d9059aa56fff0f8aa9556415ab18acd40bd457605dbdbfc4670b1088cfde05cd`.
  The official `audio.zip` is 8,576,285,410 bytes (about 8.0 GiB compressed;
  11.2 GB uncompressed per the README). It was **not** downloaded.

## Metadata integrity and group split

The pinned CSV has 10,956 unique `sound_id` values, no missing required labels,
confidence values, uploaders, or license URLs, and 2,481 uploader groups.
After the conservative audio-license filter, 1,694 uploader groups remain.
Using seed 17, a deterministic five-fold greedy stratification keeps each
uploader in one fold; folds 0–3 form train and fold 4 is public development
validation:

| Split | Examples | Unique source assets | Uploader groups |
|---|---:|---:|---:|
| Train | 5,623 | 5,623 | 1,373 |
| Validation | 1,525 | 1,525 | 321 |

Uploader and `sound_id` overlap are both zero. The train sample-ID hash is
`88c6b59d65332c3625e2d5d420f401266c1b4e3fe4cfb613aff6075f74493bb5`; the
validation sample-ID hash is
`78ff1778c8115d4174abb06407ca48b88fe0c14acb8c778faa9ccfccf4826a97`.
The validation set has only 24–29 examples for six classes. The class
`ss-s` is especially source-concentrated: 136 of its 179 allowlisted examples
(75.98%) come from one uploader. The group split is therefore more meaningful
than a clip-random split, but its per-class uncertainty will remain wide and
must be reported rather than repaired by moving clips between groups.

The metadata has no audio content hashes. Re-uploads under different
Freesound IDs or different uploaders cannot be ruled out until the licensed
media subset is available for exact/perceptual audio-identity checks. Titles,
tags, and descriptions may expose class information; they are excluded from
the proposed audio-only model input. BSD10k's released CLAP text embeddings
also use those metadata fields and were not accessed.

## Task and audit boundary

The candidate task is 23-way Broad Sound Taxonomy audio classification with
full per-class metrics and class-balanced/hierarchical reporting. A
four-option Decision adaptation would need a pre-frozen option sampling rule;
no random or sibling-class distractors have been generated. Do not simplify to
the five parent classes to inflate Accuracy. The label is a single taxonomy
category, not an action, temporal outcome, or both-input-required target.

The DCASE 2026 task page states that its separate evaluation set contains
roughly 2,000 manually labeled Freesound sounds uploaded after 2025-04-01, does
not overlap the development datasets, and is distributed without labels for
inference. It also prohibits annotating those sounds for training and bars
external data or pretrained models containing Freesound uploads after that
cutoff. Treat that set only as a prospective sealed audio audit after checking
the pinned encoder's data provenance and per-file audio licenses. No DCASE
evaluation media, metadata, labels, or predictions were accessed here.

## Reproducibility and remaining gates

- Metadata input directory:
  `D:\CodexArtifacts\pretrained-reuse-r2-local\bsd10k-metadata-audit-20261201-attempt-01\`
- Authoritative generated receipt:
  `D:\CodexArtifacts\pretrained-reuse-r2-local\bsd10k-metadata-audit-20261201-attempt-04\audit.json`,
  SHA-256 `7358b93faadd38ca4a0af0a6cee71e548c967e0f8f93343a9e239d0f5c358c6f`.
- A preliminary metadata-only attempt-03 partition is retained unchanged; it
  is superseded and must not be treated as a sealed audit or selected split.
- Audit code: `scripts/pretrained_reuse/audit_bsd10k_metadata.py`.
  Regression tests: `tests/test_audit_bsd10k_metadata.py`.
- No training, inference, media access, feature extraction, sealed evaluation,
  checkpoint change, or paid compute occurred.

Before a Path A fit, the next gates are: (1) pin an audio encoder and prove its
license, Freesound date exposure, preprocessing, parameter count, and local
runtime; (2) acquire only the per-file CC0/CC-BY-4.0 subset through an
authorized ordinary source route; (3) verify file count, decode integrity,
duplicate/perceptual media identities, durations, and uploader split; (4)
freeze option construction and random/sibling-hard-negative baselines; (5)
check label-only and metadata-only shortcuts; and (6) confirm a separate
label-hidden audit route. The source is not admitted for model fitting until
these checks pass.

## Primary sources

- [Zenodo BSD10k v1.2 record](https://zenodo.org/records/19868804)
- [Official DCASE 2026 Heterogeneous Audio Classification task](https://dcase.community/challenge2026/task-heterogeneous-audio-classification)
- [Freesound Labs dataset catalog](https://labs.freesound.org/datasets/)
