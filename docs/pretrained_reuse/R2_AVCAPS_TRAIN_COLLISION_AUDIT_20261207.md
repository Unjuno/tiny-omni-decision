# AVCaps TRAIN caption-collision audit — 2026-12-07

## Decision

**Preserve all annotated positives; leave unannotated pairs unknown.** The
TRAIN captions are multi-positive supervision. A one-caption/one-video
conversion would create false negatives because captions recur across distinct
videos. This audit only fixes the target contract; it does not admit AVCaps for
media use or model fitting.

## Pinned input and method

- Source: Zenodo record `14536325`, version 1, official
  `train_captions.json` only.
- Input: 1,586,387 bytes; SHA-256
  `583ceb03a913d53e9483fcd1912783b5fa004fbeff35ec093a5190b2c2ac16ba`.
- 1,661 TRAIN video IDs were read. No validation/test captions, media, model,
  features, or sealed audit were accessed.
- Captions were normalized with Unicode NFKC, casefolding, and Unicode word
  tokenization; duplicates within a clip were counted once. Raw caption text is
  not written to the output.
- A positive index maps each normalized caption to every TRAIN clip annotated
  with it. A clip with no matching annotation is **unknown**, not a negative.
  The labels do not establish that every valid caption for a clip was recorded.

## Observed collisions

| Caption family | Unique normalized captions | Shared across multiple clips | Caption-to-clip links for shared captions | Distinct affected clips | Largest positive set |
|---|---:|---:|---:|---:|---:|
| Audio | 4,438 | 154 | 431 | 374 | 22 clips |
| Visual | 5,807 | 136 | 370 | 313 | 11 clips |
| Human audio-visual | 5,974 | 108 | 292 | 252 | 10 clips |
| GPT audio-visual | 4,982 | 1 | 2 | 2 | 2 clips |

For human audio-visual captions, 252/1,661 clip records (15.17%) share at least
one normalized caption with another clip. These are observed annotation
collisions, not proof that the underlying videos are duplicates or that
unannotated clips are negatives. The earlier structural preflight's unique
caption counts used a different normalization and counted strings within
records; this audit's algorithm and counts are separately pinned here.

## Required decision-target contract

For caption `c`, define `P(c)` as the set of TRAIN video IDs explicitly
annotated with `c`.

- Any video in `P(c)` is a known positive.
- Any video outside `P(c)` is unknown unless an independent, reviewed source
  explicitly establishes a negative for the fixed task.
- Every video in `P(c)` must stay positive when constructing options. Never
  sample another known positive as a distractor.
- Keep all annotations for a video in one split. The current published random
  clip split is not source/uploader-disjoint and remains unsuitable for
  independent model selection.
- Do not turn this retrieval-style caption relation into a single-target
  benchmark or use caption quality as generic audiovisual Decision accuracy.

The helper functions and tests implement normalization, the complete
multi-positive index, and the positive/unknown distinction. The model/data
pipeline was not changed because source-asset rights and uploader-independent
splits remain unresolved.

## Artifacts and verification

- Reproduction script:
  [`audit_avcaps_train_caption_collisions.py`](../../scripts/pretrained_reuse/audit_avcaps_train_caption_collisions.py)
- Tests:
  [`test_audit_avcaps_train_caption_collisions.py`](../../tests/test_audit_avcaps_train_caption_collisions.py)
- Machine-readable receipt:
  [`avcaps-train-caption-collision-audit-20261207.json`](../../manifests/pretrained_reuse/avcaps-train-caption-collision-audit-20261207.json)
- Raw captions were read from the pre-existing external TRAIN-only artifact and
  were not copied into Git.

Focused tests: 7 passed. Ruff: passed after correction. No model, GPU, media,
validation/test split, sealed audit, or paid compute was used.
