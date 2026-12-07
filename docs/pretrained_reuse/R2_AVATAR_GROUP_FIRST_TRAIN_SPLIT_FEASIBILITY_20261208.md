# AVATAR TRAIN group-first split feasibility — 2026-12-08

## Finding

The frozen 11,995-row cross-source AVATAR TRAIN choice table is one connected
component when rows are linked by their audio query source group and four
candidate source groups. Candidate assets are also one connected component.
Consequently, partitioning these already-built choice rows cannot create
multiple source-disjoint folds while retaining the complete connected set.

A train-only dry run instead assigned the 2,268 source-video groups to five
folds **before** constructing choices. The existing builder then generated
11,868 of 11,995 rows (98.94%); the remaining 127 failed its combined
same-category-positive / three-distinct-negative eligibility check. The five
folds contain 424–474 source groups and 73–78 categories each. The builder
reported four distinct categories and source groups per generated choice, and
there was zero cross-fold source-group or candidate-asset overlap.

| Fold | TRAIN source rows | Source groups | Categories | Choices generated | Skipped |
|---:|---:|---:|---:|---:|---:|
| 0 | 2,609 | 464 | 78 | 2,560 | 49 |
| 1 | 2,281 | 424 | 77 | 2,252 | 29 |
| 2 | 2,253 | 434 | 73 | 2,232 | 21 |
| 3 | 2,421 | 474 | 76 | 2,403 | 18 |
| 4 | 2,431 | 472 | 76 | 2,421 | 10 |

This supports a concrete data-pipeline correction: assign source groups to a
fold first, then build each fold's candidate pool and choices only from that
fold. It does not make the existing post-pairing rows safe to split retroactively.

## Reproduction and provenance

- Pinned dataset metadata revision: `mipal/AVATAR@a7f0146ff704799d044133e61137836cacc1c233`.
- TRAIN annotation tree: 19,159 JSON files / 214,159,851 bytes; canonical
  sorted relative-path + per-file-SHA-256 digest
  `4c17a0bdbd7d488bced018404ce71be5659d27273efcfdec9e1cdfffd16eb651`.
- Existing choice TRAIN sidecar SHA-256:
  `90adbf04450e0854fdb379dbcceb6aaa73790b205c08f1cf6c2cb786b6710a57`.
- External aggregate receipt:
  `D:\CodexArtifacts\pretrained-reuse-r2-local\avatar-group-first-split-20261208-attempt-01\group-first-audit.json`
  (SHA-256
  `ead482facbbb0bd793172c590ca7b11d26dda6e7054a13ab3b7b928ee0a56605`).
- Reusable implementation and CPU tests:
  [`audit_avatar_group_first_split.py`](../../scripts/audit_avatar_group_first_split.py)
  and [`test_audit_avatar_group_first_split.py`](../../tests/test_audit_avatar_group_first_split.py).

The fold assignment is the full SHA-256 integer of `seed + NUL + source-group`
modulo five, with seed 17. Choices require one same-category candidate from a
different source group and timestamp, plus three candidates from distinct
other categories and source groups within the same fold. The script refuses a
different sidecar hash, reads only the pinned TRAIN annotation directory, and
does not write any choice rows.

## Limits and disposition

This is structural TRAIN-only feasibility evidence, not a new fit, validation
result, or quality pass. It does not verify semantically hard distractors,
candidate-asset-aware confidence intervals, or that both audio and video are
necessary for a useful decision. The task remains a constructed cross-source
sound-category match. The AVATAR annotations declare CC BY 4.0, but its source
videos derive from VGGSound/YouTube and item-level rights for the underlying
videos remain unresolved; this audit does not admit them for product training.
The previous validation is exposed and was not read here. No validation/test
annotations, media, model, GPU, training, or sealed audit were accessed.
