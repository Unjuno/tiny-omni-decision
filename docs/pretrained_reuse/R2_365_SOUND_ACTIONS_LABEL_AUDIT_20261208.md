# 365 Sound Actions pinned label audit — 2026-12-08

## Disposition

`PINNED_TRAINING_LABELS_AUDITED_EXPLORATORY_ONLY`. The v2 label archive is
reproducible and its publisher correction script reconciles the released
consensus with the three independent rater files. The observed agreement is
moderate, 31 of 365 items have no majority, and the source has only one
recordist. This is useful evidence about annotation quality for a narrow
sound-shape task; it is not a quality-pass corpus, an independent-recordist
evaluation, or evidence that both audio and video are required.

## Pinned data and audit evidence

- Publisher: fourMs Lab, University of Oslo; Zenodo record `23971067`, version
  2; DOI `10.5281/zenodo.23971067`.
- Publisher-stated license: CC BY 4.0. The record describes all 365 recordings
  as made by one named recordist.
- `sound-actions-labels.zip`: 58,315 bytes, SHA-256
  `c08d18a856c3ef10879e7a7c4b6b95d5ddc05f1f878670ee309013440e4ad601`.
- The three rater CSVs, combined labels, master labels, correction program, and
  correction log all match the hashes in the pinned `SHA256SUMS.txt`.
- Aggregate audit receipt:
  `D:\CodexArtifacts\pretrained-reuse-r2-local\sound-actions-data-audit-20261207-attempt-02\quality-audit.json`
  (SHA-256
  `7a00a49166f3d01dc29c56ba79ec0e2d7c03a3b8289390083c3151fb20890641`).
- Reusable CPU audit implementation and tests:
  [`audit_365_sound_actions_labels.py`](../../scripts/audit_365_sound_actions_labels.py)
  and [`test_audit_365_sound_actions_labels.py`](../../tests/test_audit_365_sound_actions_labels.py).
- Primary source: [pinned Zenodo v2 record](https://zenodo.org/records/23971067)
  and the [label study paper](https://doi.org/10.5334/tismir.223).

## Measured annotation quality

| Check | Result |
|---|---:|
| Items / independent raters | 365 / 3 |
| Publisher consensus | 126 impulsive, 125 iterative, 83 sustained, 31 unknown |
| Rater agreement size | 158 unanimous, 176 with 2 of 3, 31 with no majority |
| Free-marginal multi-rater kappa, including unknown | 0.4581 |
| Nominal Krippendorff alpha, excluding abstentions | 0.3967 |
| Consensus mismatches after the publisher correction rule | 0 |
| Prior stale-consensus cells listed in publisher correction log | 39 across 35 items |

The 31 `unknown` items are genuine no-majority cases and must remain explicit;
they must not be forced into a hard class or removed to improve a score. The
correction rule and matching aggregate counts were checked from the pinned
three-rater labels. The audit did not read or hash audio/video media, load a
model, use a GPU, fit/evaluate a model, or access any sealed audit.

## Remaining data gates

- The corpus has one recordist and no official train/validation/test split.
  Recording dates and item count do not establish independent source groups.
- The rater labels describe sound-shape perception. They are not separate
  audio-only, video-only, and joint targets, so this audit cannot show that
  both modalities are necessary or that fusion helps.
- The publisher notes that many clips contain multiple operations. A single
  clip-level category can hide within-clip temporal structure.
- At 365 items, the source remains far below the roadmap's provisional 1,000
  example / 200 independent-group quality screen.

Keep this source for a separately declared, low-power exploratory study only
if its narrow question is worth the single-recordist limitation. Do not use it
to select product checkpoints or claim broad multimodal quality. The original
2026-12-07 source screen remains a historical record of what had been inspected
at that point; this follow-up records the subsequent label-only audit.
