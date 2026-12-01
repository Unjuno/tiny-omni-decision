# iNaturalist CC0 cohort integrity and readout reuse (2026-12-01)

## Why this check was done

Data quality and unique source coverage matter more than trying another model
configuration on a small, already-used cohort. This check validates a concrete
observer-disjoint image cohort and determines whether it adds new evidence or
duplicates a completed frozen-feature experiment. It does not claim an
all-modality Decision result.

## Source and split integrity

The frozen metadata under `C:\CodexArtifacts\inat-birds-cc0-expansion-filtered-pages-11-30-20261029-attempt-02`
contains 921 train and 446 validation observations in eight bird taxa. Every
observation and selected image explicitly records CC0. There are 1,367 unique
observation IDs and photo IDs, and 974 observer groups. Train and validation
observer, observation, and photo identities are disjoint. The validation
observation IDs have zero overlap with the earlier 1,145/430 readout split.
Train is the same 921-row subset used in the earlier fit. The source manifest
hashes are:

- train: `362a562568910676a15b71d42233fbeb8f6811116afcb6ef22f846bcf83e8618`
- validation: `c3f846c677516b5f08c82f6ea12a39146bf9a890be66306985f202622d6ddcc0`

The sealed audit was not materialized or read. The source is a frozen response
from the live iNaturalist API, not a versioned dataset release.

## Media integrity and implementation correction

Re-acquired all 1,367 source images into a separate, non-Git artifact directory.
The initial pass caught nine PNG responses because the inherited downloader
accepted PNG URLs but only JPEG response MIME. The goal worktree's downloader
now accepts JPEG and PNG while retaining HTTPS-host, photo-ID, CC0, response
size, decode, EXIF stripping, and output no-overwrite checks. A mocked PNG
response regression test was added. The nine failed rows were retried alone;
all nine then passed.

The completed local media artifact is
`C:\CodexArtifacts\inat-birds-cc0-expansion-media-20261201-attempt-01`.
All 1,367 files were rehashed against their manifests. Compared with the
previously cached receipt, all 1,367 `media_sha256`, normalized RGB, and
perceptual hashes matched exactly. Cross-split exact download/media/RGB hash
overlaps are zero; perceptual hash distance <=4 overlaps are zero. The
reconstructed PNG media totals 457,096,229 bytes. It remains outside Git and
is retained for possible visual data review or feature extraction.

## Existing frozen-feature result; no duplicate fit

The exact frozen-feature cohort and linear readout already exist locally, so
this turn did not fit or rescore a model. The run used VideoPrism-B
`google/videoprism-base-f16r288`, pinned revision
`be719a406d563b66f0ac969e7c94bab8e997c81a`, checkpoint SHA-256
`61fa62eedbe4f8d4ba76a99a8b79abd0137426a4931c48204ab70446b6411f29`,
8 repeated image frames, 288-pixel preprocessing, mean-pooled 768-wide frozen
features, and a 6,152-parameter 768-to-8 linear readout. It used seed 17 and
selected by minimum validation NLL. Source metadata hashes and feature-cache
hashes are in the accompanying manifest.

On the 446 observer-held-out validation records, the saved checkpoint selected
at epoch 4 scored 71.08% accuracy, 66.24% macro accuracy, NLL 1.4023, Brier
0.4689, and ECE-15 0.1745. Selected-checkpoint train accuracy was 81.32% and
train NLL 0.6793, a 10.25-point accuracy gap and 0.7229 NLL gap. By epoch 29,
train accuracy reached 100%, while validation accuracy was 69.96%, NLL 2.0876,
Brier 0.5067, and ECE-15 0.2368. This is direct readout overfitting evidence.

The weakest validation classes were Northern Cardinal (9/25 correct) and
American Robin (18/41). The largest confusion counts were Northern Cardinal to
House Sparrow (11/25) and American Robin to House Sparrow (17/41). Counts are
small and do not establish annotation error; they identify where image review
and additional independent examples would be valuable. This result is a narrow
eight-taxon image classification probe, not general image understanding or a
typed-option multimodal Decision score. It is far below the 95-98% aspiration.

A deterministic visual screen sampled two validation images per taxon (16
total, seed 20261201). Labels appeared plausible in the sampled images and no
obvious gross mismatch was seen, but several birds were small, distant, or
partly occluded. This is a limited, label-visible spot check, not an annotation
audit; it supports inspecting weak-class examples and collecting clearer,
independently grouped records rather than assuming every miss is a model issue.
The contact sheet is retained outside Git at
`C:\CodexArtifacts\inat-birds-cc0-validation-spotcheck-20261201.png`.

## Interpretation and next data action

The source splits are clean by observer identity and exact/perceptual media
checks, so this cohort is useful development evidence. Yet the class support is
uneven (49-175 train; 25-80 validation per class), and the readout overfits
strongly. The result cannot isolate whether the ceiling comes from image
ambiguity, limited independent examples, class imbalance, the frozen
representation, or the linear readout. Do not repeat this same fit. Prioritize
independently grouped examples for the weak taxa, inspect a blinded sample of
their labels/images for ambiguity, and use a new predeclared validation cohort
before changing representation or capacity. Keep this task separate from the
multimodal product-quality gate.

## Reproduction and artifacts

- Metadata train/validation hashes: see above.
- Download summary and both media-manifest hashes: accompanying JSON manifest.
- Prior feature array SHA-256:
  `f198750082a71c92f939ddfc03f8df1f2fc362a59757d50e8dfb8f01ba065ecc`.
- Prior best readout SHA-256:
  `1d70389ccc50cf8208d88f1cd4b3b03565d2f5c28ee27417f65d6effb9ae31b1`.
- Prior validation predictions SHA-256:
  `0fc854c25a8d9887674c12fb1b6af50a97992baf886d9bbdfd2f3b89b490fbeb`.
- New model fit/evaluation: none; the saved result exactly matches this
  metadata and validation cohort.
- GPU use: none. New acquisition size: 457,096,229 bytes. No paid compute.
- Focused tests: 5 passed. Ruff: passed for the downloader and tests.
