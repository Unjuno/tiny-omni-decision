# VizWiz train-only image-quality proxy audit — 2026-11-29

## Result and scope

This is a descriptive data-quality audit of the already frozen VizWiz-derived
train split. It measured low-level image properties for all 15,081 unique exact
media assets referenced by 15,392 train rows. It did not load publisher
validation/test annotations, the sealed audit, or any model outputs, and it did
not change labels, remove records, or retrain a model. No image pixels or
row-level questions/IDs are included in the result artifact.

The unanswerable-majority label (0) has lower mean encoded image size,
lower low-resolution edge/sharpness proxies, and higher near-black/near-white
fractions than answerable-majority label (1). This is consistent with image
quality or observability being one possible contributor to the class
asymmetry. These are associations only: content, camera, framing, and JPEG
processing are confounded. The proxies do not determine whether the required
visual evidence is actually present, nor do they identify causal effects.
They must not be used to relabel or filter training examples.

## Frozen inputs and local output

| Input or artifact | SHA-256 / value |
|---|---|
| Train JSONL | `7526cfeec4dd6c35ffec18816a421ea1ecb1fb12a6ca364c5b97834fc6230738` |
| Split manifest | `86d065c347e0d1db4f6c093f118d90205c41a05806b192e1a7ff5fc6b8a7964f` |
| Exact-media identity map | `feda6851aae8fd061803ec1f32476d3a5c58bb9cc96b6e2a295061208b993dba` |
| Previously verified train image archive | `f31d712fe0bd6b136b100b7d5677b0006dcda64704f0b5f7af2f5f1373215d74` |
| Aggregate result JSON | `de3d1643c9f74d9103ac74140db03f0b028db7716c0b60c92192fda8a639526a` |

The result JSON is stored outside Git at
`D:\CodexArtifacts\pretrained-reuse-r2-local\vizwiz-train-image-quality-20261129-attempt-01\train-image-quality.json`.
The script verifies the frozen train, split, identity-map, archive receipt,
archive size and ETag, then hashes each referenced image before extracting
features. It reads only referenced train members from the verified archive.
The crowd-stratum summary is descriptive; the conflict subset has only 49 rows
and is too small for a stable subgroup claim.

## Method

For each unique image, the audit records original width/height/aspect ratio and
encoded bytes, then converts a Lanczos thumbnail no larger than 96×96 to
grayscale. It computes grayscale mean/standard deviation, fractions at or below
8 and at or above 247, mean absolute finite differences, and variance of a
four-neighbor discrete Laplacian. These are inexpensive fixed-resolution
proxies, not a learned quality score or a human observability judgment.

Class means are row-weighted, so an exact image referenced by multiple
questions contributes once per row. Difference intervals use 1,000 percentile
bootstrap replicates (seed 17), resampling connected components formed by
normalized question and exact image SHA-256. The intervals are descriptive;
they do not adjust for the multiple proxies inspected or remove the listed
content and acquisition confounds.

## Measurements

Differences below are label 0 minus label 1. The interval is a 95% connected
source-group bootstrap interval.

| Feature | Label 0 mean | Label 1 mean | Difference [95% interval] |
|---|---:|---:|---:|
| Encoded bytes | 446,246 | 491,396 | −45,151 [−66,800, −32,491] |
| Mean absolute gradient, 96px | 7.374 | 9.238 | −1.864 [−2.274, −1.469] |
| Laplacian variance, 96px | 1,140.79 | 1,700.58 | −559.79 [−652.81, −462.43] |
| Near-black pixel fraction, 96px | 0.0589 | 0.0317 | +0.0271 [+0.0201, +0.0328] |
| Near-white pixel fraction, 96px | 0.0487 | 0.0240 | +0.0247 [+0.0145, +0.0350] |
| Grayscale mean, 96px | 110.49 | 111.56 | −1.071 [−2.711, +0.221] |
| Grayscale standard deviation, 96px | 55.93 | 57.26 | −1.322 [−2.600, +0.022] |

Width, height, and aspect-ratio intervals include zero. Thus the observed
separation is mainly in encoded size and coarse edge/extreme-intensity
proxies, not a large average brightness or geometric shift. The reported
intervals describe sampling variation across the defined source groups, not
uncertainty from alternate feature definitions or confound adjustment.

As an exploratory stratification, the row-weighted median encoded size / mean
absolute gradient / Laplacian variance were 380,138 bytes / 6.97 / 769 for the
3,663 label-0 rows whose crowd majority agreed with the publisher label, versus
428,781 bytes / 8.82 / 1,354 for 10,932 agreeing label-1 rows. Among tied rows,
the corresponding medians were much closer: 409,050 / 7.86 / 1,113 for label 0
(437 rows) and 415,255 / 7.97 / 1,040 for label 1 (311 rows). This pattern is
consistent with a data-property association persisting in the majority-agree
strata, while the tied strata look more similar on these proxies. These are
descriptive medians, with no subgroup bootstrap or adjustment for content and
acquisition differences; do not interpret them as evidence that visual quality
causes the label or as an estimate of human observability. The 49-row conflict
stratum is not used for a stable comparison.

## Interpretation and next gate

This strengthens the case that data characteristics may contribute to the
observed answerability imbalance. It does not distinguish genuinely
unobservable images from difficult questions, weak crowd consensus, camera
processing, or different scene content. Do not call this a verified label
quality problem and do not change the Path A training corpus based on it.

The train-only blinded visual-observability packet remains unanswered. Its
response CSV must be completed, frozen, and hashed before consulting its
separate private answer key. Until then, per-example human observability stays
`UNKNOWN`. Publisher validation/test and sealed audit remain unopened. The next
useful evidence is the blind review, followed by a pre-registered train-only
analysis that joins the human judgments to crowd strata only after the review
responses are frozen.

## Reproduction and tests

Run `python -m scripts.audit_vizwiz_train_image_quality` with the frozen train,
split manifest, identity manifest, prior download receipt and verified image
archive paths; use a new output path outside the repository. The entry point
rejects paths/data that do not match the pinned receipts. CPU tests are in
`tests/test_audit_vizwiz_train_image_quality.py`; this audit requires no model
or GPU.
