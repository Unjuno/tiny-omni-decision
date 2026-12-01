# Open Images: explicit-label multiple-choice coverage audit

Date: 2026-12-01 (Asia/Tokyo)

## Question and protocol

The prior metadata audit found many explicit binary labels, but that alone does
not show that this source can support a supplied-option Decision task. This
follow-up asks whether one image has at least one selected class explicitly
verified present and three other selected classes explicitly verified absent.
Only those four labels are used for an individual candidate item; unobserved
classes are never treated as negative. If an image has multiple explicit
positives, each positive can form a separate candidate set with three explicit
negative choices.

The audit is metadata-only and uses the exact four Open Images files pinned in
[`open-images-selected-class-metadata-audit-20261201.json`](../../manifests/pretrained_reuse/open-images-selected-class-metadata-audit-20261201.json).
It uses the same seed-17 author-group split and excludes authors found in the
publisher validation metadata, exact ImageID/OriginalMD5 overlaps, repeated
train OriginalMD5 values, disallowed declared license values, and conflicting
human votes. It does not read image pixels, publisher validation labels, test
data, or sealed audit data.

## Result

| Split | Images with any selected labels | Images supporting ≥1 valid four-choice item | Contributing authors | Potential four-choice sets |
|---|---:|---:|---:|---:|
| Train | 246,825 | 124 | 122 | 188 |
| Internal development | 62,958 | 34 | 32 | 60 |

Potential sets are not independent examples: multiple option sets may come
from the same image. Train and development have no author overlap by
construction. No complete 15-class label row exists in either split. Only 10
classes contribute a positive answer in train and 6 in development; person and
tree dominate. Per-class image and option-set counts are in the JSON receipt.

## Decision

The explicit-label coverage is far too small and concentrated to justify a
four-choice image benchmark or a new model fit. The earlier 405,268 binary
image-label pairs do not translate into broad same-image option coverage.
Open Images remains **not admitted**: the publisher's metadata license does
not warrant each image's rights, and the old probe also failed image
perturbation controls. Do not download media or infer visual quality from this
metadata audit. A future data path needs a source with clearer per-asset rights,
better same-example option coverage, and independent-group support before
feature extraction.

## Reproducibility

- Script: `scripts/pretrained_reuse/audit_open_images_mc_coverage.py`
- Seed: 17
- Receipt: `manifests/pretrained_reuse/open-images-mc-coverage-audit-20261201.json`
- Receipt SHA-256: `446F344AAB818BD16E78A3A568B876AA086B71D4F80E9FC01A25BBCBE24D4E6B`
- Command: `python scripts/pretrained_reuse/audit_open_images_mc_coverage.py --train-metadata <pinned-train.csv> --official-validation-metadata <pinned-validation-metadata.csv> --human-labels <pinned-human-labels.csv> --class-descriptions <pinned-class-descriptions.csv> --output manifests/pretrained_reuse/open-images-mc-coverage-audit-20261201.json`
- Verification: full Ruff passed; full CPU suite passed (3,207 passed, 11 skipped); JSON parsed successfully.
- No image, model, GPU, publisher validation labels, or test/audit data were used.
