# Open Images TRAIN negative-label consistency audit — 2026-12-08

## Decision

**Partial label-coherence pass; still not admitted for model fitting.** On the
pinned TRAIN annotations, no explicit in-house negative image/class pair had a
same-image/class human bounding box, while 4,402,994 in-house positive pairs
did have at least one such box. This is a useful consistency check and a
positive join sanity check. It does not establish that all negatives are true,
that every image is visually observable, or that the source is suitable for a
general multimodal Decision model. The existing per-image rights gate remains
open.

## Scope and sources

The audit used only the Open Images TRAIN image-level human-label CSV and TRAIN
box CSV. It did not read validation/test annotations, retrieve image pixels,
load a model, use a GPU, fit a model, or inspect sealed-audit data. It compared
exact `(ImageID, LabelName)` keys. Missing label rows were never interpreted as
negative.

- Human image labels: [official V5 file](https://storage.googleapis.com/openimages/v5/train-annotations-human-imagelabels-boxable.csv), 376,764,810 bytes, SHA-256 `f9bec2d40b4e12d67c9f726292b5db88285713267fc3dc6496ae72839b2fd9de`.
- Human boxes: [official TRAIN file](https://storage.googleapis.com/openimages/2018_04/train/train-annotations-bbox.csv), pinned GCS generation `1524991948750220`, 1,194,033,454 bytes, SHA-256 `0646f6a18872519da5eb89a6420d23c1202bfb44c62f89bea8d1621817234309`.
- The official [V5 annotation documentation](https://storage.googleapis.com/openimages/web/download_v5.html) defines `verification` as in-house human verification, `crowdsource-verification` as Crowdsource-app labels, and `xclick` boxes as manually drawn; `activemil` boxes are described as human-verified to IoU > 0.7.

## Results

| TRAIN annotation check | Result |
|---|---:|
| In-house verified image/class pairs with Confidence=0 | 2,210,919 |
| Same negative pairs with an `xclick` box | 0 |
| Same negative pairs with an `activemil` box | 0 |
| In-house verified positive image/class pairs | 6,448,791 |
| Positive pairs with at least one human box | 4,402,994 |
| Positive pairs with a human box by source | `xclick` 3,751,839; `activemil` 1,551,606 |

The per-source positive counts overlap and should not be added. Their union is
4,402,994 exact image/class pairs.

The source-agreement diagnostic separately found 8,659,710 in-house
`verification` rows and 337,085 `crowdsource-verification` rows, but **zero
overlapping image/class keys**. Those Crowdsource labels therefore cannot
corroborate the in-house decisions on identical items in this release. This is
not evidence that either source is wrong.

The positive-box intersections confirm that the image/class join is working.
The zero negative-box intersections mean no direct contradiction was found in
these annotations. They do not prove negative-label completeness: box
annotations cover a subset of classes and positive objects, and lack of a box
is not evidence of absence. The cross-source rows are not evidence of
independent raters beyond the publisher's source tags.

## Reproduction and artifacts

Source branch HEAD before this audit: `7abfd3fa9bb34c67bb71e7d681898778fd8d99a1`.
Both CSVs and the aggregate JSON are retained outside Git under
`D:\CodexArtifacts\pretrained-reuse-r2-local\open-images-label-consistency-20261208-attempt-01\`.
The aggregate receipt is
[`open-images-train-negative-label-consistency-20261208.json`](../../manifests/pretrained_reuse/open-images-train-negative-label-consistency-20261208.json).

Commands:

```powershell
py -3 scripts/pretrained_reuse/audit_open_images_cross_source_agreement.py `
  --labels D:\CodexArtifacts\pretrained-reuse-r2-local\open-images-label-consistency-20261208-attempt-01\train-human-verified-labels.csv `
  --output D:\CodexArtifacts\pretrained-reuse-r2-local\open-images-label-consistency-20261208-attempt-01\cross-source-agreement.json `
  --expected-sha256 f9bec2d40b4e12d67c9f726292b5db88285713267fc3dc6496ae72839b2fd9de

py -3 scripts/pretrained_reuse/audit_open_images_negative_box_conflicts.py `
  --labels D:\CodexArtifacts\pretrained-reuse-r2-local\open-images-label-consistency-20261208-attempt-01\train-human-verified-labels.csv `
  --boxes D:\CodexArtifacts\pretrained-reuse-r2-local\open-images-label-consistency-20261208-attempt-01\train-annotations-bbox.csv `
  --output D:\CodexArtifacts\pretrained-reuse-r2-local\open-images-label-consistency-20261208-attempt-01\negative-box-conflicts.json `
  --expected-labels-sha256 f9bec2d40b4e12d67c9f726292b5db88285713267fc3dc6496ae72839b2fd9de `
  --expected-boxes-sha256 0646f6a18872519da5eb89a6420d23c1202bfb44c62f89bea8d1621817234309
```

Focused CPU tests cover exact joins, duplicate/source conflicts, explicit
hashes, and fail-closed confidence parsing. No image, model, GPU, validation,
or test payload was used.

## Remaining gates

This evidence improves confidence in the *internal consistency* of the
explicitly verified training labels. It does not clear rights: the existing
Open Images screen records a publisher disclaimer on image-specific licensing.
Before fitting, select a bounded train-only cohort, verify each chosen image's
original landing-page license and attribution, and freeze uploader-grouped
splits. Then define an auditable supplied-option Decision task and validate
candidate-order invariance. No model-quality claim follows from this audit.
