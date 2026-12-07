# Open Images TRAIN per-item rights pilot — 100 uploader groups

## Result

The expanded, label-blind pilot checked 100 metadata-selected TRAIN images from
100 distinct uploader profiles. Eighty-two Flickr pages exposed a machine-
readable CC BY 2.0 license link, three exposed a different CC license, fourteen
returned 404, and one page had no machine-readable CC license link.

This is a coverage pilot, not a population-rate estimate and not legal clearance.
The Open Images project explicitly disclaims warranties about each image's
license and instructs users to verify image licenses individually. CC BY 2.0
allows commercial reuse subject to attribution, but its deed warns other rights
such as privacy and publicity can limit reuse. A page's license display does not
prove that the uploader controls all rights. Therefore **the source remains
not admitted for fitting**. No image pixels were fetched.

## Pinned inputs and method

- Open Images TRAIN metadata: 1,743,042 rows, 638,407,721 bytes,
  SHA-256 `05f3d68dbbb03728d1a37e51479f4f35c062b871e1a6cae8c4cefbe0e0c80ed0`,
  GCS generation `1526567626302755`.
- Official source README revision:
  `openimages/dataset@077282972acd0ad8628f1526760ad239a38a8a97`,
  `READMEV2.md` SHA-256
  `5040cb31f94bcdabf687f23f6ec35925f86123359783fd1270ada9bd0cd4f5ab`.
- Selection used seed 17 and the minimum SHA-256 rank of `17:ImageID` for each
  distinct author-profile group among TRAIN rows marked CC BY 2.0. The first 20
  rows reuse the previously audited pilot. The next 80 are the following ranks;
  they were checked once, without re-fetching the prior pages. No labels or image
  pixels were used to select the sample.
- The combined sample has exactly 100 distinct uploader groups and 100 distinct
  ImageIDs. The visible-license share is 82/100; this fraction must not be
  generalized to the full dataset.
- The checker fetched landing-page HTML only, with a 1.5-second delay between
  incremental page requests. It did not request image URLs. Row-level page URLs,
  author names and image IDs are retained only in external artifacts; none are
  committed to Git.

## Findings

| Landing-page result | Count |
|---|---:|
| Page shows CC BY 2.0 | 82 |
| Page shows a different CC license | 3 |
| Page unavailable (HTTP 404) | 14 |
| HTTP 200, no machine-readable CC license | 1 |
| Total checked / distinct uploader groups | 100 / 100 |

The 82 matching pages are candidates for a later rights-cleared cohort, not
approved training assets. The 18 unresolved or different-license records must
remain excluded unless separately verified. Even the 82 require source
ownership and privacy/publicity review appropriate to the intended use.

## Reproduction and preservation

Selection and page results are outside Git under
`C:/CodexArtifacts/pretrained-reuse-r2/open-images-rights-pilot-20261208-attempt-02/`.
The earlier 20-page pilot remains unchanged under
`D:/CodexArtifacts/pretrained-reuse-r2-local/open-images-rights-pilot-20261208-attempt-01/`.
Machine-readable aggregate and all component hashes are in
[`open-images-train-rights-pilot-100-20261208.json`](../../manifests/pretrained_reuse/open-images-train-rights-pilot-100-20261208.json).

The combined summary was reproduced by
`scripts/pretrained_reuse/aggregate_open_images_rights_pilot.py`; its CPU tests
cover exact cohort boundaries, duplicate prevention, and complete result joins
(3 passed). Ruff passed. The audit used no model, GPU, training, evaluation,
sealed-audit data, or image pixels. No existing corpus, run, model, or
checkpoint was changed.

## Decision and next data gate

This larger pilot reduces the chance that the original 20-row result was unique
to a handful of pages, but it does not close the image-rights gate. Before any
fit, the project still needs a sufficiently large, rights-cleared TRAIN cohort
with preserved attribution, relevant privacy/publicity review, group-disjoint
splits, perceptual-duplicate checks, and a task-specific label-quality plan.
Open Images remains image-only and cannot validate audio-video fusion or the
full Omni objective. Do not acquire the 1.7-million-image payload or start a
model run from this pilot alone.

## Sources

- [Pinned Open Images project README](https://github.com/openimages/dataset/blob/077282972acd0ad8628f1526760ad239a38a8a97/READMEV2.md)
- [Creative Commons Attribution 2.0 deed](https://creativecommons.org/licenses/by/2.0/deed.en)
