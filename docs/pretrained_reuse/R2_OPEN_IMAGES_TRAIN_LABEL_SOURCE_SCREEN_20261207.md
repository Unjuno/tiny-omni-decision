# Open Images TRAIN metadata and label source screen — 2026-12-07

## Decision

**Candidate for further rights and label-quality review; not admitted for model fitting.**
This screen establishes useful scale and grouping information from metadata only.
It does not establish that the listed images are legally reusable, that negative
image-level labels are exhaustive, or that a trained model will perform well.

## Scope and provenance

The audit read only the official Open Images TRAIN image metadata, TRAIN
human-verified image-label CSV, and V5 boxable class-name CSV. It did not request
publisher validation/test labels, project sealed-audit data, image pixels, or
machine-generated labels. `Source=verification` rows were counted; the distinct
`crowdsource-verification` rows were reported but excluded from label support.

The data files and immutable source URLs are listed in the adjacent manifest.
The exact inputs were:

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `train-image-metadata.csv` | 638,407,721 | `05f3d68dbbb03728d1a37e51479f4f35c062b871e1a6cae8c4cefbe0e0c80ed0` |
| `train-human-verified-labels.csv` | 376,764,810 | `f9bec2d40b4e12d67c9f726292b5db88285713267fc3dc6496ae72839b2fd9de` |
| `class-descriptions-boxable-v5.csv` | 12,011 | `2fa47fb1b87e71c90b9fbbee2dc1184eb8c59601bb811ea4424b200653cedff8e` |

The reproducible aggregate is stored outside Git at
`D:\CodexArtifacts\pretrained-reuse-r2-local\open-images-data-first-screen-20261207-attempt-03\aggregate-author-group-result.json`
(SHA-256 `e28a7844a57b9a329c4a0058b4c8245944403e9e1c8da55539a16e3283cdc80a`).
The screen script is `scripts/pretrained_reuse/audit_open_images_train_candidate.py`.

## Data-quality findings

- The metadata contains 1,743,042 images, all marked `train`; exact `OriginalMD5`
  grouping found 1,743,042 distinct assets and no duplicate rows by that key.
- The metadata lists every one of these rows as CC BY 2.0 and provides uploader
  profile URLs. It contains 77,023 unique uploader-profile groups; none of the
  image rows are missing this field.
- The TRAIN label file has 8,659,710 `verification` rows: 6,448,791 positive and
  2,210,919 negative. It also has 337,085 `crowdsource-verification` rows, which
  were excluded. All verified IDs map to TRAIN image metadata, all classes map
  to the pinned V5 vocabulary, and the audit found no duplicate or conflicting
  image/class verification rows or conflicting labels for an exact-MD5 asset.
- 437 classes have at least 200 distinct uploader-profile groups on each label
  side. A semantic screen of everyday objects (transport, animals, indoor
  objects, food/nature) finds dozens with over 1,000 uploader groups on both
  sides. This is a data-volume signal, not proof of independent annotators or
  unbiased examples.
- The split unit proposed for any later project split is uploader profile,
  with exact asset identity kept together. A perceptual-duplicate check would
  still be required after lawful media access; `OriginalMD5` cannot detect
  re-encodes, crops, or near-duplicates.

## Material limitations

1. **Image-rights gate remains open.** The official repository says images are
   listed as CC BY 2.0, but makes no representation or warranty about each
   image's license and directs users to verify image licenses individually.
   Dataset metadata therefore serves only as a candidate filter. No image URL
   or pixel was opened in this audit. Per-image landing-page rights and
   attribution must be checked before downloading or fitting any selected set.
2. **Negative-label completeness is not guaranteed.** The official source
   explains that human verification is intended to practically eliminate
   false positives, but not false negatives, so some labels may be missing.
   Treating every verified negative as an unquestionably clean absence target
   could train contradictory labels. Before fitting, define a negative-label
   quality audit and an abstention/exclusion rule without looking at model
   scores; document the reviewed examples and estimated uncertainty.
3. **Uploader groups are not raters.** The 77,023 groups are uploader-profile
   identifiers used to guard source/content leakage. The source does not expose
   independent annotation-rater identity for these rows. Group counts must not
   be presented as independent human evaluations.
4. **Task scope is narrow.** Image-presence decisions over boxable labels would
   provide one image-only task family. It cannot establish video, audio, text,
   sensor, cross-modal fusion, natural-language robustness, or the overall
   95–98% product target.

## Next data gates

Before using any pixels: (a) pre-register a small semantically broad class set
from the TRAIN-only support table, not from model scores; (b) verify each
selected image's original source/license and capture required attribution;
(c) choose only examples whose source can be checked and whose labels receive
the planned negative-quality review; (d) split by uploader profile and exact
asset before feature extraction; and (e) run exact plus perceptual duplicate
checks across train/development/sealed splits. If the rights or negative-label
gate is impractical, reject this source and use an already rights-cleared,
auditable alternative instead.

## Official references

- [Open Images V7 download and format documentation](https://storage.googleapis.com/openimages/web/download_v7.html)
- [Open Images dataset README](https://github.com/openimages/dataset/blob/main/READMEV2.md)

The README states that dataset annotations are CC BY 4.0, lists images as CC BY
2.0, and explicitly disclaims warranties about each image's license. It also
states that human verification practically eliminates false positives but not
false negatives. These source caveats are why this screen does not admit the
data for training.

## Reproduction and tests

Source commit: `4ea14ed501f64909d492d9d86e3c644bd7123661`.
The metadata-only audit was run three times into separate attempt directories;
the final run produced the aggregate hash above. The focused tests pass (`2
passed`) and Ruff passes for the new audit script and tests. No model was loaded,
no images were downloaded, and no GPU was used for this source screen.
