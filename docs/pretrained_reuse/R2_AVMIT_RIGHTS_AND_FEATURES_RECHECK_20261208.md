# AVMIT rights and feature-route recheck — 2026-12-08

## Decision

Keep AVMIT at `REVIEW_NOT_ADMITTED_FOR_FIT_OR_EVALUATION`. Its three-rater
annotations and public feature archives are a strong research lead, but the
currently verifiable route does not establish an authorized, source-independent
cohort suitable for this product-directed Decision study. Do not download the
feature archives or request Moments in Time access as part of this recheck.

## What the official pages confirm

- The AVMIT paper says raw video use requires obtaining the separate Moments
  in Time dataset through its request form. It does not publish a clear
  product-training grant for those underlying videos.
- Zenodo record `8253350`, version 1, identifies its listed license as
  Creative Commons Attribution 1.0 Generic. It lists two precomputed feature
  archives (498.7 MB and 2.1 GB), a 6.9 MB `video_ratings.csv`, and a 121.1 KB
  `test_set.csv`.
- The AVMIT code repository at pinned commit
  `e3c06ec0e215b1934d141f86008e92e567366d6c` displays CC0 for repository
  contents and states that the embeddings were extracted from Moments in Time
  videos. That
  repository-level declaration does not establish a license for the original
  videos or prove that the exact feature archives, extraction weights, and
  training use are covered by the same grant.
- The annotations contain three independent ratings per video from a pool of
  eleven trained raters. This is useful label evidence, but does not establish
  creator/source-group independence or resolve source-video overlap.
- The 960-video curated test set is already published and was used in the
  source paper; it is not available for iterative selection or a new blind
  audit.

## R2 disposition

No model, features, labels, media, or test identifiers were downloaded or
opened. No license was accepted, access request submitted, or personal
information provided. No GPU, training, or evaluation was used. The existing
screen remains authoritative for prior findings; this follow-up only clarifies
that public feature availability does not close the raw-video rights,
feature-provenance, or group-split gates.

Before reconsideration, obtain a documented rights path for the exact feature
artifacts and intended use, pin the extraction implementation and weights,
establish source-video/creator grouping and overlaps, and define an
annotation-grounded train/validation split that excludes the published test
set. If any gate fails, continue discovery rather than fit on AVMIT.

## Primary sources

- [AVMIT paper](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0301098)
- [AVMIT Zenodo record](https://zenodo.org/records/8253350)
- [AVMIT repository README at pinned commit](https://github.com/mjoannou/audiovisual-moments-in-time/blob/e3c06ec0e215b1934d141f86008e92e567366d6c/README.md)
- [AVMIT CC0 repository license at pinned commit](https://github.com/mjoannou/audiovisual-moments-in-time/blob/e3c06ec0e215b1934d141f86008e92e567366d6c/LICENSE)
- [Moments in Time access route referenced by the authors](http://moments.csail.mit.edu/)

This is a metadata/source-rights recheck, not source admission or a quality
result. The original screen remains at
[`R2_AVMIT_SOURCE_DATA_QUALITY_SCREEN_20261207.md`](R2_AVMIT_SOURCE_DATA_QUALITY_SCREEN_20261207.md).
