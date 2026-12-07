# AgroFusion source/task screen — 2026-12-07

## Decision

**`REVIEW_NOT_ADMITTED_FOR_FITTING`.** AgroFusion is a potentially useful,
narrow agricultural mapping source for field photographs plus satellite
time-series and environmental covariates. It may support a sensor/time-series
Decision study. It does not provide audio or video, and its released task is
land-cover/land-use classification rather than general supplied-option
reasoning. It is therefore not evidence for the product's four-modality goal.

The high-level record, fixed code tag, and archive inventory disagree or leave
material data questions unresolved. In particular, the record describes
211,483 observations, while the code tag README says approximately 65K
validated points. These counts could refer to different processing stages or
units; the public evidence reviewed here does not reconcile them. Do not treat
either number as the count of independent, fully paired photo-and-time-series
examples.

## Pinned source and rights statements

- Zenodo DOI `10.5281/zenodo.21641411`, version 1.1, published 2026-07-28.
- Archive: `AgroFusion.zip`, listed as 787.1 MB; Zenodo lists MD5
  `b76782eed3f51855cafd8f969c491c1d`.
- Code repository: `stemauro/agrofusion` tag `v0.1.1`, source commit
  `f4e994fbaa41e6a23bf57e1ee654809ecbcbdc75`.
- Zenodo and the pinned README state CC BY 4.0 for the dataset and MIT for the
  code. This screen records those publisher statements; it does not independently
  resolve component-level terms for every upstream covariate or the separately
  fetched LUCAS photographs.

## Data shape and provenance questions

The Zenodo record and paper describe 211,483 LUCAS observations from 2018 and
2022 (107,642 and 103,841 respectively), with field photographs, land-cover
and land-use annotations, monthly Sentinel-1/Sentinel-2/Landsat-8 series,
ERA5-Land, DEM, soil properties, and annual AlphaEarth embeddings. The pinned
GitHub README instead says approximately 65K validated LUCAS points. These are
not interchangeable denominators. Before fitting, reconcile the count from
the release's row IDs and filtering cascade, and distinguish survey
observations, unique physical locations, rows with each sensor, and rows with
usable photographs.

The ZIP preview lists three nonempty split tables (`class_balanced_split`,
`ecoregion_split`, `temporal_split`) and validation summary tables. The matching
CSV paths in the pinned GitHub tag are zero-byte placeholders. The reviewed
tagged repository does not establish how the populated release splits were
generated or whether 2018/2022 revisits and nearby sites are grouped across
splits. The actual split rows, point overlap, spatial-block overlap, and
generation provenance remain **UNKNOWN**. Do not infer independent-group
support from a filename such as `ecoregion_split`.

The dataset targets originate in the LUCAS land-cover/land-use survey. The
screen has not yet separated in-situ field observations from office/photo-
interpreted records, audited point-to-photo temporal alignment, measured
annotator agreement, or checked label uncertainty. The baseline notebook uses
the released target field for multiclass classification; it does not define a
calibrated option-probability Decision contract. Its example workflow compares
multiple model variants on the same `test` partition, so that partition must
not be reused for model selection.

## Modality and compute/storage fit

This is not an audio/video source. It is a candidate for field-image plus
satellite/environmental time-series classification. A causal forecasting
variant would need to exclude post-observation imagery and annual embeddings
that can encode future or downstream information. AlphaEarth's exact pretrain
data overlap with LUCAS was not established. The baseline notebook also marks
CLIP field-photo embeddings as user-provided, so there is no pinned image
encoder or provenance for that path in the baseline.

Photos are fetched separately from the LUCAS photo service. The pinned DVC
lock records one 2018 cardinal-view photo output at about 160 GB decimal, so a
full image acquisition is not a justified first step. The 787.1 MB Zenodo
archive is far smaller than a photo-complete corpus, and this screen has not
verified that all observations have every modality.

## Acquisition and access boundary

This was a metadata/code/documentation-only screen. The Zenodo archive download
endpoint returned HTTP 403 to a read-only range request. No workaround was
attempted. No archive body, CSV row, label, tensor array, photo, embedding, or
model checkpoint was downloaded or opened. No GPU or training was used.

## Reconsideration gate

Before any data acquisition or fit, require all of the following:

1. Reconcile 211,483 observations versus approximately 65K points and report
   unique locations and per-modality completeness by survey year.
2. Obtain and hash the exact populated split files; independently verify
   physical-location, spatial-block, and year/revisit overlap.
3. Establish split-generation provenance and group counts; meet the project's
   task-level floor of 1,000 eligible examples and 200 independent groups for
   any quality PASS.
4. Filter to records with defensible in-situ labels; report label provenance,
   ambiguity, missingness, and image/satellite observation-time gaps.
5. Define one narrow task and a frozen spatial/temporal split before modeling.
   Keep a reserved audit unopened during selection.
6. Pin each feature source and encoder, exclude post-target inputs for any
   prediction claim, and resolve AlphaEarth/CLIP pretraining and feature
   provenance.
7. Demonstrate a feasible group-safe subset and storage plan before fetching
   photographs. Compare image-only, time-series-only, fused, shuffled, and
   missing-modality controls on identical examples.

Only if these gates pass should Path A compare a small frozen-feature readout
against the existing controls. A multi-head or cross-attention experiment is
not justified by this source screen alone.

## References

- [Zenodo v1.1 record](https://zenodo.org/records/21641411)
- [Zenodo archive preview](https://zenodo.org/records/21641411/preview/AgroFusion.zip?include_deleted=0)
- [Pinned v0.1.1 repository README](https://github.com/stemauro/agrofusion/blob/v0.1.1/README.md)
- [Published dataset descriptor](https://www.nature.com/articles/s41597-026-08073-7)
- [LUCAS sampling and photo provenance paper](https://doi.org/10.1038/s41597-020-00675-z)
