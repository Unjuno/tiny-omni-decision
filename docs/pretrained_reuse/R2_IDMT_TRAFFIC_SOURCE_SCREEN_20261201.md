# IDMT-Traffic source screen (2026-12-01)

## Decision

`REVIEW_NOT_ADMITTED_FOR_PRODUCT_DIRECTED_FIT`. IDMT-Traffic has useful audio
data diversity for traffic classification, but the publisher's exact Zenodo
record assigns CC BY-NC-ND 4.0. The non-commercial and no-derivatives terms do
not fit this product-directed model objective. Do not download or train on its
payload without a separately cleared license. This screen used public record
metadata only.

## Data potential and limits

The official record describes 17,506 two-second stereo excerpts of vehicle
passings and street background, four vehicle types (bus, car, motorcycle,
truck), four recording locations, three speed-limit areas, weather conditions,
and movement direction. The archive is listed as 9.7 GB, MD5
`7ca2311ca32203aec5074a5fe933e343`. These details make it potentially useful
for a narrow audio traffic-decision task, but it is not paired video and the
metadata summary does not establish a source-grouped train/validation split.

The license alone is sufficient to keep it out of the current product-directed
fit. No archive, audio, labels, or model was downloaded or opened. No GPU or
paid compute was used.

## Data-first implication

The recent MAVD pilot found strong class imbalance and overfitting, so more
independent source recordings would be valuable. The tempting nearby sources
do not automatically solve that problem: TAU media in the Urbansas release is
explicitly non-commercial, and this larger audio traffic source is
non-commercial/no-derivatives. Keep the admitted MAVD CC BY 4.0 cohort intact;
seek a paired or modality-specific source whose rights, unit of independence,
and task labels support product-directed use before expanding training data.

## Primary source

- [Official IDMT-Traffic Zenodo record, version 1.0.0](https://zenodo.org/records/7551553)
- [Urbansas labeled-set record and source-specific terms](https://zenodo.org/records/6658386)
