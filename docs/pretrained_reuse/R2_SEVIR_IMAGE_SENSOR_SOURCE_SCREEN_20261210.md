# SEVIR image and sensor source screen — 2026-12-10

## Decision

`REVIEW_NOT_ADMITTED`; this is a promising, data-first image+sensor candidate,
not an approved training or product-quality corpus. Both the MIT dataset
metadata and the AWS Open Data Registry explicitly state that this dataset has
no use restrictions. The repository's separate `DISTRIBUTION_STATEMENT` refers
to “this material” and U.S. Government rights but does not specifically identify
the S3 dataset; it is tracked separately and is not treated as overriding the
dataset-specific listing. The remaining gates are source-group validity,
label validity, and both-input necessity. No imagery, HDF5 arrays, GLM flash
records, model, or evaluation set was accessed.

## Pinned source and metadata evidence

- Dataset repository: `MIT-AI-Accelerator/eie-sevir` at
  `eb061805d61daba07572da4753a165b0ad64d5c3`.
- Catalog: `CATALOG.csv`, 33,838,047 bytes, SHA-256
  `3209386cde96ffa80ccec3c1919090ffc601333cc651116f9fc48f224a5c2f57`.
- MIT's pinned `sevir.yaml` describes spatially and temporally aligned GOES-16
  ABI satellite imagery, NEXRAD radar mosaics, and GOES-16 GLM lightning
  detections, and states: “There are no restrictions on the use of this data.”
- The same pinned repository includes a `DISTRIBUTION_STATEMENT` with MIT
  copyright and U.S. Government unlimited-rights language. It is attached to
  the repository material, and does not name the S3 corpus; keep it distinct
  from the dataset-specific no-restrictions statement. Do not treat the code
  repository as the source of the data grant.
- The SEVIR paper says the storm catalog includes `EVENT_ID`, `EPISODE_ID`,
  storm type, and links to NOAA Storm Events records. Random SEVIR events are
  distinct from storm-linked events and must not be mixed into a severe-storm
  label claim.

## Catalog coverage and grouping sensitivity

A metadata-only audit of the pinned catalog reports 20,838 SEVIR event IDs.
Requiring one non-missing NOAA episode ID per SEVIR ID and both VIL radar and
lightning streams yields 2,735 candidate windows / 2,533 distinct episode IDs.
Requiring zero reported missingness in both streams yields 2,412 windows /
2,231 episode IDs. Including an additional IR107 channel gives 2,574 windows /
2,388 episodes before the strict zero-missing filter.

Episode IDs alone can still join repeated or nearby reports into one physical
weather system. A conservative metadata sensitivity merged same-episode rows
and connected windows whose latitude/longitude bounding intervals overlap
within specified time/space gaps. At a deliberately broad threshold of at most
24 hours and 2 degrees per coordinate axis, this produced 495 candidate
components from the strict 2,412-window subset; the largest component held 224
windows, and 307 components were singletons. Narrower thresholds produced
1,684 components at 4 hours/no spatial gap and 1,130 at 12 hours/1 degree.
These are heuristic source groups, not verified independent storms. They show
that the provisional 200-group floor is plausible but not yet demonstrated.

The provisional R0 quality gate also requires 1,000 examples and 200
independent source groups. Current metadata counts exceed those row counts, but
label validity, effective independence, and eligible yield after quality
filtering remain unknown. No split is frozen and no quality PASS is claimed.

## Candidate Decision task

One candidate is: determine whether a GLM flash centroid is clearly inside or
outside a radar-defined VIL storm core. The lightning observation supplies a
location; the radar image supplies the storm-core evidence. This is a narrow
co-location Decision task, not a forecast or a claim about ground strikes.
NOAA describes GLM flash centroids as energy-weighted event locations; they do
not identify where a flash reached the ground.

The task remains a hypothesis until the label geometry is verified. Define the
VIL-core threshold and centroid distance margin using TRAIN-only metadata or
domain literature before examining validation outcomes. Exclude boundary-
ambiguous examples, missing/low-quality sensor coverage, and multiple-flash
windows unless the target is explicitly set-valued. Ensure candidate cells
are selected using radar alone; do not center/crop the radar input using the
GLM target position.

Before fitting, compare radar-only, lightning-only, fused, missing, shuffled,
and time-offset controls on the same episode-grouped examples. A fused result
must beat the best unimodal control under the preregistered paired group-level
rule; otherwise both-input necessity is unresolved. Track storms and nearby
windows as a group across train/validation/audit.

## Data quality and acquisition gates

1. Retain the exact source revision, catalog hash, and AWS registry license
   record alongside any later subset manifest.
2. Verify each catalog row's HDF5 source index, physical timestamps, projection,
   missingness, instrument QC, storm association, and actual GLM/radar alignment
   on a small authorized TRAIN-only sample before broad acquisition.
3. Validate the proposed inside/outside target against sensor uncertainty,
   storm-core definition, and independent scientific review; report inter-rater
   agreement if any part requires manual labels.
4. Freeze episode plus spatiotemporal connected-component groups and a
   train/validation/sealed-audit split before any validation outcome is read.
5. Estimate selected HDF5 shard bytes and disk headroom before downloading;
   fetch only a bounded TRAIN subset first. Do not retrieve the full dataset.
6. Evaluate on at least 1,000 eligible examples / 200 independent groups where
   available, with grouped uncertainty and the matched unimodal controls above.

## Access boundary and sources

Only the pinned catalog metadata, repository policy files, and paper were used
for this screen; no media/HDF5 payload, image array, flash event row, validation
label, or sealed audit was opened. No data was downloaded to the project
worktree and no model, training run, or GPU was used.

- [Pinned MIT dataset-license metadata](https://github.com/MIT-AI-Accelerator/eie-sevir/blob/eb061805d61daba07572da4753a165b0ad64d5c3/sevir.yaml)
- [AWS Open Data Registry SEVIR listing](https://registry.opendata.aws/sevir/)
- [Pinned repository distribution statement](https://github.com/MIT-AI-Accelerator/eie-sevir/blob/eb061805d61daba07572da4753a165b0ad64d5c3/DISTRIBUTION_STATEMENT)
- [Pinned SEVIR catalog](https://github.com/MIT-AI-Accelerator/eie-sevir/blob/eb061805d61daba07572da4753a165b0ad64d5c3/CATALOG.csv)
- [SEVIR paper](https://proceedings.neurips.cc/paper/2020/file/fa78a16157fed00d7a80515818432169-Paper.pdf)
- [NOAA GLM metadata and flash-centroid definition](https://www.ncei.noaa.gov/metadata/geoportal/rest/metadata/item/gov.noaa.ncdc%3AC01527/html)
