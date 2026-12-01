# MAVD audiovisual group-split data preflight — 2026-12-01

## Disposition

`PROMISING_SOURCE; OFFICIAL_TRAIN_VALID_SPLIT_NOT_ADMITTED`. The MAVD-traffic
publisher record states CC BY 4.0, synchronized audio/video, and manually
annotated traffic sound events. Its small public train and validation
annotation packages were inspected to test group integrity. The provided
train/validation split is not independent at the parent recording/session
level: all three train parent groups also occur in validation, and all
inspected train/validation files are from one physical site. Do not fit or
select a multimodal model on this split.

This is a source/data preflight, not a model-quality experiment. Only the
MAVD-traffic train and validation annotation files and source metadata were
downloaded. No audio/video media, Urbansas merged annotations, official test
annotations, checkpoint, or model was accessed. No GPU was used.

## Source and rights

The official Zenodo record `10.5281/zenodo.4741232` identifies MAVD-traffic
version 0.1.0, open access, CC BY 4.0. The publisher README says the dataset
contains synchronized urban audio/video captured in Montevideo and manually
annotated traffic sound events. The related Urbansas release also describes
time-aligned manual audio and video labels, with an explicit `subset` field;
its conditions distinguish MAVD CC BY 4.0 from TAU noncommercial media. Any
future use must filter to MAVD assets and keep TAU media excluded.

The MAVD audio annotation format labels event intervals and traffic classes.
That alone does not prove an audio-video Decision label requires both inputs.
Any future task must use a fixed rule derived from synchronized visual and
audio evidence and include matched audio-only, video-only, and input
perturbation controls.

## Observed split integrity

Pinned source metadata and local read-only artifact hashes:

| File | Bytes | SHA-256 |
|---|---:|---|
| `annotations_train.zip` | 19,829 | `7ec998fb8c579cbf22be51f36e699396eafe1f4671b53b09c6b5ee226463d761` |
| `annotations_validate.zip` | 6,150 | `89120b4386685995a9295671b86cdb1788b6005bd0b6b3cfb40cf6249adf41c5` |
| `metadata.txt` | 2,864 | `e68000ebe59980987da7df3b7a26515944492bd9cf818efc6f6901a6967c3a42` |

The annotation packages contain 24 train files and 7 validation files. Grouping
the filename stems before the final chunk suffix yields 3 train parent sessions
(`rivera0923`, `rivera1015`, `rivera1016`) and 4 validation parent sessions
(`rivera0922`, `rivera0923`, `rivera1015`, `rivera1016`). Thus all 3/3 train
parent sessions overlap validation. The metadata assigns these recordings to
one coordinate/site. The inspected annotation files contain 1,737 train and
556 validation event-interval rows; these are intervals, not independent
examples. The source metadata lists other recordings, but their labels were
not opened.

The labels therefore cannot support a clean validation estimate under the
publisher split. Splitting the inspected records by parent session leaves too
few independent groups and only one site. Do not use the current train/val
labels for product-quality claims or infer that a broad audiovisual model
will generalize from this source.

## Next gate

Before considering any fit, audit the MAVD-only subset of the separate
Urbansas annotation archive and determine whether a new train/validation
partition can be formed by parent recording and location with enough groups,
without opening official test labels. Keep all TAU media out. If grouping
leaves too few independent source groups, reject this candidate for model
selection. If a viable split remains, predeclare a task where audio and video
are both necessary, freeze IDs, and test input ablations before fitting.

Local preflight artifacts are preserved at
`C:\CodexArtifacts\pretrained-reuse-r2-local\mavd-source-preflight-20261201-attempt-01\`.

## Pinned references

- [MAVD-traffic official record](https://zenodo.org/records/4741232), version
  0.1.0; source metadata API: `https://zenodo.org/api/records/4741232`.
- [Urbansas labeled set](https://zenodo.org/records/6658386), version 1.0;
  annotations CC BY 4.0; MAVD media CC BY 4.0; TAU media noncommercial.
- MAVD train and validation label packages only were retrieved from the
  official Zenodo record on 2026-12-01. The official test annotation package
  was not retrieved or opened.
