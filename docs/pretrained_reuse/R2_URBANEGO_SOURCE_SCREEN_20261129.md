# UrbanEgo source and task screen — 2026-11-29

## Disposition

`REVIEW_NOT_ADMITTED` for R2 quality fitting, model selection, or a multimodal
quality claim. The official record declares CC BY 4.0 and includes synchronized
egocentric RGB, depth, infrared, IMU, heading, GPS, and automatic object
detections. However, it contains only eight recording sessions from one wearer,
no official train/development/test split, and no human-validated Decision
target. Its automatic detections can support an engineering replay, but do not
establish a sensor/video Decision task or reliable held-out quality.

No run archive, media, labels, or model was downloaded or opened. This was a
metadata-only screen; no GPU, training, or evaluation was performed.

## Pinned source metadata

- Official record: [Zenodo 23062929](https://zenodo.org/records/23062929)
- DOI: `10.5281/zenodo.23062929`
- Version: `1.0`, published 2026-09-30
- Declared license: `CC BY 4.0`
- Official Zenodo API response saved outside Git at
  `D:\CodexArtifacts\pretrained-reuse-r2-local\urbane-go-source-metadata-20261129-attempt-01\record.json`
- Saved response SHA-256: `d33ccf12fa6df47e2a2a071d134ff129e9a775142c604b324d0dce65d889e922`
- API ETag observed: `W/"6"`
- Eight run ZIPs total 7,579,513,720 bytes (about 7.58 GB decimal). Per-file
  sizes and publisher MD5s are retained in the external metadata response; no
  ZIP payload was acquired.

## Data and task-quality assessment

The record describes one researcher wearing a HoloLens 2 and backpack across
eight daytime, fair-weather runs in Aveiro. Runs 4 and 5 repeat the routes of
runs 2 and 3; runs 1, 3, and 5 cover overlapping campus/neighbouring streets.
There is only one participant identity, so a participant-disjoint evaluation
cannot be formed. Route/session grouping leaves at most eight groups, with
additional route overlap; this is far below the project's 200 independent-group
engineering floor for a quality-oriented task. The official record does not
provide a train/development/test split.

The released object layer is described as an offline YOLO11x + BoT-SORT pass
for people, bicycles, and vehicles. It is generated perception output, not
independently verified ground truth, action correctness, or a Decision option
label. Predicting it from RGB would primarily reproduce the detector; adding
sensor features would not establish that those sensors are necessary or
complementary. The record therefore lacks a defensible target for the project's
joint sensor/video gate.

The streams use asynchronous rates and shared host timestamps. The RGB MP4 is
re-encoded/retimed and does not map one-to-one to retained camera metadata or
YOLO rows. Any later engineering-only replay would first need to verify the
documented timestamp/frame joins and could not be represented as a quality
evaluation. The release also notes automatic face/plate blurring can miss
identifiable content; this adds a privacy review requirement before any media
inspection.

## Decision

Do not spend local storage on the 7.58 GB media or fit a readout from this
source for the current goal. Keep it as a documented engineering data lead only.
Reconsider only if a rights-cleared, independently labeled task and enough
participant/route groups become available. The current source does not justify
changing model architecture or treating a detector-generated target as a
multimodal success.
