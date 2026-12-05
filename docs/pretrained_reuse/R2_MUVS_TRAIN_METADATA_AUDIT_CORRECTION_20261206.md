# MUVS TRAIN metadata audit correction (2026-12-06)

## Why this correction exists

The earlier MUVS screen in
[`R2_MUVS_SOURCE_TASK_SCREEN_20261028.md`](R2_MUVS_SOURCE_TASK_SCREEN_20261028.md)
said that no metadata archive had been downloaded and kept the source at
`REVIEW`. That statement describes the earlier screen only. On 2026-12-06, a
9.7 MB copy of the official Zenodo `data.zip` was downloaded and hash-checked;
the current Zenodo record displays CC BY 4.0 for the record. The archive is
preserved outside Git. This addendum records that new state and the limits of
the resulting train-only audit.

## What was inspected

- Source: MUVS v1.0, Zenodo record 20708683.
- Archive: 9,742,259 bytes; MD5
  `8fd1d426e0b4308655ea71884d1b0c8e`; SHA-256
  `df25517793df22f9f57eef1f8f0ffba131d98b5958313110a5d9a7592820912b`.
- Train-only fragment rows and train annotation files were parsed. Test
  partition contents were not opened; only test filenames were enumerated to
  check event-level separation.
- 12 train event groups and 5 test event groups were found, with zero event
  name overlap. The official page describes 17 events and 5,039 fragments in
  total.
- All 3,208 train annotation fragments joined to the listed candidate-camera
  rows. Candidate-set mismatch count: 0. The candidate sets contain one to
  three rows, and selected-camera counts are `cam_2`: 1,684, `cam_3`: 849,
  `cam_1`: 675.
- Sensor fields are populated for most train camera rows, but the underlying
  device/person independence and whether sensor input is needed for the
  camera-selection target remain unknown. The labels have no available
  multi-rater agreement evidence in this archive.
- No GCS video, model, checkpoint, official test label, or test metric was
  accessed. No fitting or GPU operation was performed.

## Data decision

The event split and label-to-candidate joins pass these metadata checks. They
do not establish broad task quality: there are only 12 independent train
events, and 3,208 fragments must not be presented as 3,208 independent source
groups. The camera-selection task is narrow; it cannot substantiate general
Omni Decision quality. Keep MUVS out of model fitting for now.

The Zenodo record currently shows CC BY 4.0 for its deposited record. The
publisher page says that the period videos are hosted separately on GCS but
does not state their license or consent scope separately. Do not fetch or use
the video payload until that media-rights scope is established. This rights
question is distinct from the metadata archive license.

## Reproduction

- Audit: `scripts/pretrained_reuse/audit_muvs_train_metadata.py`.
- Focused tests: `tests/test_audit_muvs_train_metadata.py` (3 passed); Ruff
  passed.
- Machine-readable report: `manifests/pretrained_reuse/muvs-train-metadata-audit-20261206.json`.
- Full local audit JSON is retained at
  `D:\\CodexArtifacts\\pretrained-reuse-r2-local\\muvs-camera-selection-source-audit-20261206-attempt-01\\audit.json`
  (SHA-256 `e9de966855e6943d35bd6d55b9f83940a08caa981515935bf8d2c73273b58bcc`).
- Dataset archive and audit outputs remain outside Git.
