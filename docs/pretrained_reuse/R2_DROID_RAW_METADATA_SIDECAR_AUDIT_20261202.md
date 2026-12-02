# DROID raw metadata sidecar audit — 2026-12-02

## Result

`NO_EPISODE_GROUP_SIDECARS_FOUND_IN_COMPLETE_PUBLIC_JSON_LISTING; NOT_ADMITTED`.

The pinned [official DROID schema](https://github.com/droid-dataset/droid/blob/33ae6a67274f36d2e29525b86f23a56616ef43a7/docs/the-droid-dataset.md)
says each raw episode folder contains `metadata_*.json`, a `trajectory.h5`,
and recordings. I queried the public GCS JSON `objects.list` API over
`gs://gresearch/robotics/droid_raw/1.0.0/` with a recursive `**/*.json` glob
and followed pagination to completion: 31 pages, one matching object,
`svo_names.json` (16,426,795 bytes, generation `1710519253559198`). No
per-episode `metadata_*.json` sidecars were listed.

This conflicts with the pinned documentation. It may reflect an incomplete or
changed raw release, so the finding is limited to the current public object
listing; it does not prove that sidecars never existed. The matching JSON
payload was not downloaded or opened. No raw media, trajectory, group ID,
outcome label, TFRecord, or checkpoint was accessed.

Together with the full RLDS object inventory, this means there is currently no
verified compact, per-episode group/outcome index for selecting a
storage-feasible, group-disjoint DROID cohort. The complete RLDS listing has
2,048 TFRecord shards totaling 1.835 TB; current D: free space was 204.70 GiB.
The raw data itself is publisher-reported as 8.7 TB, and the publisher notes
that 20% of episodes are missing from the raw release. The separate
`droid_100` sample is debugging data, not a representative quality set.

## Decision and next action

DROID is **not admitted** for fitting or quality selection. Do not fetch raw
media or use the 100-episode debug release to estimate generalization. Reopen
this route only if the publisher provides a compact current-release index with
episode group and outcome fields, or a new source release with those fields.
If that does not appear, move on to another dataset rather than weakening the
group-split requirement.

## Reproduction record

- Public API filter: `matchGlob=robotics/droid_raw/1.0.0/**/*.json`.
- Pagination completed: 31 pages.
- Matching object metadata only: `svo_names.json`, generation
  `1710519253559198`, 16,426,795 bytes, MD5 base64 `tdQ9GVH/y28ZtPTqrGSF2w==`.
- External listing receipt: `D:\CodexArtifacts\pretrained-reuse-r2-local\droid-raw-metadata-listing-20261202-attempt-01\metadata-json-object-listing.json`
  (583 bytes; SHA-256
  `44D84F10B025F7CCDBD8B47DDEF76089CE96B89CE38798184F2B15A775E259B8`).
- Machine-readable receipt:
  [`droid-raw-metadata-sidecar-listing-20261202.json`](../../manifests/pretrained_reuse/droid-raw-metadata-sidecar-listing-20261202.json).
- No model, GPU, cloud compute, or paid compute was used.

## Sources

- [Official DROID docs pinned to the audited repository revision](https://github.com/droid-dataset/droid/blob/33ae6a67274f36d2e29525b86f23a56616ef43a7/docs/the-droid-dataset.md)
- [Google Cloud Storage Objects: list API and `matchGlob`](https://docs.cloud.google.com/storage/docs/json_api/v1/objects/list)
- [Previous complete RLDS object inventory](R2_DROID_FULL_RLDS_OBJECT_INVENTORY_20261202.md)
