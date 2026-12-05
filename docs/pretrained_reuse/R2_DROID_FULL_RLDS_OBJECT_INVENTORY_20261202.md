# DROID full RLDS object inventory — 2026-12-02

## Result

`OBJECT_INVENTORY_COMPLETE; GROUP_LEVEL_DATA_QUALITY_STILL_UNKNOWN; NOT_ADMITTED`.

The public official GCS object listing for `gs://gresearch/robotics/droid/1.0.0/`
was paginated to completion using only object metadata. It contains 2,051
objects: 2,048 TFRecord shards totaling 1,834,750,493,757 bytes and three
release-level files (`CC-BY-4.0`, `dataset_info.json`, `features.json`). The
total listed object size is 1,834,750,560,103 bytes (about 1.835 TB decimal,
1.67 TiB). This is larger than the publisher documentation's rounded 1.7 TB
description, but consistent in scale.

The listing contains no episode-level collector/building/scene/outcome index.
The official schema documents episode-level `file_path` and
`recording_folderpath`, plus synchronized image, proprioception, language and
action records; the schema alone does not establish group counts or target
balance. No TFRecord, episode row, label, image, video, action, or checkpoint
payload was accessed. Therefore there is still no evidence that a useful
group-disjoint, storage-feasible cohort can be selected without reading the
large shards or the separate raw release.

At the audit, C: had about 0.13 GiB free and D: about 204.70 GiB free. The full
RLDS release cannot fit locally. The already screened `droid_100` release is
2.19 GB and explicitly intended for debugging; it is not a valid replacement
for a representative source-grouped cohort. Do not fit or select a model on
that debug sample.

## Data-quality consequence

DROID remains a plausible *narrow* video-plus-robot-state action research lead,
not a data-quality pass for an Omni Decision model. Before media acquisition,
the remaining safe question is whether the official raw release exposes a
complete per-episode sidecar inventory with group and outcome metadata that can
be listed without reading media. The official documentation notes that the raw
release is missing about 20% of episodes, so any metadata-derived cohort must
also account for that coverage limitation. If a metadata-only route cannot
establish groups, labels and a storage-feasible split, stop this source.

This does not change the project's required quality target or make an action
imitation result equivalent to calibrated supplied-option Decision quality.
No model, GPU, cloud compute, or paid compute was used.

## Reproduction and artifacts

- Source bucket and prefix: `gresearch / robotics/droid/1.0.0/`.
- Publisher schema repository pinned at
  `33ae6a67274f36d2e29525b86f23a56616ef43a7`.
- Listing: public GCS JSON API `objects.list`, three pages, metadata fields
  `name`, `size`, `generation`, `md5Hash`, `contentType` only.
- External inventory: `D:\CodexArtifacts\pretrained-reuse-r2-local\droid-full-rlds-inventory-20261202-attempt-01\inventory.json`
  (538,081 bytes; SHA-256
  `BB57774A2C6F53E732DA80D01EA055018748441E147393ECE88AF7024692FE2D`).
- Machine receipt: [`droid-full-rlds-object-inventory-20261202.json`](../../manifests/pretrained_reuse/droid-full-rlds-object-inventory-20261202.json).
- No existing DROID sample, dataset, experiment, checkpoint, or user worktree
  was modified.

## Sources

- [Official DROID dataset docs pinned to the schema revision](https://github.com/droid-dataset/droid/blob/33ae6a67274f36d2e29525b86f23a56616ef43a7/docs/the-droid-dataset.md)
- [Google Cloud Storage Objects: list API](https://docs.cloud.google.com/storage/docs/json_api/v1/objects/list)
- [DROID v2 paper](https://arxiv.org/abs/2403.12945v2)
