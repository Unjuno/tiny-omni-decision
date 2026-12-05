# DROID metadata schema clarification — 2026-12-05

## Finding

The pinned DROID code revision `33ae6a67274f36d2e29525b86f23a56616ef43a7`
does define raw trajectory metadata extraction for `uuid`, `lab`, `user`,
`user_id`, `timestamp`, `building`, `scene_id`, collector-marked `success`,
robot serial, task, trajectory length, and camera serials. This is useful
schema-level evidence that raw trajectories can carry grouping and task
fields.

That code is **not** an episode index for the public RLDS release. The RLDS
schema documented at the same revision exposes only `recording_folderpath`
and `file_path` under `episode_metadata`; it does not expose the raw `user_id`,
building, scene, or success fields as an indexed release manifest. The
complete metadata-only RLDS object inventory still consists of large shard
objects and release-level files, with no compact per-episode group/outcome
index. The separately listed raw release audit likewise did not find the
documented `metadata_*.json` sidecars in its current public JSON-glob listing.

## Data-quality consequence

This narrows the earlier claim: raw-source schema support exists, but current
public release indexing and cohort feasibility remain unproven. The raw
metadata extractor is not evidence that every released episode has complete,
consistent group or outcome values. In particular, `success` is a collector
field, not an independently adjudicated human preference or general Decision
label. The `droid_100` RLDS subset is explicitly a 100-episode debugging sample
and does not establish representative group/class support.

Disposition remains `NOT_ADMITTED`: do not acquire the 1.835 TB RLDS corpus or
raw media, and do not fit or select on `droid_100`. Reopen this source only if
the publisher exposes a compact, revision-pinned episode manifest or a
storage-feasible raw subset with group IDs, task/label semantics, missingness,
and source-supported train/validation coverage. Any resulting study would
remain a narrow robot action/success task, not broad Omni Decision quality.

## Reproducibility and scope

- Pinned raw metadata extractor:
  [`schema.py` at `33ae6a67274f36d2e29525b86f23a56616ef43a7`](https://github.com/droid-dataset/droid/blob/33ae6a67274f36d2e29525b86f23a56616ef43a7/droid/postprocessing/schema.py)
- Pinned RLDS schema and size/debug-sample description:
  [DROID dataset documentation at the same revision](https://github.com/droid-dataset/droid/blob/33ae6a67274f36d2e29525b86f23a56616ef43a7/docs/the-droid-dataset.md)
- Related records: [full RLDS object inventory](R2_DROID_FULL_RLDS_OBJECT_INVENTORY_20261202.md), [raw metadata sidecar audit](R2_DROID_RAW_METADATA_SIDECAR_AUDIT_20261202.md), and [debug-sample source screen](R2_DROID_DEBUG_SAMPLE_SOURCE_SCREEN_20261202.md).

This clarification used only the pinned source code/docs and the previously
recorded metadata-only object listings. No DROID shard, episode, label,
trajectory, media, model, or GPU process was opened or changed.
