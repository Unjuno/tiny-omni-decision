# DROID raw identity and task coverage screen — 2026-12-08

## Result and admission decision

This is a bounded, metadata-only source screen. It does **not** establish model
quality, train/validation independence, or general task coverage. Keep DROID
`PROMISING_VIDEO_STATE_LANGUAGE_ACTION_SOURCE; NOT_ADMITTED_FOR_QUALITY_FIT`
until the scene/workspace mapping and task contract are independently
validated. The result is useful because it shows why counting episodes or
collection `scene_id`s alone would give a misleading picture of usable data.

The inventory enumerated 74,896 metadata object names in the official raw
1.0.1 prefix; it did not download those JSON bodies. A deterministic sample of
2,048 of the 59,740 success-path objects was then fetched by generation-pinned
URLs. All 2,048 responses matched GCS MD5, contained the checked identity and
task fields, agreed with the success path, and reported positive trajectory
length. No media, trajectory payload, validation/test data, model, or GPU was
used. The sampled data is a source-screen sample, **not** a proposed split and
must not be repurposed as validation or audit data.

| Metadata-only quantity | Observed |
| --- | ---: |
| Indexed metadata objects | 74,896 |
| Success-path objects in index | 59,740 |
| Generation-pinned success metadata sampled / verified | 2,048 / 2,048 |
| Unique `(lab, robot serial, building)` keys in sample | 88 |
| Unique `(lab, robot serial, building, scene_id)` keys | 877 |
| Rows repeating an identical scene key | 1,171 |
| Unique exact task-text hashes | 204 |
| Rows with one-off exact task text | 115 |
| Most frequent exact task text | 417 rows |
| Largest sampled lab/robot/building group | 137 rows |

These counts are limited to this seed-17 sample. Exact text hashes are not
semantic task labels: paraphrases can split one task, and one phrase can cover
different scenes or difficulty. Likewise, 877 collection-scene keys do not
prove 877 independent workspaces. The official paper says collection-time
scene IDs can refer to the same workspace and describes manual workspace
deduplication after grouping by robot serial, lab, and building. The 88
conservative groups in this sample are too coarse and too few to use directly
as the planned split unit; raw `scene_id` alone is too weak. A reliable
workspace identity map remains a data blocker, not an architecture question.

The inventory indicates 59,740 success metadata objects in raw release 1.0.1.
This is a source-version count, not proof of 59,740 usable unique episodes:
the official project notes that the raw release missed episodes during the
face-blurring/copy pipeline, while scene duplication, unusable trajectories,
and task quality still require separate checks. Do not infer a total usable
corpus or fit budget from this count.

## Reproduction and provenance

- Source: `gs://gresearch/robotics/droid_raw/1.0.1/`, object glob
  `**/metadata_*.json`.
- Inventory: 134 list pages, 74,896 object rows, canonical `objects.jsonl`
  SHA-256 `ea7b6ed83d97c1ece0b330b9337a4cc226aa076a26ac934bbb472d0c25b9079b`.
- Sample: Python `random.Random(17).sample` over the 59,740 success metadata
  object rows; 8 concurrent metadata GET workers; each request pinned to the
  listed object generation; GCS MD5 checked before parsing.
- Sample rows SHA-256:
  `6ba22d5090b6da1f32b46c888a8d6f9498bdaf5860e07eed799c1c2320079ff6`.
- External receipts (kept outside Git):
  `C:/CodexArtifacts/pretrained-reuse-r2-local/droid-raw-metadata-index-20261208-attempt-01/receipt.json`
  and
  `C:/CodexArtifacts/pretrained-reuse-r2-local/droid-raw-identity-sample-20261208-attempt-01/receipt.json`.
  The first receipt SHA-256 is
  `7898b4c2a2c0a7b3dbc4b8140a957a9515e8ecf94905470599c35a990e444369`;
  the second is
  `91e6cc22f154c4908c6cce5f3481e185b9d4b313d957b5f23f4335392773437`.
- The persisted sample contains object paths/generations, payload hashes,
  boolean checks, and salted/hashed grouping values only. It does not persist
  raw task strings or identity field values.
- No source files, legacy runs/checkpoints, validation/test/audit splits, or
  working GPU process were modified or accessed.

## Data-first next gate

Before any DROID fit, find or build a permitted, auditable workspace mapping
that reconciles collection scene IDs with duplicate physical workspaces. Then
screen candidate TRAIN records for instruction/action consistency, trajectory
length and mode coverage, and group counts after all exclusions. Freeze a task
contract and allocate workspace-disjoint train/validation groups before
extracting features. Include video-only, state-only, fused, shuffled, and
missing-input controls. If these data gates cannot supply enough independent
groups, report that limitation and do not compensate with more model capacity.

The task in this source is robot next-action imitation with video, state,
language, and action supervision. It can support that scoped objective; it
cannot by itself support a general text/image/audio/video Decision-quality
claim, since the source has no audio target and no supplied-option Decision
labels.
