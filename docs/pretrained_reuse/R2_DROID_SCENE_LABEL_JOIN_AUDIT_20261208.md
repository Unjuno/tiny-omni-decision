# DROID supplemental scene-label join audit — 2026-12-08

## Decision

The supplemental table provides coarse GPT-4V scene-category annotations for
collection `scene_id`s. It does **not** provide the paper's manually
consolidated physical-workspace identity map, so it does not close DROID's
group-disjoint split gate. Keep it out of model fitting and checkpoint
selection for now. It may later help describe environment mix, after a clean
split and label-quality review exist.

This distinction matters for data quality: the table has 2,080 distinct
collection IDs, but the DROID paper says collection IDs can point to the same
physical workspace. One row per ID is not one independent scene per row.

## Pinned source and join

- Hugging Face dataset revision:
  `Eventual-Inc/droid-scene-classifications@ba0e975ee98d799ef2dcb6e04e5551f1188fa716`.
- The card declares CC BY 4.0 and describes this as a Parquet mirror of the
  supplemental table released by the DROID authors. The authoritative
  supplemental ZIP is linked from DROID authors' GitHub issue #6.
- File:
  `scene_classifications.parquet/85a0e4f8-19ea-4db2-880f-286ac10a9502-0.parquet`,
  18,239 bytes, SHA-256
  `7eb5877d450df1680bf966b9419c3bd50c82e3a84e500acab726a81c6e0d6a55`.
- The Parquet has 2,080 rows and 2,080 distinct `scene_id`s. One row uses
  invalid sentinel ID `-1`; there are no duplicate or conflicting IDs. The
  label distribution is strongly skewed: Industrial office 890, Home kitchen
  432, Industrial kitchen 375, and all remaining categories together 383.
- A generation-pinned refetch of the exact seed-17, 2,048-record raw metadata
  sample verified all 2,048 payload SHA-256 and GCS MD5 values before joining.
  1,827 rows (89.21%) joined; 221 did not. The matched rows included 870
  distinct raw scene IDs before accounting for group-level scene-ID reuse.
  This row-level coverage is not an estimate for the complete source.
- The matched sample distribution was Industrial office 883, Industrial
  kitchen 312, Home kitchen 300, Home office 143, Home dining room 34,
  Bedroom 34, Bathroom 26, Hallway/closet/doorway 24, Industrial dining room
  18, Laundry 17, Living room 33, and Unknown 3.

The audit retained only aggregate counts; raw scene IDs, labels joined to
episode paths, raw task text, and identity values were not written to the
receipt. The parquet and compact aggregate receipt remain outside Git under
`C:/CodexArtifacts/pretrained-reuse-r2-local/droid-scene-label-audit-20261208-attempt-01/`.
Aggregate receipt SHA-256:
`0e134769aba0597fd2ddb37fcbf7d3d7030104ebc8bf3e8e385fc35c068f08cc`.

## What this says about the data

The scene categories are useful metadata, but they are generated labels for
coarse room types, not human-verified task outcomes. A dominant office/kitchen
mix means a naive scene-classification auxiliary loss would inherit a strong
class imbalance. It would need per-class support and label review before it
could be treated as useful multi-output supervision.

The 89.21% sample join also shows that this supplemental annotation does not
cover every sampled success metadata row in raw release 1.0.1. Missing joins
must not be filled by guessing from task text or appearance. The table neither
resolves duplicate workspaces nor supplies a valid Decision target, audio
supervision, or an independent evaluation partition.

## Next data gate

For DROID, the remaining gate is physical-workspace grouping: obtain an
auditable mapping from collection scene IDs to the paper's consolidated
workspace units, or use a conservative group split plus a justified manual
deduplication review on a training-only, license-cleared subset. Then report
the retained task/action support and independently grouped split counts before
feature extraction. Do not add a scene-classification head merely because the
label file is convenient; first show that its labels are reliable and add
information to the chosen Decision task.

No media, trajectory payload, validation/test/audit labels, model, or GPU was
used. The external GPU process was left untouched.

## Sources

- [Pinned scene-classification dataset card](https://huggingface.co/datasets/Eventual-Inc/droid-scene-classifications/tree/ba0e975ee98d799ef2dcb6e04e5551f1188fa716)
- [DROID authors' supplemental release announcement](https://github.com/droid-dataset/droid/issues/6)
- [DROID paper, scene grouping and duplicate-workspace limitation](https://autolab.berkeley.edu/assets/publications/media/2024-RSS-DROID.pdf)
- [DROID official metadata schema](https://github.com/droid-dataset/droid/blob/33ae6a67274f36d2e29525b86f23a56616ef43a7/droid/postprocessing/schema.py)
