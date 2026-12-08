# DROID supplemental scene-label join audit — 2026-12-08

## Decision

**Correction:** The initial aggregate omitted the sample count for invalid
`scene_id = -1` rows. A same-sample, generation-pinned recheck found 49 such
rows and corrected the valid-ID join to 1,778/1,999 (88.94%). See the
[correction record](R2_DROID_SCENE_LABEL_JOIN_CORRECTION_20261208.md). The
initial 89.21% raw equality rate and class counts including the sentinel are
not valid coverage/class-balance estimates.

The supplemental table provides coarse GPT-4V scene-category annotations for
collection `scene_id`s. It does **not** provide the paper's manually
consolidated physical-workspace identity map, so it does not close DROID's
group-disjoint split gate. Keep it out of model fitting and checkpoint
selection for now. It may later help describe environment mix, after a clean
split and label-quality review exist.

This distinction matters for data quality: the table has 2,080 rows and 2,080
distinct integer keys, including one invalid `-1` sentinel (2,079 valid scene
IDs). The DROID paper says collection IDs can point to the same physical
workspace. One row per ID is not one independent scene per row.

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
- The Parquet has 2,080 rows and 2,080 distinct integer keys, including one
  invalid sentinel ID `-1` (2,079 valid scene IDs); there are no duplicate or
  conflicting keys. The
  label distribution is strongly skewed: Industrial office 890, Home kitchen
  432, Industrial kitchen 375, and all remaining categories together 383.
- A generation-pinned refetch of the exact seed-17, 2,048-record raw metadata
  sample verified all 2,048 payload SHA-256 and GCS MD5 values before comparing
  IDs. A raw-key equality check matched 1,827 rows (89.21%) and did not match
  221. However, the table includes invalid sentinel ID `-1`, and the join
  calculation did not exclude it. The count of sample rows with `scene_id=-1`
  and the valid-ID join count are therefore `UNKNOWN`; 89.21% is not a valid
  scene-label coverage estimate. The sample contains 870 distinct scene IDs
  before joining, including any invalid IDs. This is not an estimate for the
  complete source.
- Among rows with raw-key equality (including any sentinel matches), the
  category counts were Industrial office 883, Industrial
  kitchen 312, Home kitchen 300, Home office 143, Home dining room 34,
  Bedroom 34, Bathroom 26, Hallway/closet/doorway 24, Industrial dining room
  18, Laundry 17, Living room 33, and Unknown 3.

The audit retained only aggregate counts; raw scene IDs, labels joined to
episode paths, raw task text, and identity values were not written to the
receipt. The Parquet and both aggregate receipts remain outside Git under
`C:/CodexArtifacts/pretrained-reuse-r2-local/droid-scene-label-audit-20261208-attempt-01/`.
The initial run summary SHA-256 is
`0e134769aba0597fd2ddb37fcbf7d3d7030104ebc8bf3e8e385fc35c068f08cc`; its
raw key-membership rate must not be interpreted as valid coverage. The
corrected interpretation receipt (`join-summary-interpreted.json`) SHA-256 is
`181122dbe8db48d0510e5249311ea4ae48d18ab7047ebfbc6849176305ef6fd2`.

## What this says about the data

The scene categories are useful metadata, but they are generated labels for
coarse room types, not human-verified task outcomes. A dominant office/kitchen
mix means a naive scene-classification auxiliary loss would inherit a strong
class imbalance. It would need per-class support and label review before it
could be treated as useful multi-output supervision.

The 89.21% raw-key equality rate is not a valid coverage figure because the
sentinel was not excluded; valid join coverage remains unknown. Missing joins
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
