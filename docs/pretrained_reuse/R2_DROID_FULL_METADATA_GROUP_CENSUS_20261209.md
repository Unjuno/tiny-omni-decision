# DROID full success-metadata group census — 2026-12-09

## Decision

The pinned DROID raw 1.0.1 inventory contains 59,740 success-path metadata
objects, but that is not 59,740 independent workspaces or verified training
examples. Keep DROID **not admitted for fitting**. This full metadata census
does not resolve the authors' physical-workspace deduplication problem, and it
does not check whether instructions match actions. Do not begin feature
extraction or training from these counts.

The result reinforces the data-quality concern: exact normalized task strings
are highly concentrated, and conservative linking by all available site,
robot, scene, and user keys collapses the records into only 12 connected
components. That 12 is an intentionally conservative linkage result, not an
estimate of the true number of independent workspaces. It demonstrates that
the available keys are insufficient for a defensible train/validation split;
it does not prove that DROID has only 12 physical environments.

## Pinned source and execution

- Source: `gs://gresearch/robotics/droid_raw/1.0.1/`,
  `**/metadata_*.json`.
- Inventory receipt: `C:/CodexArtifacts/pretrained-reuse-r2-local/droid-raw-metadata-index-20261208-attempt-01/receipt.json`, SHA-256
  `7898b4c2a2c0a7b3dbc4b8140a957a9515e8ecf94905470599c35a990e444369`.
- Canonical object index: 74,896 rows, SHA-256
  `ea7b6ed83d97c1ece0b330b9337a4cc226aa076a26ac934bbb472d0c25b9079b`.
- We fetched every one of the 59,740 success-path metadata bodies using the
  listed GCS object generation. All 59,740 passed listed-size and GCS MD5
  checks. No retries remained failed; the census completed with zero errors.
- 105,973,165 metadata bytes streamed in 7,978.9 seconds (2 h 12 m 59 s),
  7.49 records/second including the complete run. The three-run 64-record
  preflight averaged 8.66 records/second at 32 workers.
- The run began 2026-12-08 22:19:10 UTC and finished 2026-12-09 00:32:09 UTC.
- CPU/network only. No GPU, paid compute, media, action/trajectory payload,
  validation/test/sealed-audit split, or model was used.
- Executed command:

  ```text
  python scripts/pretrained_reuse/audit_droid_full_metadata_group_coverage.py --metadata-index C:/CodexArtifacts/pretrained-reuse-r2-local/droid-raw-metadata-index-20261208-attempt-01/objects.jsonl --output-dir C:/CodexArtifacts/pretrained-reuse-r2-local/droid-raw-full-metadata-group-coverage-20261209-attempt-01 --attempt-id droid-full-metadata-group-coverage-20261209-attempt-01 --workers 32
  ```

- Repository base commit: `cc39c4d4b12b8aabc968e6eaf69e494c781f45d8`.
- Audit script SHA-256: `75f93c8f5104909f5a7b5c0dadc380d36bac5293d0f0594d215ae43972493c07`.
- CPU test SHA-256: `2d155eff20d14d2df414ff7f322b2ed9ece0b1cc26cd2e2f9ddb741a8a3bb0d6`.

The external run result SHA-256 is
`a12ec40a6f003816643675dc85182f7082fb05feb1b4a8461e261ad168d6f6e9`.
The external hashed-records SHA-256 is
`d998147aaa19fdc313335378fe281d0e7488a8438a032f885c935c44c6512f07`.
The per-object ordered metadata-payload digest is
`c1661712b8ce319d2cf1444ca439caf95dcc7c273e316344cc4c26fddb31de5a`.
These external files remain outside Git; the manifest records their paths and
hashes. Persisted rows contain domain-separated SHA-256 values, integrity
facts, and numeric fields, not literal identity values or task text. These
hashes use a public domain string rather than a secret salt, so they are
pseudonyms, not anonymization; known IDs or task phrases can be dictionary
matched. Keep the detailed external rows local and do not publish them.

## Observed data support

| Metadata-only measure | Full success-path census |
| --- | ---: |
| Generation/size/MD5 verified metadata records | 59,740 / 59,740 |
| Required identity fields present | 59,740 / 59,740 |
| Positive trajectory length | 59,740 / 59,740 |
| Metadata `success == true` | 59,737 / 59,740 |
| Path lab matches metadata lab | 59,740 / 59,740 |
| Unique `(lab, building)` site keys | 80 |
| Unique `(lab, robot, building)` keys | 100 |
| Unique `(lab, robot, building, scene_id)` keys | 1,945 |
| Unique user keys | 77 |
| Unique `(lab, robot)` keys | 35 |
| Unique normalized exact task-text hashes | 985 |
| Rows in most frequent exact task text | 11,851 (19.84%) |
| Exact task texts with one row | 443 |
| Trajectory length median / p95 / maximum | 226 / 792 / 34,377 |
| Conservative linked components | 12 |
| Largest conservative component | 27,172 records (45.48%) |

The component rule links records sharing any `(lab, building)`,
`(lab, robot, building)`, scene key, user, or robot identity. This is useful
for identifying how broad split constraints become, but it can merge distinct
physical workspaces and must not be called a workspace count. At the other
extreme, the 1,945 scene keys cannot be assumed independent: the source paper
describes repeated physical workspaces under different collection scene IDs.
The earlier sample found 877 scene keys among 2,048 rows; the full census shows
1,945 across all 59,740, so the sample's scene coverage is not a safe basis for
corpus-size extrapolation.

The 985 exact-string groups are not 985 semantic tasks. Paraphrases may split
the same instruction, and a repeated instruction may describe different
actions or scenes. The 3 rows whose metadata `success` value is not `true`,
and the trajectory-length extreme, need record-level quality checks before
any candidate cohort is admitted. No such review was performed here.

## Data gate and next work

1. Find an authoritative, auditable physical-workspace mapping that reconciles
   collection scene IDs and duplicate workspaces. Existing public code and the
   cited scene-category supplement do not provide this mapping.
2. Define the narrow target task and validate instruction/action consistency,
   trajectory quality, and task/scene support on TRAIN only.
3. Estimate group-disjoint train/validation sizes after those exclusions.
4. Only if those gates pass, freeze a new split and proceed to the already
   required frozen-feature Path A Decision implementation with video-only,
   state-only, fused, shuffled, and missing-input controls.

DROID has video, robot state, language, and action supervision but no audio
target and no supplied-option Decision labels. Even if admitted for a narrow
robot next-action imitation task, it cannot establish general multimodal
Decision quality or the text/image/audio/video target. Prefer a different
source if it offers stronger target validity and auditable group identities.

## Verification

- CPU unit tests for generation-pinned retrieval checks, hashed-only metadata
  summaries, group-linking/counts, and deterministic output aggregation: 5
  passed.
- Ruff for the new audit script and tests: passed.
- No training, feature extraction, checkpoint writes, or validation was run.
