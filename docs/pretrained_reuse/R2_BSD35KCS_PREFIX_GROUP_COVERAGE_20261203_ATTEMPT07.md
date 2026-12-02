# BSD35k-CS live-prefix metadata coverage — 2026-12-03, attempt 07

At 2026-12-03 05:58:58 JST, a fail-closed reader captured a stable,
metadata-only snapshot of the still-running allowlisted attempt-07 acquisition.
This audit did not open or hash audio payloads. The acquisition itself was
still live when checked afterward; no process was stopped or changed.

- Completed rows: 7,397 / 28,590 selected (25.87%)
- Processed: 7,412, including 15 explicit duration exclusions
- Classes: 23; per-class rows min/median/max: 9 / 271 / 1,569
- Unique uploaders: 565; per-class uploader support min/median/max: 6 / 34 / 120
- Top-ten uploader share: 5,096 / 7,397 (68.89%); largest uploader: 2,407
- Declared duplicates: 5 groups / 5 excess rows; 2 cross-class groups and
  1 cross-uploader group
- Run-metadata SHA-256: `0f2136efac775a26af4b8a088f5ad8fdbfda2ede5cec03c46f4aaf896890a432`
- Manifest SHA-256: `54af207f6151e3cdc59c7de4bd2bbbcc850cc111f089c1ce0f1879a701a1094a`

Compared with attempt 06 at 05:41:16 JST, this snapshot adds 280 completed
rows and 8 uploaders over 1,062 seconds. The top-ten share increased by 0.42
percentage points (68.47% to 68.89%); the largest uploader grew from 2,298 to
2,407 rows. The minimum class support improved only from 9 to 9 rows and from
6 to 6 uploaders, while the five declared duplicate groups—including two
cross-class groups—did not change. Minimum class row and uploader support
remained unchanged. This prefix therefore still shows material uploader
concentration and class-level support limitations; it is not a final
corpus characterization because acquisition order is incomplete and may be
nonrepresentative.

The independent label-review and duplicate-adjudication sheets have not been
completed in the evidence available to this audit. No media-file hash check,
model/GPU use, or sealed-evaluation access occurred. BSD35k-CS remains **not
admitted for fitting** pending full acquisition, byte and identity closure,
duplicate adjudication, and independent label review. A later metadata read
observed 7,405 completed rows, but that was a different live snapshot and is
not mixed into this receipt.

The [machine-readable receipt](../../manifests/pretrained_reuse/bsd35kcs-prefix-group-coverage-20261203-attempt07.json)
records the captured snapshot and the comparison to attempt 06.
