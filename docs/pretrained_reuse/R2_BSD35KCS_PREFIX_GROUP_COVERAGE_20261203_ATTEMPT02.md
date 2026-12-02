# BSD35k-CS live-prefix group coverage recheck — 2026-12-03

## Stable read-only snapshot

At 2026-12-03 04:18:59 JST, the running attempt-07 acquisition was read without
changing its process or files. The run metadata was byte-identical before and
after the read, its declared manifest SHA-256 matched the bytes read, and the
manifest row count matched `completed_examples`.

- Completed media rows: 6,165 of 28,590 selected
- Processed rows: 6,180, including 15 explicit duration exclusions
- Observed classes: all 23
- Per-class row counts: minimum 8, median 191, maximum 1,265
- Distinct uploaders: 457
- Largest uploader: 2,288 rows
- Ten largest uploaders: 4,302 / 6,165 rows (69.78%)
- Distinct uploaders per class: minimum 5, median 25, maximum 104
- Declared exact-hash duplicates: 4 groups / 4 excess rows
- Of those groups, 2 cross classes and 1 crosses uploaders
- Run metadata SHA-256: `8821991ca06464d17b114e41c364337af5478ba38682cce503d9ef0005b9e2aa`
- Manifest SHA-256: `33c0a7e5d7c26a9207ba6f913adff6be11e38f193185ca94dfc4134f6d9f8991`

The previous 5,456-row prefix had 70.86% of rows from its ten largest uploaders.
The current share is slightly lower at 69.78%, while the largest uploader still
contributes 37.1% of all completed rows. Since acquisition order is not a
random sample, these prefix figures are provisional and cannot describe the
final frozen corpus.

## Data-quality gate

This audit read only acquisition metadata and manifest records. It did not open
audio, independently verify the declared file hashes, judge labels, load a
model, use a GPU, or access sealed evaluation data. BSD35k-CS remains **not
admitted for fitting**. Creator-selected labels have not been independently
verified; the existing blinded human-review sheets remain the required label
quality gate. Exact-media duplicates must be checked against file contents and
adjudicated before constructing final media-identity groups and folds.

After acquisition completes, rerun the audit on a frozen snapshot, verify every
media hash, close uploader/media connected components, resolve duplicate-label
conflicts, finish the independent label review, and report per-class support in
each group-disjoint fold. Do not treat the row count or this acquisition prefix
as evidence of usable label quality.

The machine-readable receipt is
[`bsd35kcs-prefix-group-coverage-20261203-attempt02.json`](../../manifests/pretrained_reuse/bsd35kcs-prefix-group-coverage-20261203-attempt02.json).
The repeatable fail-closed reader is
[`audit_bsd35kcs_prefix_group_coverage.py`](../../scripts/pretrained_reuse/audit_bsd35kcs_prefix_group_coverage.py).
