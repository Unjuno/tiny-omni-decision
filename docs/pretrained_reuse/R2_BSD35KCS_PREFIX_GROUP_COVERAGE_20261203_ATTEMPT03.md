# BSD35k-CS live-prefix media integrity and group coverage — 2026-12-03

## Stable snapshot and byte-level verification

At 2026-12-03 04:22:26 JST, a fail-closed read-only audit of the still-running
attempt-07 acquisition captured a stable manifest/metadata snapshot. The
metadata digest and completed-row count matched the manifest. The audit then
read each referenced media file bytewise and verified its byte count and
SHA-256 against the acquisition record.

- Completed media rows: 6,197 of 28,590 selected
- Processed rows: 6,212, including 15 explicit duration exclusions
- Media files verified: 6,197 / 6,197
- Verified bytes: 7,469,211,164 (about 7.47 GB)
- Missing files, size mismatches, or SHA-256 mismatches: 0
- Observed classes: all 23
- Per-class row counts: minimum 8, median 191, maximum 1,287
- Distinct uploaders: 458
- Largest uploader: 2,288 rows (36.92% of the prefix)
- Ten largest uploaders: 4,324 / 6,197 rows (69.78%)
- Distinct uploaders per class: minimum 5, median 25, maximum 104
- Byte-verified duplicate hash groups: 4 groups / 4 excess rows
- Of those groups, 2 cross classes and 1 crosses uploaders
- Run metadata SHA-256: `b40cd264cb37e7db68f0a8bb290e580a7a4682c5b22ab736586179d30ff5c9b4`
- Manifest SHA-256: `bfde95faf0815bc9639c6b00a1efce80be136530e010ac120d138f4d35aed87d`

All four duplicate groups are confirmed by actual media bytes, not only by
publisher metadata. The cross-class duplicates are label conflicts that need
the existing separate blinded duplicate review and adjudication. The prefix is
still acquisition-order data rather than a random sample; group and class
support must be recomputed on the completed frozen corpus.

## What this establishes—and what it does not

This audit establishes file presence, declared-size agreement, byte integrity,
and exact byte-duplicate identity for this snapshot. It did not decode or play
the files, independently judge their semantic labels, measure acoustic
classifiability, or evaluate a model. The separate 453-item blind audio review
is still the label-quality gate. BSD35k-CS remains **not admitted for fitting**.

After acquisition completes, hash-verify the full frozen corpus, construct
connected components across uploader and exact-media identity, adjudicate
cross-class duplicate labels, finish the independent audio-only label review,
and verify per-class support in each group-disjoint fold. Do not infer label
quality from successful downloads or a large row count.

The machine-readable receipt is
[`bsd35kcs-prefix-group-coverage-20261203-attempt03.json`](../../manifests/pretrained_reuse/bsd35kcs-prefix-group-coverage-20261203-attempt03.json).
The repeatable fail-closed reader is
[`audit_bsd35kcs_prefix_group_coverage.py`](../../scripts/pretrained_reuse/audit_bsd35kcs_prefix_group_coverage.py).
