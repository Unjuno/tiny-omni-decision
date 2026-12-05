# BSD35k-CS acquisition-prefix group coverage — 2026-12-03

## Snapshot and aggregate findings

This read-only metadata audit took a stable snapshot of the live attempt-07
manifest. The metadata hash was stable around the read, matched the manifest
digest, and the row count matched the completed count.

- Completed media rows: 5,456 of 28,590 selected (12 explicit duration exclusions)
- Observed classes: all 23
- Per-class row counts in this prefix: minimum 8, median 143, maximum 1,108
- Distinct uploaders: 410
- Rows from the largest uploader: 2,089
- Rows from the ten largest uploaders: 3,866 / 5,456 (70.86%)
- Distinct uploaders within each observed class: minimum 5, median 23, maximum 95
- Manifest SHA-256: `a049d2884bcd8edf978c1cc3afa8f42a12bdf6ed52f587a421c1545c75f6a1d4`

The prefix is visibly class- and uploader-concentrated. It must not be treated
as the final corpus distribution: acquisition order can bias a partial prefix,
and all uploader/support counts must be recomputed from the completed frozen
corpus. Still, this evidence makes row-random splits inappropriate. The final
task needs a group-aware split and per-class held-out uploader support; classes
with only five observed uploaders in this prefix are especially fragile.

## Scope and gate

Only manifest metadata was read; audio was not opened, labels were not
independently verified, and no model, GPU, or sealed evaluation was used. Keep
the source unadmitted. After acquisition completion, re-run this coverage audit
on the full candidate alongside exact-media closure, uploader/media connected
components, independent audio-only label review, and per-fold class support.
Do not rebalance by duplicating rows or discard difficult examples to improve
the eventual score.
