# BSD35k-CS live-prefix metadata coverage — 2026-12-03, attempt 04

## Snapshot

A stable, read-only metadata audit of the still-running attempt-07 acquisition
was captured at 2026-12-03 05:04:51 JST. The fail-closed reader verified that
the metadata and manifest hashes agree and that every completed row has the
required class, uploader, and media-identity fields. It did not open or hash
audio files.

- Completed media rows: 6,685 / 28,590 selected (23.38%)
- Processed rows: 6,700, including 15 explicit duration exclusions
- Observed classes: all 23; per-class rows min/median/max: 8 / 229 / 1,422
- Distinct uploaders: 509; per-class uploader support min/median/max: 5 / 30 / 114
- Largest uploader: 2,294 rows; top 10 uploaders: 4,586 / 6,685 (68.60%)
- Declared exact-hash duplicate groups: 5 groups / 5 excess rows
- Cross-class duplicate groups: 2; cross-uploader duplicate groups: 1
- Run metadata SHA-256: `47f9ddbb18430370072a23c0c64730ad43fe417fa0ff2d9d93adbd7219fd38bd`
- Manifest SHA-256: `91b8b43db49f14e68c8aac52b4ceb06870560f510fdffb1f67fab48105a21d4c`

Compared with attempt-03's byte-verified 6,197-row snapshot, this prefix has
488 more rows and 51 more uploaders. The top-ten uploader share is 68.60%,
down from 69.78%, while the number of declared duplicate groups rose from
four to five. These are acquisition-prefix statistics, not a final sampling
distribution. The newly added 488 rows have not been bytewise reverified in
this audit; attempt-03's media verification applies only to its own snapshot.

## Short progress sample

Three read-only metadata observations at 05:04:03, 05:04:23, and 05:04:43 JST
reported 6,677, 6,677, and 6,685 completed rows. This short 40-second sample
averaged 0.20 new completed rows/second, with one interval showing no change.
The rate is too short and bursty for a reliable completion estimate. The
process remains live and the acquisition metadata still says `IN_PROGRESS`;
no restart, pause, or configuration change was made.

## Data-quality decision

This count growth does not clear the data-quality gate. The minimum class has
only eight rows and five uploaders in this acquisition-order prefix, there are
two cross-class duplicate groups, and the two independent 453-item label
review sheets remain blank in the latest recorded review status. No semantic
label-quality conclusion is available. Keep BSD35k-CS **not admitted for
fitting** until acquisition closure, full byte/identity verification,
duplicate adjudication, and the independent label review are complete.

No model, GPU, sealed evaluation, or test labels were used. The audit wrote no
files into the live acquisition directory.

See the [machine-readable receipt](../../manifests/pretrained_reuse/bsd35kcs-prefix-group-coverage-20261203-attempt04.json)
and the [read-only audit script](../../scripts/pretrained_reuse/audit_bsd35kcs_prefix_group_coverage.py).
