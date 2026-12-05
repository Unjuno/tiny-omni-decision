# BSD35K-CS source-group support after review exclusions — 2026-12-05

## Measured support

A stable metadata snapshot of 22,734 completed rows was joined against the
immutable 457-ID review reservation. All reserved IDs remain excluded, whether
present in this prefix or not. This leaves 22,348 rows and 1,628 uploader
groups in the prefix. Uploader is only a source-group proxy: it does not prove
that different uploaders are independent recording environments or that one
uploader's clips are independent.

| Class | Rows after ID exclusion | Uploader groups |
|---|---:|---:|
| fx-a | 532 | 136 |
| fx-el | 1,526 | 189 |
| fx-ex | 721 | 85 |
| fx-h | 1,021 | 291 |
| fx-m | 1,268 | 186 |
| fx-n | 472 | 138 |
| fx-o | 3,746 | 426 |
| fx-v | 554 | 111 |
| is-e | 640 | 58 |
| is-k | 9 | 4 |
| is-p | 1,440 | 70 |
| is-s | 225 | 20 |
| is-w | 16 | 3 |
| m-m | 1,487 | 163 |
| m-si | 1,124 | 140 |
| m-sp | 856 | 56 |
| sp-c | 21 | 12 |
| sp-p | 34 | 9 |
| sp-s | 892 | 78 |
| ss-i | 225 | 124 |
| ss-n | 3,979 | 341 |
| ss-s | 423 | 74 |
| ss-u | 1,137 | 258 |

The 10 largest uploaders contribute 11,793/22,348 remaining rows (52.77%); the
largest contributes 2,985 rows (13.36%). Nineteen of 23 classes have fewer than
200 uploader groups, and five have fewer than 30. The project's provisional
200-independent-group screen is not met by most classes even under this
generous uploader proxy. Sparse classes (`is-k`, `is-w`, `sp-c`, `sp-p`) do not
support stable class-specific quality claims at this size.

## Interpretation

These counts are from an incomplete acquisition prefix and uploader identities,
not verified people, recording sessions, microphones or environments. The
source's labels are still not human-reviewed; the 453-item blind review sheets
remain blank. The counts do not prove what another held-out task will achieve,
and must not be used to silently drop hard classes. Keep the source
`NOT_ADMITTED_FOR_FIT`; do not train a classifier or claim an audio accuracy
target from this screening.

## Reproduction

- Candidate media-manifest SHA-256:
  `59260374bc8fa8ae76cbd54a7b4b25af51ebcfcee31025a1025a816f19e9f4e2`.
- Reservation-file SHA-256:
  `5202df1207df6db1efa7100302541ce034e0cb048c20da68096038a8ab6a0d3c`.
- Metadata-only output:
  `D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-prefix-coverage-20261205-attempt-02\coverage.json`.
- Output SHA-256:
  `0955cd09c3da249c3f34509dc10838247e4fed9a53d1593f0d8c283010646d8d`.
- The report's code path is [`audit_bsd35kcs_prefix_group_coverage.py`](../../scripts/pretrained_reuse/audit_bsd35kcs_prefix_group_coverage.py)
  with `--exclude-ids-file`; no audio payload, labels, model, GPU, sealed
  evaluation or paid compute was accessed.
