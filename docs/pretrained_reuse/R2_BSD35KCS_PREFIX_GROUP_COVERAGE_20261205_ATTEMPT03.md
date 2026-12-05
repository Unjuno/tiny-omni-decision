# BSD35K-CS attempt-08 prefix group support — 2026-12-05

## Result

A stable, **metadata-only** snapshot of the active attempt-08 acquisition was
captured at 2026-12-05 12:27:14 JST. It contains 16,937 completed media rows
out of 28,590 selected rows; 59 rows were explicitly excluded for duration.
The acquisition remained `IN_PROGRESS`.

All 457 frozen blind-review IDs were excluded from the fit-candidate support
count, including IDs not yet present in this prefix. Of those IDs, 261 occur in
the snapshot and 196 do not. The resulting partial candidate has 16,676 rows
and 1,173 uploader groups. Uploader is only a weak source-group proxy, not a
verified person, recording session, device, or environment.

| Class | Candidate rows | Uploader proxies |
|---|---:|---:|
| fx-a | 353 | 93 |
| fx-el | 841 | 129 |
| fx-ex | 597 | 60 |
| fx-h | 800 | 202 |
| fx-m | 1,115 | 127 |
| fx-n | 354 | 91 |
| fx-o | 3,063 | 280 |
| fx-v | 276 | 78 |
| is-e | 474 | 50 |
| is-k | 3 | 2 |
| is-p | 921 | 52 |
| is-s | 160 | 16 |
| is-w | 16 | 3 |
| m-m | 1,062 | 121 |
| m-si | 917 | 105 |
| m-sp | 753 | 44 |
| sp-c | 9 | 7 |
| sp-p | 17 | 3 |
| sp-s | 739 | 61 |
| ss-i | 126 | 71 |
| ss-n | 2,968 | 258 |
| ss-s | 341 | 58 |
| ss-u | 771 | 169 |

The ten largest uploader proxies account for 9,812/16,676 rows (58.84%); the
largest accounts for 2,981 (17.88%). Twenty of 23 classes have fewer than 200
uploader proxies, and five have fewer than 30. Four classes have fewer than 20
candidate rows. This support is inadequate for stable per-class claims under
the project's provisional group-count screen.

The manifest declares six duplicate-hash groups (six excess rows), including
two cross-class groups and one cross-uploader group. This run did **not** hash
the media files; these are manifest-declared duplicates only. A completed
corpus still needs media-byte and decoded-PCM identity closure, split checks,
and independent human label review. The 453-row and 8-row reviewer sheets
remain blank. The source is not admitted for fitting.

## Reproduction and limits

- Source commit: `f215fe7c5c4c2670c0fad5889f489e322498dd89`.
- Reader: [`audit_bsd35kcs_prefix_group_coverage.py`](../../scripts/pretrained_reuse/audit_bsd35kcs_prefix_group_coverage.py),
  metadata-only mode with the immutable review-ID reservation excluded.
- Run metadata SHA-256: `6de17a8c20faf0eada75cc5a59d42161ac3250b5407de5f596ad0852201aea2f`.
- Media manifest SHA-256: `c2d00c249aec404de5c0de71be5bd1d4cabe3bf8dcc79c1f8c4712065a12cc6e`.
- Exclusion-list SHA-256: `5202df1207df6db1efa7100302541ce034e0cb048c20da68096038a8ab6a0d3c`.
- Aggregate output SHA-256: `f11610a2bbff5c5288d8dc58a9472b80e5e8d6ca22b223aa8b2621ee5f93a8ca`.
- Local output: `D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-prefix-coverage-20261205-attempt-03\coverage.json`.

No audio, source labels, blind IDs, model, GPU, validation/test, or sealed-audit
content was opened. The live acquisition and its files were not modified. This
partial acquisition-order prefix is not a final corpus split or a representative
estimate; do not train, select, or claim model quality from these counts.

### Clarification added in attempt 04

The phrase “source labels” above was too broad: this metadata coverage script
does read each acquisition-manifest `class` field to calculate per-class row
and uploader counts. It did not open audio payloads, human reviewer responses,
the restricted review key, validation/test labels, model weights, or sealed
evaluation data. This clarification does not change the reported counts or
admission status.

## Next gate

Let the protected acquisition finish. Then, on a frozen complete snapshot,
re-run full media and duplicate identity closure and complete the independent
blind label review. If label quality or independent per-class support remains
insufficient, reject the source for fitting without dropping difficult
examples. Until these gates pass, do not add modality branches or auxiliary
losses to this audio task.
