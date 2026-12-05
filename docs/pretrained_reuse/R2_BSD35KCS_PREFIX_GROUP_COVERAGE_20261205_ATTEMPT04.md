# BSD35K-CS attempt-08 prefix group support — 2026-12-05, attempt 04

## Result

This is a new read-only metadata snapshot of the protected, still-running
attempt-08 acquisition. At **2026-12-05 15:38 JST**, the manifest contained
18,983 completed audio rows out of 28,590 selected; 61 items were recorded as
duration exclusions. PID 11472 was still the acquisition process. No process,
manifest, audio file, or checkpoint was modified.

The frozen 457-item human-review reservation was excluded from the potential
fit-candidate count, whether or not those IDs had reached the downloaded
prefix. The remaining prefix contained **18,668 rows and 1,335 uploader
proxies**. Uploader IDs are only a source-group proxy; they are not established
independent people, sessions, devices, or environments.

Compared with attempt 03, the identity-filtered prefix grew by 1,992 rows and
162 uploader proxies. The top-ten uploader share fell from 58.84% to 55.67%,
but support remains inadequate for a broad 23-class claim: **20 of 23 classes
have fewer than 200 uploader proxies and five have fewer than 30**. The least
supported classes have only 3, 3, 5, 7, and 19 uploader proxies. The manifest
declares ten duplicate-hash groups (ten excess rows), including two
cross-class groups and one cross-uploader group. These are declared
hash-collision groups only; this audit did not hash any media bytes or decode
PCM.

| Snapshot | Completed rows after 457-ID reservation | Uploader proxies | Top-10 share | Declared hash groups |
|---|---:|---:|---:|---:|
| Attempt 03, 12:27 JST | 16,676 | 1,173 | 58.84% | 6 |
| Attempt 04, 15:38 JST | 18,668 | 1,335 | 55.67% | 10 |

This increment is useful coverage evidence, but it does **not** clear the source
for fitting. Continue to preserve the live acquisition. After it completes,
verify every audio file and decoded-PCM identity, reconcile all splits and
duplicate groups, and obtain the frozen two-reviewer label audit. Do not treat
prefix growth alone as evidence that the final corpus has enough independent
support or correct labels.

## Reproduction and limits

- Source commit: `324944417798722387939020d9de340f1066cc5c`.
- Reader: `scripts/pretrained_reuse/audit_bsd35kcs_prefix_group_coverage.py`,
  metadata-only mode, excluding the frozen review reservation.
- Run metadata SHA-256:
  `006371c2d1f132010926b9f0e11f623d15a83ee9cb63df9131c84c6566091f60`.
- Media manifest SHA-256:
  `886a6216e53ee094909b8ff6ceb9db7c558e93bd1e626bce2ca62fd167ae7750`.
- Reserved-ID file SHA-256:
  `5202df1207df6db1efa7100302541ce034e0cb048c20da68096038a8ab6a0d3c`.
- Aggregate output SHA-256:
  `bc4b6f380d091d1bf8bdd663a987dca15d5c61572823621ce59d7e1e6d6ecf77`.
- Local output:
  `D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-prefix-coverage-20261205-attempt-04\coverage.json`.
- The grouping audit reads acquisition-manifest class and uploader metadata to
  produce class counts. It did not open audio payloads, reviewer-response
  sheets, the restricted review key, model weights, validation/test labels, or
  sealed-audit content. No model, GPU, or training run was used.

The acquisition is incomplete and the prefix follows acquisition order. The
support counts are descriptive only, not a representative estimate of the
finished corpus. Review-reserved IDs are not fit candidates even after download.
The fit gate remains false.

Machine-readable receipt:
[`bsd35kcs-prefix-group-coverage-20261205-attempt04.json`](../../manifests/pretrained_reuse/bsd35kcs-prefix-group-coverage-20261205-attempt04.json).
