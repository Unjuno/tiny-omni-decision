# BSD35k-CS live-prefix coverage recheck — 2026-12-04, attempt 05

## Snapshot

A read-only metadata auditor captured a stable snapshot at **2026-12-03 19:54:24 UTC** while the licensed audio acquisition continued. The prefix had **20,720 completed media rows**, **68 duration exclusions**, and **20,788 processed examples** out of 28,590 selected. All 23 classes were represented across 1,561 uploaders. The top ten uploaders accounted for **54.80%** of rows; per-class uploader support ranged from 14 to 383 (median 99). The manifest declared 12 exact-hash duplicate groups, including two cross-class groups and one cross-uploader group.

This is a metadata and grouping snapshot only. It did not read audio payloads or verify WAV bytes, and it does not establish label correctness, independent recording sessions, or representativeness of the acquisition-order prefix. Human label review remains unresolved. The corpus remains **not admitted for fitting**.

## Reproduction and integrity

- Repository branch: `codex/r2-bsd35kcs-admission-gate-20261204`
- Source commit: `2e6c153168b28c3599bbc95713da80702640a5c7`
- Read-only auditor: `scripts/pretrained_reuse/audit_bsd35kcs_prefix_group_coverage.py`
- Live acquisition directory: `D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-audio-allowlisted-train-20261203-attempt-08`
- Snapshot report: `D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-live-prefix-coverage-20261204-attempt-05\summary.json`
- Snapshot report SHA-256: `CB3861C50A2100320909593CFF9D17A02EB0288F39B5246C2A47647A6AD5CC9F`
- Snapshot run-metadata SHA-256: `1bd6b27931f7520a468edda949dc7208034327ae54b8a9463ac144f92173be6f`
- Snapshot media-manifest SHA-256: `da35aceb40fd3dd26f0ff96bcd91d752a5b5a40aba5148cfb0b250d83f0e7b6d`
- Auditor status: stable metadata snapshot; media hash verification not run; no model/GPU, fit, or sealed evaluation access.

The acquisition process was live during this check and was not stopped or modified. The snapshot does not certify any later rows.
