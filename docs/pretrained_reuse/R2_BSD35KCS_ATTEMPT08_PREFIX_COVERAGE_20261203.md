# BSD35k-CS attempt-08 prefix coverage — 2026-12-03

## Snapshot

At 21:29:01 JST, the existing stable-prefix auditor processed a consistent
snapshot of the separate attempt-08 run. It read `run-metadata.json` and
`media-manifest.jsonl` only; it did not open any WAV file, inspect audio
content, use GPU/model outputs, or access evaluation data.

| Measure | Snapshot |
|---|---:|
| Completed media rows | 16,155 / 28,590 selected |
| Explicit duration exclusions | 57 |
| Classes present | 23 / 23 |
| Per-class media rows, min / median / max | 16 / 595 / 2,921 |
| Unique uploaders | 1,213 |
| Per-class uploader support, min / median / max | 10 / 73 / 272 |
| Top ten uploaders' share | 59.0715% |
| Manifest-declared identical-file hash groups | 6 |
| Manifest-declared cross-class duplicate groups | 2 |
| Manifest-declared cross-uploader duplicate groups | 1 |

This snapshot remains an acquisition-order prefix, not a representative
corpus. Six manifest-hash duplicate groups include two cross-class groups;
these declared WAV-container hashes do not detect two different WAV files
that decode to identical PCM. The older 15,455-row decoded-PCM audit already
found seven exact-identity groups, including two cross-class groups. Full
decoded identity closure must be repeated after acquisition completes.

## Evidence and disposition

- Acquisition output: `D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-audio-allowlisted-train-20261203-attempt-08`.
- Stable snapshot result: `D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-prefix-coverage-20261203-attempt-08-snapshot-01.json`.
- Snapshot result SHA-256: `b5037e1f0f4f682c2258102931c015881ea4467fbaf2d09929186e11f4b4b967`.
- Snapshot run-metadata SHA-256: `7bf5b1a121d6835dbc3b36e37224ec06b1c8cbd11c8872faf24133c6eb97ef9a`.
- Snapshot media-manifest SHA-256: `94d390930f470874f8892ebec383e8f5f48370c13e8e57aa62fb4a4a978ea7c8`.
- Auditor: `scripts/pretrained_reuse/audit_bsd35kcs_prefix_group_coverage.py` at source commit `26530340f543d91124bd5ebfff9392f31e4b7e0e`.
- Auditor status: `IN_PROGRESS_PREFIX_METADATA_COVERAGE_ONLY`; media-hash verification `NOT_RUN`; label-human-verification `false`; fit-admission `false`.

Attempt-08 was still acquiring when observed. This record does not certify
source labels, independent group balance, or full media integrity. Do not fit
or select models from this prefix. Preserve all examples and the still-open
blind-review/adjudication gate; do not discard rare classes or resolve
cross-class groups algorithmically.
