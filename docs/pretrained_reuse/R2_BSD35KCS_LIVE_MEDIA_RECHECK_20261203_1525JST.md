# BSD35k-CS live media-prefix recheck — 2026-12-03 15:25 JST

## Integrity result

The existing allowlisted training-data acquisition remained live during this
read-only audit. Its manifest and run metadata formed a consistent snapshot
containing 14,222 completed records. Every manifest-listed audio file was
opened as bytes and matched the recorded byte count and SHA-256:

- Files verified: 14,222 / 14,222.
- Total verified bytes: 19,061,003,686.
- Media-byte verification: PASS for this snapshot only.
- Acquisition process PID 1644 was not stopped, restarted, or modified.
- No model, GPU, non-allowlisted media, evaluation labels, or sealed audit was
  used.

The acquisition remained incomplete at 14,222 / 28,590 selected records
(49.75%); 46 duration exclusions had been recorded. This does not verify files
that arrive after the snapshot.

## Data-quality status

The snapshot contains 23 classes and 1,117 uploaders. Rows per class range
from 16 to 2,723 (median 590); uploader support per class ranges from 10 to
236 (median 66). The top ten uploaders contribute 8,298 / 14,222 rows
(58.35%). Six exact-hash duplicate groups remain, including two cross-class
groups and one cross-uploader group.

Media integrity does not establish class-label correctness. The two
independent blinded label-review sheets still contain 0/453 judgments each;
the two duplicate-review sheets contain 0/8 judgments each. This prefix is
not admitted for fitting. Full acquisition, full media verification, duplicate
adjudication, blinded label review, and a final group-safe split remain
separate requirements.

## Reproduction

```powershell
python scripts/pretrained_reuse/audit_bsd35kcs_prefix_group_coverage.py `
  D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-audio-allowlisted-train-20261202-attempt-07 `
  --verify-media-files `
  --output-json D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-prefix-current-media-audit-20261203-1525JST\prefix-audit.json
```

See the machine-readable [receipt](../../manifests/pretrained_reuse/bsd35kcs-live-media-recheck-20261203-1525jst.json) for exact metadata and manifest hashes.
