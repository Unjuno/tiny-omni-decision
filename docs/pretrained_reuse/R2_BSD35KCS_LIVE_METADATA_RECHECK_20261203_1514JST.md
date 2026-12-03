# BSD35k-CS live metadata recheck — 2026-12-03 15:13 JST

## Result and limits

The existing allowlisted acquisition remains live and **not admitted for
fitting**. PID 1644 was confirmed alive at 15:13 JST and was not stopped,
restarted, or modified. A read-only metadata audit accepted one internally
consistent `run-metadata.json` / `media-manifest.jsonl` snapshot. It did not
read or hash audio files, review labels, run a model, use a GPU, or access
sealed evaluation data.

| Snapshot measure | Value |
|---|---:|
| Selected / complete | 14,079 / 28,590 (49.24%) |
| Processed / duration-excluded | 14,124 / 45 |
| Observed classes / uploaders | 23 / 1,093 |
| Rows per class, min / median / max | 15 / 585 / 2,681 |
| Uploaders per class, min / median / max | 10 / 66 / 232 |
| Top-ten uploader share | 8,291 / 14,079 (58.89%) |
| Declared duplicate-hash groups | 6 (2 cross-class; 1 cross-uploader) |

The metadata/manifest pair was stable during the audit and its hashes are
recorded in the machine receipt. That proves consistency of this prefix
snapshot, not integrity of the corresponding audio bytes. The earlier
13,831-file media-hash receipt covers only that earlier prefix. No conclusion
about human label correctness or generalization follows from these counts.

## Data-quality decision

Do not fit from this partial corpus. The minimum class has only 10 uploader
groups, below the roadmap's provisional 200-group screening floor. Six exact
duplicate groups still need adjudication, and the existing blinded human label
and duplicate review sheets have not been completed. Acquisition completion,
full media-byte verification, group/duplicate closure, and independent label
review are separate gates; reaching 50% downloaded closes none of them.

## Reproduction

```powershell
python scripts/pretrained_reuse/audit_bsd35kcs_prefix_group_coverage.py `
  D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-audio-allowlisted-train-20261202-attempt-07 `
  --output-json D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-prefix-current-recheck-20261203-1514JST\prefix-audit.json
```

The command intentionally omitted `--verify-media-files`. The machine receipt
is [`bsd35kcs-live-metadata-recheck-20261203-1514jst.json`](../../manifests/pretrained_reuse/bsd35kcs-live-metadata-recheck-20261203-1514jst.json).
