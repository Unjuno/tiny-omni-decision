# BSD35k-CS attempt 07 prefix recheck — 2026-12-03 07:09 JST

This is a point-in-time, metadata-only snapshot of the live allowlisted
acquisition. PID 1644 (cquire_bsd35kcs_licensed_audio.py) was confirmed
running at 2026-12-03 07:09 JST and was left untouched. The audit uses the
fail-closed reader; it did not open or hash any audio, run a model, use a GPU,
or access evaluation/sealed-audit data.

## Snapshot

- Status: IN_PROGRESS; 8,708 media rows and 16 duration exclusions, 8,724
  processed of 28,590 selected (30.52%).
- Last processed Sound ID: 811106.
- Run metadata SHA-256: d5176786b99c82f783489343326b641375a65e78e5bccf93a330a5824f7fc3f6.
- Media manifest SHA-256:
  9336d1ef8b0a93c4109241d38e8788db1977a230b518fd552c1e86dee05de009.
- Prefix audit JSON SHA-256: $sha.
- Full machine receipt is outside Git at
  D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-prefix-check-20261203-attempt-08\prefix-audit.json.

## Quality gates still open

| Measure | Current prefix |
|---|---:|
| Observed classes | 23 |
| Per-class rows, min / median / max | 10 / 337 / 1,915 |
| Unique uploaders | 628 |
| Weakest class uploader support | 6 |
| Top-ten uploader share | 69.20% |
| Declared exact-audio duplicate groups | 5 |
| Cross-class duplicate groups | 2 |
| Human label review | Not completed |
| Media-file hash verification | Not run for this snapshot |

This prefix is acquisition-order dependent and is not a final corpus sample.
The class/uploader concentration and cross-class duplicates require final
full-corpus grouping and adjudication. The two independent 453-item review
sheets and two eight-item duplicate sheets remain the human-label gate; until
those are completed and the full corpus integrity checks pass, this source is
**NOT ADMITTED FOR FITTING**. Do not interpret this prefix as evidence of
model quality or as representative class coverage.

## Preservation

The acquisition remains live and unchanged. The existing run, source metadata,
review packages, prior results, and checkpoints were not modified. No training
or architecture experiment was started from this unadmitted prefix.
