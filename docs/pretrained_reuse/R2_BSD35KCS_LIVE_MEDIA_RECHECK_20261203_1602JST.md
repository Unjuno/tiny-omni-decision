# BSD35k-CS live media-prefix verification — 2026-12-03 16:02 JST

## Verified snapshot

The allowlisted acquisition PID 1644 was still live. A consistent,
read-only snapshot of attempt 07 was captured while it continued running:

- Processed selections: 14,604 / 28,590.
- Completed media rows: 14,558 / 28,590 (50.91%).
- Duration exclusions: 46.
- All 14,558 files in this manifest snapshot matched declared byte sizes and
  SHA-256 values.
- Verified media bytes: 19,664,454,946.
- Snapshot manifest SHA-256:
  `1ad5e60df455ac42caebb1d2f6f1447b2307a209312cbd4885a566496ff09072`.
- Snapshot run-metadata SHA-256:
  `0a7721bfe0be28e74ca5fc54daa86fab66c3ae9e64fadb2e4d68a66e5bf12084`.

The prior full integrity snapshot verified 14,222 files. This snapshot adds
336 verified files. Attempt 07 remains incomplete; any media added after the
captured manifest is outside this receipt. PID 1644 was not stopped,
restarted, or modified.

## Data-quality gate

Metadata reports 23 classes and 1,137 uploaders; unique uploaders per class
range from 10 to 241 (median 67). The top ten uploaders account for 58.44%
of the prefix. Six exact-hash duplicate groups remain, including two
cross-class groups and one cross-uploader group. Duplicate source labels still
need independent adjudication. Both sanitized human-review packages remain
unanswered, and no audio labels have been human-verified.

The prefix is integrity-verified, not label-verified, and is **not admitted for
fitting**. Full acquisition, full-manifest integrity verification, reviewer
judgments/adjudication, and final group-safe split construction remain open.
No model, GPU, sealed evaluation, or non-allowlisted source was accessed.

## Reproduction

```powershell
python scripts/pretrained_reuse/audit_bsd35kcs_prefix_group_coverage.py `
  D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-audio-allowlisted-train-20261202-attempt-07 `
  --verify-media-files `
  --output-json D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-prefix-current-media-audit-20261203-1600JST\prefix-audit.json
```

The exact machine receipt is linked in the roadmap. The active process may
extend the manifest after this snapshot, so rerun a full integrity audit after
acquisition completes before considering a frozen corpus.
