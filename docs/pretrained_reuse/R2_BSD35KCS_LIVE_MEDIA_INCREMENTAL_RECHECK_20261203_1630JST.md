# BSD35k-CS incremental live-prefix verification — 2026-12-03 16:30 JST

## Result

The allowlisted attempt-07 acquisition remains live and was not modified. The
16:30 JST stable snapshot contained 14,883 completed media rows out of 28,590
selected rows (52.05%). It processed 14,932 records, with 49 duration
exclusions.

To avoid rereading the already verified 20.02 GB prefix, the incremental audit
first confirmed that its first 14,763 manifest rows still hash to the prior
verified manifest SHA-256. It then verified the byte count and SHA-256 of the
120 appended media files (317,529,360 bytes). The complete 14,883-row prefix is
therefore integrity-verified by the prior full scan plus this append-only chain;
cumulative verified media is 20,333,196,292 bytes. The current full manifest
hash is `e9649f87252291e421e97a3a415afdb286dd05c3c498968884737245217edfd9`.

The metadata-only group summary remains 23 classes and 1,155 uploader groups;
per-class independent uploader support ranges from 10 to 248. Six exact-hash
duplicate groups remain unresolved, including two cross-class groups.

## Data gate

This verifies acquired bytes and manifest continuity. It does not verify labels,
adjudicate duplicates, or establish the final grouped split. The 453-row label
review packages were still unanswered at the last check. No fit admission is
made; no model, GPU, DCASE evaluation payload, or sealed evaluation was used.
Any media appended after this 16:30 snapshot is outside the receipt.

## Reproduction

- Audit: `python -m scripts.pretrained_reuse.audit_bsd35kcs_prefix_group_coverage <run-dir> --verify-media-files --previous-verified-rows 14763 --previous-manifest-sha256 6aedd3f414381356d3809bb5573a02eb1fa2aa86fa09f16b9faeb9bdbbbdf733 --output-json <external-output.json>`
- Prior full snapshot: [`16:20 audit`](R2_BSD35KCS_LIVE_MEDIA_RECHECK_20261203_1620JST.md)
- Focused tests: 8 passed; Ruff passed for the auditor and tests.
- Machine receipt: [`bsd35kcs-live-media-incremental-recheck-20261203-1630jst.json`](../../manifests/pretrained_reuse/bsd35kcs-live-media-incremental-recheck-20261203-1630jst.json)
- External audit JSON: `D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-incremental-recheck-20261203-1628jst\prefix-audit-incremental.json`
