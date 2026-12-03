# BSD35k-CS live media-prefix verification — 2026-12-03 16:20 JST

## Result

A stable snapshot of the still-running allowlisted acquisition contained
14,763 completed media rows out of 28,590 selected rows (51.63%), with 49
duration exclusions. All 14,763 files (20,015,666,932 bytes) were read and
their byte sizes and SHA-256 hashes matched the acquisition manifest. This
adds 205 verified files to the 14,558-file prefix verified at 16:02 JST.

The acquisition process (PID 1644) remained unmodified. A metadata-only check
immediately after the hash pass observed 14,795 completed rows; those additional
32 rows are outside this receipt's verified snapshot.

## Data-quality status

The snapshot covers 23 classes and 1,155 uploader groups. Per-class row counts
range from 16 to 2,773; distinct uploader support ranges from 10 to 248, with
median 68. The top ten uploaders contribute 58.25% of rows. Six exact-hash
duplicate groups remain unresolved, including two spanning classes and one
spanning uploaders.

This is file-integrity and coverage evidence only. Human label review and
duplicate adjudication remain incomplete, and no final grouped train/validation
corpus is admitted. Do not fit a model from this prefix yet. Hashing read the
audio bytes but decoded no audio. No DCASE evaluation media or labels, model,
GPU, or sealed evaluation were accessed.

## Reproduction and snapshot identity

- Source attempt: `bsd35kcs-audio-allowlisted-train-20261202-attempt-07`
- Run-metadata SHA-256: `6d8a0ca5824d488fdaa060685d45f551e2183fa56baf985db8f3583510079a0e`
- Media-manifest SHA-256: `6aedd3f414381356d3809bb5573a02eb1faeb9bdbbbdf733`
- Machine receipt: [`bsd35kcs-live-media-recheck-20261203-1620jst.json`](../../manifests/pretrained_reuse/bsd35kcs-live-media-recheck-20261203-1620jst.json)
- External full audit: `D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-live-recheck-20261203-1620jst\prefix-audit-hashed.json`
- External audit SHA-256: `3E66DEAFC4C2216BCA559CE5E6F85ECDB275D00B45D8D121E1287BEC61BDD3EE`
- The report and receipt describe the exact 14,763-row snapshot; later rows are not silently included.
