# BSD35k-CS acquisition resume — 2026-12-03

## State at 20:10 JST

The previous `attempt-07` output remained unchanged at 15,455 verified WAVs.
The acquisition process was not live when this resume was prepared. A new,
separate output, `D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-audio-allowlisted-train-20261203-attempt-08`, was started from the pinned partial prefix.

Before writing the new run, the existing resume verifier checked the old
manifest and each WAV's selected-prefix order, metadata, size, SHA-256, and
decoded WAV shape. It then copied 15,455 files (21,623,994,846 bytes) into
attempt-08. No files in attempt-07 were changed. The new run recorded the
parent manifest hash as
`d84a26161ab82ffbb6241d8c243cfccbffb23df3fd602596280343c233464b4f`.

The first three saved progress observations were:

| Time (JST) | Completed | Processed | Last sound ID |
|---|---:|---:|---|
| 20:07:26 | 15,471 | 15,524 | 823668 |
| 20:08:50 | 15,487 | 15,540 | 823684 |
| 20:10:08 | 15,503 | 15,556 | 823702 |

There are 53 duration exclusions. The observed rate was 32 completed WAVs in
162 seconds, or about 11.9 WAVs/minute. Extrapolating 13,034 still-unprocessed
rows at this initial rate gives about 18.3 hours. This is a rough early-run
estimate, not a completion promise; the rate must be recalculated from a longer
stable window. At the snapshot, status was `IN_PROGRESS`; no final media
manifest hash or corpus-validation result exists.

## Execution and controls

- Source worktree commit: `fd58c94ebc7bb46222581f19b42f755b30201cac`.
- Source: pinned Zenodo BSD35k-CS v1 metadata; the allowlist remains CC0 and
  CC BY 4.0 only. The downloader's fail-closed eligibility and file integrity
  checks remain active.
- Command:
  `python -B scripts/pretrained_reuse/acquire_bsd35kcs_licensed_audio.py "D:\\CodexArtifacts\\pretrained-reuse-r2-local\\bsd35kcs-metadata-audit-20261202-attempt-01\\metadata.zip" "D:\\CodexArtifacts\\pretrained-reuse-r2-local\\bsd10k-metadata-audit-20261201-attempt-01\\metadata.zip" --output "D:\\CodexArtifacts\\pretrained-reuse-r2-local\\bsd35kcs-audio-allowlisted-train-20261203-attempt-08" --resume-from "D:\\CodexArtifacts\\pretrained-reuse-r2-local\\bsd35kcs-audio-allowlisted-train-20261202-attempt-07"`
- Attempt-08 process was observed running as PID 8700 at the snapshot. It is
  local CPU/network/disk work; no model or GPU was used.
- The output uses D: and its free space was about 190 GB before the resume.
  C: is full. No cloud compute or paid service was used.
- No reviewer sheet, label, model input, or sealed evaluation was accessed.

## Data disposition

Acquisition does not clear the data-quality gate. Keep BSD35k-CS unadmitted
for fitting until all selected media are acquired or explicitly excluded,
exact-media groups are closed and assigned without leakage, the frozen blind
label-review and duplicate-adjudication sheets are completed by independent
reviewers, and the resulting gate is validated. The prefix's signal outliers
remain review flags only: no sample was dropped or relabeled.

The attempt is ongoing; this note is a progress receipt, not a completion
claim. The worktree code and legacy attempt-07 were not modified by the run.
