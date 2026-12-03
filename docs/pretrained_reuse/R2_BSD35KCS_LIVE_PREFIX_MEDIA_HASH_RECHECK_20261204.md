# BSD35k-CS live-prefix media integrity recheck — 2026-12-04

## Result

The read-only prefix auditor ran with `--verify-media-files` against the active allowlisted acquisition. At the stable snapshot timestamp in the receipt, it verified **19,739 completed WAV files totaling 28,267,941,936 bytes**. Each file's observed byte count and SHA-256 matched the corresponding media-manifest entry. The receipt records the acquisition metadata hash, manifest hash, and exact snapshot time. Receipt SHA-256: `693FEB4F36F75B0FB1B369BC2DFD2A03D58DBBEF6D1C4F1CB4B2116D9DA77F4D`.

The verified prefix contained 23 classes and 1,521 uploaders. Top-ten uploader share was 54.11%; unique uploader support per class ranged from 13 to 364 (median 97). All 12 exact media-hash duplicate groups declared by the manifest were confirmed in the verified files, including two cross-class groups and one cross-uploader group.

The acquisition was still running after this snapshot. A later check showed 19,802 completed rows, 66 duration exclusions, and 19,868 processed rows. The 19,739-row audit is therefore a fixed prefix result and does not cover those later additions.

## Data-quality limits

The independent reviewer sheets remain blank: 0/453 judgments from each main reviewer and 0/8 duplicate adjudications from each reviewer. Exact media integrity does **not** validate the publisher labels, ensure class semantics are unambiguous, or establish independent source sessions. The sequential prefix may be biased by acquisition order. The receipt explicitly keeps `labels_human_verified=false`, `fit_admission=false`, and `sealed_evaluation_accessed=false`.

This audit read media bytes only to verify file hashes. It did not use a model, GPU, evaluation labels, or sealed-audit data. The corpus remains **not admitted for fitting** pending completion, full-corpus validation and the outstanding label review/adjudication.

## Reproduction

- Repository branch: `codex/r2-bsd35kcs-admission-gate-20261204`
- Repository commit during audit: `ad716a4de1b93ff827424a34680ceeeb52376260`
- Script: `scripts/pretrained_reuse/audit_bsd35kcs_prefix_group_coverage.py`
- Run directory: `D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-audio-allowlisted-train-20261203-attempt-08`
- Audit output: `D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-live-prefix-recheck-20261204-attempt-02\summary.json`
- Command: `python scripts/pretrained_reuse/audit_bsd35kcs_prefix_group_coverage.py <run-dir> --verify-media-files --output-json <new-output-json>`
