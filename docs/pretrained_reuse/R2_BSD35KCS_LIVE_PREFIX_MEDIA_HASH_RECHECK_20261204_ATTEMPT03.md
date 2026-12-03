# BSD35k-CS live-prefix media integrity recheck — attempt 03

## Result

The existing read-only prefix auditor ran with `--verify-media-files` against the active allowlisted acquisition. Its stable snapshot (`2026-12-03T18:54:06.649942Z`, 2026-12-04 03:54:06 JST) contained **20,114 completed WAV files totaling 29,048,807,192 bytes**. Every file's observed byte count and SHA-256 matched its media-manifest row. The machine receipt SHA-256 is `141DA4442CC519ADAF69AF44C6E6C48285B12AF1906941960DDE86A853520B3A`.

The snapshot covered 23 classes and 1,555 uploaders. The top ten uploaders account for 10,800 rows (53.6939%). Class row support had min/median/max of 25/658/3,511; uploader support per class had min/median/max of 14/98/380. Twelve exact duplicate hash groups (12 excess rows) were confirmed, including two cross-class groups and one cross-uploader group. Keep duplicates in the data record and resolve cross-class semantics through the separate blinded adjudication process.

At a follow-up poll at 2026-12-04 03:54:49 JST, acquisition PID 8700 still existed and metadata reported 20,178 completed examples, 20,244 processed, 66 duration exclusions, and `IN_PROGRESS`. Those later counts are not part of the fixed 20,114-file audit snapshot.

## Admission status and limits

This is a byte-integrity and source-concentration result only. It does not validate publisher labels, disambiguate sound categories, prove speaker/session independence, or establish a useful decision task. The last recorded independent label-review status (2026-12-03) was blank: 0/453 main judgments per reviewer and 0/8 duplicate adjudications. This hash audit did not modify or score the reviewer sheets. Consequently the corpus remains **not admitted for fitting**. A full-corpus audit and the outstanding independent human review are still required after acquisition ends.

The prefix is selection-order dependent. No model, GPU, sealed evaluation, or training was used. The auditor read media only to verify its hashes and sizes. The active acquisition was not stopped or modified.

## Reproduction

- Repository branch: `codex/r2-bsd35kcs-admission-gate-20261204`
- Source commit: `c41885d3919d966b254083b80d09210e06ef1fba`
- Script: `scripts/pretrained_reuse/audit_bsd35kcs_prefix_group_coverage.py`
- Run directory: `D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-audio-allowlisted-train-20261203-attempt-08`
- Raw result: `D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-live-prefix-recheck-20261204-attempt-03\summary.json`
- Command: `python scripts/pretrained_reuse/audit_bsd35kcs_prefix_group_coverage.py <run-dir> --verify-media-files --output-json <new-output-json>`
- Receipt SHA-256: `141DA4442CC519ADAF69AF44C6E6C48285B12AF1906941960DDE86A853520B3A`
