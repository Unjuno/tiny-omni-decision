# BSD35k-CS attempt-07 live-prefix recheck — 2026-12-03 12:04 JST

## Snapshot and process state

The read-only prefix audit ran at `2026-12-03T03:04:45.463111Z`. It verified
that the manifest SHA-256 matched the run metadata and that the two metadata
reads were stable. PID 1644 was confirmed live before and after this audit; the
licensed-media acquisition continued without changes to its settings or output.

| Measure | Hash-consistent snapshot |
|---|---:|
| Completed media rows | 12,134 / 28,590 (42.45%) |
| Duration exclusions | 22 |
| Processed examples | 12,156 |
| Last processed Sound ID | `816736` |
| Observed classes | 23 |
| Rows per class, min / median / max | 11 / 506 / 2,277 |
| Unique uploaders | 940 |
| Uploaders per class, min / median / max | 8 / 56 / 189 |
| Largest uploader row count | 2,970 |
| Top-ten uploader share | 62.37% |
| Declared exact-hash duplicate groups / excess rows | 5 / 5 |
| Cross-class / cross-uploader duplicate groups | 2 / 1 |
| Completed-media file hash verification | Not run |
| Independent label review | Not completed |

The run metadata SHA-256 is
`5fe66276913fc46c7eeb7fed4fd82874d4a9171fa4b59b4158e9d2a71d91c2b8`; the
media-manifest SHA-256 is
`f55c9c4a80e37a9b855c9fe739eb5020f3a5a52b7d3df7a650ddcfbac76d36d6`.
The machine-readable audit is preserved outside Git at
`D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-prefix-check-20261203-attempt-12\prefix-audit.json`
with SHA-256
`55fcac8799604eb093049889c10f0856f38fe2fbf041d9dd912b62282fa77315`.

## Change from the prior stable snapshot

Compared with the 11:35 JST snapshot, this prefix contains 269 additional
completed rows and 35 additional uploaders. The top-ten uploader share moved
from 63.10% to 62.37%; minimum class support remained 11 rows from eight
uploaders, and the five declared duplicate groups remain unchanged. This is
acquisition-prefix composition only, not a representative sample or label
quality result.

After the hash-consistent snapshot, a later read of the live run metadata showed
12,142 completed rows and 22 exclusions. That later count is not paired with
the hashes above and is therefore not used in the coverage table. The process
was still live at the last check.

## Limits and disposition

The audit read only `run-metadata.json` and `media-manifest.jsonl`; it did not
open, decode, listen to, or hash any audio file. The acquisition process itself
continues fetching only the allowlisted training candidates. No model, GPU,
DCASE evaluation data, or sealed evaluation was used.

BSD35k-CS remains **NOT ADMITTED FOR FITTING**. The acquisition is incomplete;
full file integrity and source-identity closure, duplicate adjudication, and
independent human review of creator-selected labels remain open. Do not use
the larger prefix as evidence that those gates pass.

## Follow-up live snapshot — 2026-12-03 12:11 JST

A second read-only, hash-consistent snapshot was taken while PID 1644 remained
live. It reached 12,190/28,590 completed media rows (42.64%), 12,212 processed
examples, 944 uploaders, and 23 classes. Top-ten uploader share was 62.39%;
minimum class support remained 11 rows/eight uploaders. Five declared duplicate
groups remained, including two cross-class groups. This confirms continued
acquisition, but does not resolve the class-support or uploader-concentration
risks. The exact audit is outside Git at
`D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-prefix-check-20261203-attempt-13\prefix-audit.json`
(SHA-256 `4f1d97f0970087413d6e2ec39d7744f2ae35b3e959457c7b29d6fa025c582051`).
Audio files were not opened or rehashed, and no labels were human-reviewed.
