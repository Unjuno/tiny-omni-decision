# BSD35k-CS attempt-07 live-prefix recheck — 2026-12-03 11:35 JST

This is a fail-closed, metadata-only snapshot of the in-progress allowlisted
acquisition. PID 1644 was confirmed alive before and after the snapshot and was
left untouched. The audit verified a stable `run-metadata.json` /
`media-manifest.jsonl` hash pair. It did not open, listen to, decode, or hash any
audio payload.

## Snapshot

- Status: `IN_PROGRESS`; 11,865 completed media rows, 19 duration exclusions,
  11,884 processed of 28,590 selected (41.51%).
- Last processed Sound ID: `816252`.
- Run-metadata SHA-256:
  `9eb7b6512b95a139b5420c48cbbd13805efeb3965befd612e508ca2bbb3362d6`.
- Media-manifest SHA-256:
  `da80b4df59ee4070cfddffe72bff7c4ab9cd64b854baeabeb90d99a70532e5f0`.
- Prefix-audit SHA-256:
  `43f1f22df1c1e03c0da1124d069f86bee8269340667529bde3a2b01088bedf32`.
- Machine audit, outside Git:
  `D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-prefix-check-20261203-attempt-11\prefix-audit.json`.

## Data coverage signals

| Measure | Current prefix |
|---|---:|
| Observed classes | 23 |
| Rows per class, min / median / max | 11 / 481 / 2,230 |
| Unique uploaders | 905 |
| Uploaders per class, min / median / max | 8 / 52 / 180 |
| Top-ten uploader share | 63.10% |
| Declared exact-audio duplicate groups / excess rows | 5 / 5 |
| Cross-class / cross-uploader duplicate groups | 2 / 1 |
| Media-file hash verification | Not run |
| Independent human label review | Not completed |

Compared with the 07:40 JST snapshot (9,076 rows, 648 uploaders, 69.15%
top-ten share, minimum class support 10 rows from 6 uploaders), this prefix has
2,789 more rows and 257 more uploaders. The top-ten share is lower and minimum
class support is slightly higher. These are acquisition-order prefix
statistics, not final corpus coverage, representative sampling, or evidence
that the labels are correct. The same five declared duplicate groups remain,
including two cross-class groups.

## Disposition

BSD35k-CS remains **NOT ADMITTED FOR FITTING**. Completion, final media identity
closure, file integrity/decode checks, blinded duplicate adjudication, and
independent label review remain open. A larger prefix does not resolve those
quality gates. The existing review sheets were not opened for their contents in
this snapshot. No model/GPU work or sealed evaluation occurred.

## Preservation

The live process, settings, output, review sheets, and prior artifacts were not
modified. PID 1644 was alive after the audit; acquisition status remained
`IN_PROGRESS`.
