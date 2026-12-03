# BSD35k-CS stopped-prefix audit — 2026-12-03

## Result

The allowlisted acquisition attempt-07 stopped after 15,455 of 28,590 selected
audio records were completed (54.06%). At the last metadata write, it had
processed 15,508 records, including 53 duration exclusions, and decoded
21,764,390,182 bytes. The media manifest and all 15,455 WAV files form a stable
snapshot, but `run-metadata.json` still says `IN_PROGRESS`. PID 1644 and its
parent PID 4668 were absent when checked at 17:39 JST. No exit code or log
establishes why the process ended, so the stop cause is **UNKNOWN**; this is not
a successful acquisition completion.

## Reverification of the stable snapshot

The manifest contains exactly 15,455 complete rows. Its SHA-256 matches the
run metadata: `d84a26161ab82ffbb6241d8c243cfccbffb23df3fd602596280343c233464b4f`.
The manifest and run-metadata file hashes are recorded in the companion
receipt. A read-only scan then rechecked every encoded file hash and fully read
every WAV's PCM samples. No resampling, downmixing, normalization, or other
transform was applied.

| Identity | Unique | Duplicate groups | Excess rows | Cross-class groups | Cross-uploader groups |
|---|---:|---:|---:|---:|---:|
| Encoded WAV SHA-256 | 15,449 | 6 | 6 | 2 | 1 |
| Exact decoded PCM | 15,448 | 7 | 7 | 2 | 1 |

As in the earlier 15,303-row audit, one exact-PCM group differs only in RIFF
container bytes. The additional 152 rows did not change the duplicate-group or
cross-class/cross-uploader counts. The complete-corpus validator remains
necessary because the remaining 13,082 selected records were not acquired.

A metadata-only group-coverage snapshot of the same pinned prefix found 23
classes with 16 / 595 / 2,792 rows (min / median / max), and 10 / 69 / 258
distinct uploaders per class. The top ten uploaders contribute 9,097 rows
(58.86%); the largest single uploader contributes 2,985 rows (19.31%). This
confirms that raw row count substantially overstates independent-source
coverage, particularly for the sparsest classes. This scan only read the
already hash-pinned manifest; it did not reopen audio or verify labels.

Audit artifact:
`D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-decoded-identity-20261203-attempt-03\audit.json`

SHA-256: `2b89f55ecb0191e024efd7c210e9b05c6b7cf63fc75d1251e26bcc438a6c98c3`.

Metadata-only group-coverage artifact:
`D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-group-coverage-20261203-attempt-01\audit.json`

SHA-256: `603b42097dddedef2406273ff8cf72f2069dcd789eeefb993b01f966192d6f1d`.

## Attempted safe continuation

The existing acquisition code was inspected. It validates that an incomplete
resume source is the exact deterministic prefix, rechecks each existing
file's SHA-256 and WAV shape, copies it to a new output directory, and refuses
to overwrite existing output. D: had 177.31 GiB free. A continuation was
started as attempt-08, preserving attempt-07.

The attempt failed before creating its output directory: the official
Zenodo-hosted ZIP range request returned HTTP 403 while Python was reading the
ZIP central directory. The exception was `HTTPError: 403 Forbidden`, wrapped
as `BadZipFile: File is not a zip file`. No attempt-08 media output was
created. No alternate endpoint, proxy, or access-control workaround was used.
The acquisition endpoint must become available before this source can be
completed; the failure does not invalidate the verified attempt-07 prefix.

## Data-quality disposition

Both independent blinded review sheets (453 label rows per reviewer) and both
duplicate-adjudication sheets (8 rows per reviewer) remain unanswered. The
source is not admitted for fitting. The exact decoded-identity result is a
useful integrity check, not evidence that the labels are correct or the task
supports the product goal. No model, GPU, sealed evaluation, or fit was used.

Machine receipt: `manifests/pretrained_reuse/bsd35kcs-stopped-prefix-audit-20261203.json`.
