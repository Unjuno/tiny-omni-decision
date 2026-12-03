# BSD35k-CS uploader-group support check — 2026-12-03

This is a metadata-only diagnostic over a hash-consistent live prefix, not a
train/validation split or an admission decision. At 2026-12-03T03:16:26Z,
12,222 rows (12,244 processed including 22 duration exclusions) were complete
out of 28,590 selected examples. There were 944 uploader IDs and 23 class IDs.
The paired run-metadata SHA-256 is
`adff99b1d72eed0400c86c46034f9ecc200ecdaeebf019e4584254a57bdf2f5b`; the
manifest SHA-256 is
`04b308fac8f3c1d6f8d011b46a5cc064a681022a4752452b1c27d7cfc3f36590`.

## Sparse class support

| Class ID | Rows | Uploader IDs |
|---|---:|---:|
| `is-k` | 11 | 8 |
| `is-w` | 14 | 8 |
| `sp-p` | 14 | 10 |
| `sp-c` | 17 | 12 |

These four classes have fewer than 20 rows in the live prefix. A group-held-out
evaluation cannot support stable per-class estimates for them without a much
larger number of genuinely independent source groups. More rows from the same
uploaders would not fix that limitation.

## Concentration within larger classes

The largest uploader contributes 1,076 of 1,881 `ss-n` rows; the top three
contribute 1,231. For `fx-o`, the largest uploader contributes 896 of 2,298
rows and the top three contribute 1,563. For `fx-m`, those counts are 535 of
902 and 650. Thus total row counts overstate the apparent breadth of evidence
for some labels.

Uploader ID is only an available grouping proxy. It does not prove distinct
recordings, creators, physical sound sources, or independent collection
conditions. This diagnostic does not construct a split, infer missing source
identity, open audio, validate labels, or access evaluation data. The complete
machine receipt is outside Git at
`D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-uploader-group-support-20261203-attempt-01\audit.json`
(SHA-256 `8de4d827b851bba6d283064a115e982f4b848370a79b9f6ff8e24e133f3e7daf`).

## Disposition

BSD35k-CS remains **NOT ADMITTED FOR FITTING**. Acquisition is still active;
media hashes for the complete final corpus, true source-identity closure,
duplicate adjudication, and independent human label review remain required.
The sample counts do not demonstrate Decision accuracy or generalize to
multimodal quality.
