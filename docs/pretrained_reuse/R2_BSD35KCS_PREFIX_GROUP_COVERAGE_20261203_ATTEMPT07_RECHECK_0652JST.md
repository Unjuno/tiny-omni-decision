# BSD35k-CS attempt 07 prefix quality recheck — 2026-12-03 06:52 JST

This point-in-time audit reads only the active attempt-07 metadata and media
manifest. A fail-closed reader verified that both files formed a stable
snapshot. It did not decode, listen to, or hash the acquired audio files. PID
1644 was confirmed alive immediately before the snapshot; the acquisition was
not stopped or modified.

## Frozen prefix snapshot

- Process: PID 1644, `acquire_bsd35kcs_licensed_audio.py`, started
  2026-12-02 22:32:36 JST.
- Acquisition status: `IN_PROGRESS`; 8,509 completed media rows, 15 duration
  exclusions, and 8,524 processed of 28,590 selected (29.76%).
- Last processed sound ID: `810787`.
- Selected ID SHA-256:
  `49fe387534754a61ece6713bedd4af9965c820de984fec6194231bcb97fd80cf`.
- Publisher archive MD5 pin: `d47968c99ad4e93a081f380b2d273acd`.
- Run-metadata SHA-256:
  `526f0f25fff8e2f7f9e3958afc6532a261012d914f5c48d90e2f96a16ff4c718`.
- Manifest SHA-256:
  `a6de71d9bb8774c3cc8739ec18899392e41292ce01349b943f0bf11141fdf32e`.

## Group coverage and integrity signals

| Measure | Prefix snapshot |
|---|---:|
| Unique manifest rows / sound IDs | 8,509 / 8,509 |
| Classes | 23 |
| Per-class rows, min / median / max | 10 / 333 / 1,816 |
| Unique uploaders | 616 |
| Per-class uploader support, min / median / max | 6 / 37 / 129 |
| Top-ten uploader share | 5,899 / 8,509 (69.3266%) |
| Largest uploader | 2,930 rows |
| Declared exact-audio duplicate groups / excess rows | 5 / 5 |
| Duplicate groups crossing class / uploader | 2 / 1 |

Relative to the 7,997-row snapshot at 06:20 JST, the prefix has 512 more
rows and 33 more uploaders. The minimum class support remains 10 rows from
six uploaders, and all five duplicate groups, including two cross-class groups,
remain present. These prefix statistics are acquisition-order dependent and
must not be treated as the final corpus distribution or as independent label
validation.

## Human label gate and disposition

The four existing blind review CSVs were checked without exposing IDs, filenames,
source labels, or audio content. The two main review sheets still contain 453
rows each with zero judgments and confidence entries. The two duplicate
adjudication sheets contain eight rows each with zero judgments and confidence
entries. Their file hashes match the prior frozen blank-sheet receipt; no
review was completed.

BSD35k-CS remains **NOT ADMITTED FOR FITTING**. Full acquisition, completed-file
hash/decode validation, final media-identity grouping, cross-class duplicate
adjudication, independent human-label review, and task/shortcut baselines remain
open. This audit does not read validation, test, or sealed-audit material and
uses no model or GPU.
