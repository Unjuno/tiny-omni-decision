# BSD35k-CS attempt 07 prefix quality recheck — 2026-12-03 06:20 JST

This is a point-in-time, metadata-only snapshot of the active attempt-07
allowlisted training-data acquisition. The live `media-manifest.jsonl` remains
mutable; the size and SHA-256 below identify the exact bytes used for this
aggregate snapshot, and later acquisition updates will produce a different
manifest. The live acquisition was not stopped or modified. No additional
audio was decoded or listened to for this snapshot; the acquisition process
itself is fetching the allowlisted training payload.

## Frozen snapshot

- Process: PID 1644, original `acquire_bsd35kcs_licensed_audio.py` command,
  start time 2026-12-02 22:32:36 JST; observed alive during the check.
- Acquisition metadata: `IN_PROGRESS`, 7,997 completed examples, 15 duration
  exclusions, 8,012 processed, of 28,590 selected.
- Selected ID hash: `49fe387534754a61ece6713bedd4af9965c820de984fec6194231bcb97fd80cf`.
- Publisher archive MD5 pin: `d47968c99ad4e93a081f380b2d273acd`.
- Input manifest snapshot: 4,517,400 bytes; SHA-256
  `db55e83e8edd43f836440cee6c68723b7570098e1a4b5dfd78fbe985e054152a`.
  The file size and modification time were stable before and after aggregation
  and hashing.

## Coverage and concentration

| Measure | Snapshot |
|---|---:|
| Manifest rows / unique sound IDs | 7,997 / 7,997 |
| Classes | 23 |
| Unique uploaders | 583 |
| Share from the top 10 uploaders | 69.73% |
| Duplicate audio-hash groups | 5 |
| Duplicate groups crossing class labels | 2 |
| Minimum class support | 10 rows / 6 uploaders |

Compared with the earlier 7,397-row attempt-07 snapshot, this is 600 more
rows, while top-ten uploader concentration increased from 68.89% to 69.73%.
The smallest class improved by one row but still has only six uploaders. The
cross-class duplicate groups persist. These are reasons to keep the class and
uploader grouping gates strict; a larger row count alone does not establish
usable independent label support.

## Label gate and disposition

The separately staged blind review sheets were checked read-only: each has 453
rows and zero judgments or confidence ratings. This does not show that labels
are wrong; it means independent human review has not yet established their
quality. The source remains **NOT ADMITTED FOR FITTING**. Do not select models
or tune data policy from this acquisition prefix. The original independent
review package and restricted key are unchanged.

No model, GPU, validation/test label, or sealed-audit content was used. This
snapshot changes no source data, run, checkpoint, or prior report. It is not a
claim that acquisition has completed or that the dataset passes the quality
gate.
