# BSD35k-CS live acquisition metadata recheck — 2026-12-03 15:54 JST

This is a read-only check of the currently running allowlisted audio
acquisition (PID 1644). It did not stop/restart or otherwise touch the process.

## Snapshot

- Acquisition: `bsd35kcs-audio-allowlisted-train-20261202-attempt-07`
- Processed selections: 14,548 / 28,590
- Completed media rows: 14,502 / 28,590 (50.72%)
- Duration exclusions: 46
- Manifest and run metadata formed a consistent snapshot.
- New media hash verification: not run.
- Human label verification: not done; data is not admitted for fitting.

Relative to the 15:25 JST integrity audit, the manifest now contains 280 more
completed media rows. The previously verified 14,222-file prefix remains the
largest media-integrity verified prefix; the additional rows must not be
assumed valid until hashed. The 15:52:36 and 15:53:57 JST metadata snapshots
were identical, so no progress was observed over that 81-second interval.
The earlier 15:25–15:52 interval averaged about 10.3 additional completed
rows/minute; this short and variable observation is not a reliable completion
forecast.

Group-coverage metadata reports 23 classes, 1,134 unique uploaders, a minimum
of 10 uploaders in a class, six declared duplicate groups (two cross-class,
one cross-uploader), and 58.59% of current rows from the top ten uploaders.
These are coverage descriptors only; they do not verify labels or class
meaning.

## Handling

No audio payload, model, GPU, sealed evaluation, or unapproved source was
opened. This snapshot does not alter the existing frozen review sample or
sanitized reviewer packages. The corpus remains `NOT_ADMITTED_FOR_FIT` pending
complete acquisition, full media-integrity verification, human label review,
duplicate adjudication, and group-safe split construction.
