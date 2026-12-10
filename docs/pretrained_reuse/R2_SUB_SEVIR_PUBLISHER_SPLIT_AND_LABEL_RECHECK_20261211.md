# Sub-SEVIR publisher split and TRAIN label recheck — 2026-12-11

## Scope and result

This recheck moves the candidate from a random internal split to the
publisher-provided partition. The internal split saved on 2026-12-10 is not
used for fitting or model selection: all eight 7,500-row TRAIN Zarr chunks
contain rows assigned to that internal split's pseudo-sealed partition, so
there are zero physical feature chunks that can be read while excluding those
rows. No feature values from that partition were read. After abandoning that
internal split, the source-label integrity audit read publisher TRAIN labels
for all 60,000 rows, including its 9,372 pseudo-sealed frame rows. Those labels
were used only for whole-source label consistency checks, not model fitting,
selection, or evaluation; that internal partition is no longer considered
sealed.

The publisher's separate train and validation partitions have zero overlapping
candidate source groups under the stated metadata rule. The full publisher
TRAIN labels are exactly internally consistent. This supports progressing to a
small, frozen-feature Decision experiment using publisher TRAIN and the
publisher validation partition for development selection. It does **not** give
a blind test result: the received archive has no test partition.

## Publisher split metadata only

The outer archive was reverified against SHA-256
`3c8f89da9f28485dfa0b47f6f3394abe92cbf9be02f5c7bb6ca2deb2d6d05856` before
extracting the nested validation archive. The nested archive is 270,860,595
bytes with SHA-256
`55fd330d58f13eefbdc6c14113faa2746691c4597219138931d6aef177fe53fe`.
Initially, only `.zmetadata`, `.zgroup`, and the `id` and `n_samples`
coordinate metadata/chunks were extracted. Validation feature chunks were not
extracted or read.

| Publisher partition | Events | Frame rows | Notes |
| --- | ---: | ---: | --- |
| TRAIN | 5,000 | 60,000 | Every event has 12 rows |
| Validation | 1,000 | 11,527 | 913 events have 12 rows; 87 are incomplete |

The 87 incomplete validation sequences must not be silently discarded. A
sequence task must either support variable-length/masked inputs or be
predeclared as applying only to complete 12-frame sequences while reporting
all excluded events and a separate coverage result.

Train and validation event IDs were joined to the pinned catalog, then grouped
by shared NOAA episode and by source event windows overlapping within four
hours with zero spatial bounding-box gap. This produced 2,911 candidate
connected groups and **zero groups spanning publisher TRAIN and validation**.
This is a metadata leakage check, not proof that every physical storm is
independent. Four validation events have duplicate sample-time coordinates.
The earlier TRAIN metadata anomaly count remains 51 duplicate-time events and
60 events with non-five-minute row steps.

Receipts are outside Git at
`C:\CodexArtifacts\pretrained-reuse-r2\subsevir-publisher-validation-20261211-attempt-01`.
The metadata-only publisher split audit SHA-256 is
`5fa64b52aaffe16502b9c4df2958b5e73ab55d5b1d90f66e9350e2560e73574c`.
The ordered coordinate hashes are recorded in that JSON receipt.

## Publisher TRAIN target integrity

Only publisher TRAIN labels and coordinates were read for this section;
feature arrays were not. Across 60,000 frame rows:

- `label_1d_class` values are binary, with 29,756 negative and 30,244 positive
  frames.
- `label_2d_class` is binary. Deriving a frame target as “any positive spatial
  class pixel” matched `label_1d_class` on all 60,000 rows (zero mismatches).
- Positive spatial pixels occupy 0.914% of the mask area.
- At event level, 2,088 events have zero positive frames, 2,147 have all 12
  frames positive, and 765 have mixed frame labels. The event-level
  any-positive baseline is therefore 58.24% before model use.

This is an internal source-label consistency check, not human adjudication or
proof of physical lightning truth. The receipt `train-label-integrity.json`
has SHA-256
`262c6f856a9f52ca5e895f6b8ffdebfbdf445bb94f0846df2bf3158c8b111b8e` and
includes raw label and timestamp hashes.

## Publisher validation label-only follow-up

After the metadata source-group gate passed, the two validation label arrays
were extracted into a labels-only view. Validation feature chunks were not
extracted or read, and no model or predictions were loaded. Across all 11,527
available frame rows, the publisher's binary label and the `label_2d_class`
“any positive pixel” derivation agree exactly (zero mismatches). The label
counts are 5,092 negative and 6,435 positive frames. The view retains all
1,000 events: 87 have fewer than 12 frames, and four have duplicate timestamp
coordinates. These source defects remain visible in the validation cohort; no
events were dropped. The validation-label receipt SHA-256 is
`daeaea2a168daf8e060073b434a86f6b5a405d03ebb7b0621f4620a98d5acb5c`.

This quality check has now exposed validation labels to development and
selection. They are not a blind or sealed evaluation set.

## Candidate task and next gate

The most direct first Decision task is frame-level, same-time lightning
detection: four aligned predictor channels (`vis`, `ir069`, `ir107`, `vil`) to
the publisher binary frame label. Split by event/source group, report
per-channel-family controls (satellite-only, radar-only, combined), and cluster
uncertainty by event. This tests whether each input family contributes rather
than claiming that simple concatenation is multimodal reasoning. A future
forecasting task must use past-only frames and a future label; it requires a
separate preregistered target.

Before feature extraction or fitting, freeze the exact pretrained encoder,
license/revision, input-channel rendering, resize/normalization and comparison
conditions. Validation labels are already inspected for source integrity;
validation features remain unopened. Retain all 1,000 events and report
incomplete-sequence coverage. No test/sealed evaluation is possible with the
currently received archive. No model fitting or GPU work has occurred.
