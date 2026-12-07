# CREMA-D TRAIN mode-target difference gate — 2026-12-07

## Disposition

`BLOCKED_SOURCE_RESPONSE_DUPLICATES`. I attempted a TRAIN-only check of whether
the same clips have different crowd-vote distributions for voice-only,
face-only, and audio-visual presentation. The distance statistic was **not
computed** because a source integrity check found duplicate participant /
clip / query-mode keys in the pinned response file, including one pair with
different emotion codes. No row was silently removed, selected, or relabeled.

This is a data-quality finding, not a model result. It does not justify
modality-specific losses, branches, cross-attention, or a CREMA-D fit.

## Provenance and observed integrity issue

- Official source revision:
  `1658cd342dff90010aa843eaeebd53610a08b1dc`.
- Root Git tree SHA: `7b9c2b0c33f2fd9f8077d0d32b8616ec81422965`.
- `finishedResponses.csv` size: 22,128,564 bytes.
- Git blob SHA-1:
  `aa3f2d9cd65eeccd65c3ea643bed42e0d41c3d29`.
- Response bytes SHA-256:
  `5eab9668f6adc2666b0179ae80553a50a5172dbc9812e582cd0ffa7bc0dd237e`.
- Fixed TRAIN-only actor split: 64 actors / 5,235 clips; actor-ID SHA-256
  `afa23991930caa197bdf2470b90e850e87cc485a16b896440d1a1df9ce65d515`.
- Aggregation read 154,439 TRAIN response rows and skipped 65,249 non-TRAIN
  rows before accessing their response labels or participant identifiers.
- Duplicate audit: 2 repeated `(localid, clipName, queryType)` keys / 2 extra
  rows. One duplicate pair had the same emotion code; one had different
  emotion codes. Both pairs share the same session identifier and differ in
  the source `pos` field. No identifiers, labels, or row-level records were
  written to the receipt.
- Both duplicate pairs also contain values outside the CSV's named fields;
  their meaning was not interpreted.

The pinned publisher README describes `finishedResponses.csv` as having
repeated and practice responses removed, and the pinned processing script
expects that cleaned input. The TRAIN-only finding conflicts with that stated
data contract; it does not establish which record should be retained.

An additional read-only inspection of the same pinned publisher code does not
resolve the conflict. `processFinishedResponses.R` reads the purportedly clean
CSV and filters slow first responses; it does not reconcile duplicate
participant/clip/mode keys. `tabulateVotesV2.r` then groups ratings by clip and
query mode when computing vote summaries, without identifying a canonical row
for a repeated participant/query. The published processing path therefore
does not establish which conflicting rating should be used. No rows were
removed or reinterpreted in this project. See the [pinned response processor](https://github.com/CheyneyComputerScience/CREMA-D/blob/1658cd342dff90010aa843eaeebd53610a08b1dc/processFinishedResponses.R)
and [vote aggregation code](https://github.com/CheyneyComputerScience/CREMA-D/blob/1658cd342dff90010aa843eaeebd53610a08b1dc/tabulateVotesV2.r).

The raw CSV was held in memory only. The output contains aggregate counts and
hashes only:
`D:\CodexArtifacts\pretrained-reuse-r2-local\crema-d-train-mode-target-difference-20261207-attempt-01\result.json`
(SHA-256
`77fff5f515f345df7b33a35cbc73c9a8f4aa10d56cee33da93c977ff3ed4c1ca`).

## Why the planned statistic stopped

The planned estimate compares per-clip six-code vote distributions using an
unbiased squared L2 distance that corrects finite vote-count noise, then
aggregates at actor level. Its interpretation requires a defensible rating
unit. The duplicates make this uncertain, and one pair changes the target.
Until the source's repeated-response handling is reconciled, the distance
could double-count or mix inconsistent observations. The result receipt marks
`mode_target_difference: NOT_COMPUTED`.

The code and tests are
[`audit_crema_d_train_mode_target_difference.py`](../../scripts/audit_crema_d_train_mode_target_difference.py)
and
[`test_audit_crema_d_train_mode_target_difference.py`](../../tests/test_audit_crema_d_train_mode_target_difference.py).
They fail closed on duplicate keys and do not emit raw identifiers or labels.
Their SHA-256 values are in the machine-readable manifest.
The source used for cross-checking is the [pinned README](https://github.com/CheyneyComputerScience/CREMA-D/blob/1658cd342dff90010aa843eaeebd53610a08b1dc/docs/README.md)
and [pinned processing script](https://github.com/CheyneyComputerScience/CREMA-D/blob/1658cd342dff90010aa843eaeebd53610a08b1dc/processFinishedResponses.R).

## Remaining gates

Do not construct training targets or fit this source from the duplicate
records until the repeat-vote rule is verified against the publisher's
processing provenance. The source-native output label `N` is named “Neutral” by its README and
tabulator, while the paper describes the corresponding survey option as “No
Emotion”; the form-to-code semantic equivalence remains unresolved. Do not
relabel `N` or conflate it with actor-intended `NEU`. The ODbL/DbCL
implications for distributing model weights remain under review.
The 64 TRAIN actors are not independent test groups, and no held-out labels,
media, model, GPU, or sealed audit were accessed. No training or source-license
agreement was initiated.
