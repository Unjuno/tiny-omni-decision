# CREMA-D repeated-item rule follow-up — 2026-12-07

## Finding

The original CREMA-D study describes a principled repeated-item protocol:
participants saw three duplicate clips per modality as consistency checks, and
the **first** rating was used for the dataset while later repeats were used to
measure consistency. This narrows the prior data-quality uncertainty and
provides a candidate canonical-response rule. It does not yet explain why
the publisher's file described as repeat-cleaned contains two duplicate
`(participant, clip, mode)` keys in the TRAIN-only audit.

## Provenance

- Dataset source revision remains
  `CheyneyComputerScience/CREMA-D@1658cd342dff90010aa843eaeebd53610a08b1dc`.
- The [original study](https://pmc.ncbi.nlm.nih.gov/articles/PMC4313618/)
  says each rater received 30 unique items per mode plus three repeated items;
  repeats were interspersed, the first rating was used, and the second was
  used to check consistency.
- The pinned [dataset README](https://github.com/CheyneyComputerScience/CREMA-D/blob/1658cd342dff90010aa843eaeebd53610a08b1dc/README.md)
  describes `finishedResponses.csv` as having repeats removed and identifies
  `pos` as the original log-file order.
- The pinned [`processFinishedResponses.R`](https://github.com/CheyneyComputerScience/CREMA-D/blob/1658cd342dff90010aa843eaeebd53610a08b1dc/processFinishedResponses.R)
  states that it filters repeated questions. Its inspected implementation
  builds a key from `sessionNums`, `queryType`, and `questNum`, then filters
  slow first clicks; it does not canonicalize repeated
  `(localid, clipName, queryType)` items.

## What can and cannot be concluded

The previous TRAIN-only audit found two extra rows on two repeated
`(localid, clipName, queryType)` keys. Both pairs shared a session identifier
and differed in `pos`; one pair has the same emotion code and one has different
emotion codes. That pattern is compatible with the paper's deliberate
consistency repeats. It is not proof that these are exactly the intended
repeat trials: the paper, README, and processor do not map these two rows to
their presentation slots.

Therefore, do **not** update training targets by dropping a row based only on
sorted `pos`, and do not interpret the conflicting response as noise to
remove. The next safe data audit is TRAIN-only and should verify, for each
duplicate pair, the source session/question ordering and the corresponding
initial-click/timing event. If this confirms which row is the first
presentation, retain that first rating for the modality vote target and use
the later row only for a separately reported repeat-consistency statistic.
If the linkage cannot be established from source fields, keep the source
blocked rather than inventing a rule.

## Scope and outcome

- This is a source-protocol clarification, not a model result or data-cleaning
  action.
- No TRAIN rows were modified, excluded, or relabeled in this follow-up.
- No non-TRAIN labels, publisher validation/test, media, checkpoint, model,
  GPU, or sealed audit were accessed.
- CREMA-D remains inadmissible for fitting and for modality-specific loss
  comparisons until the exact duplicate rows' first-versus-repeat provenance
  is resolved. Actor-group and license limits remain unchanged.
