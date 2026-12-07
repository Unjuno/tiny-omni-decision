# CREMA-D TRAIN repeated-response reconciliation — 2026-12-07

## Finding

The earlier integrity gate found two duplicate `(participant, clip, mode)`
keys in the publisher-described repeat-cleaned response table. A follow-up
compared those keys against the pinned repeat-inclusive source table, using
only the fixed TRAIN actor groups. Both keys occur at least twice in the
repeat-inclusive file; all four rows retained by the clean table match source
positions and response codes there. For both keys, the clean table includes
the first source position. One key also has a later repeated response with a
different code.

This identifies a plausible source for the duplicate rows, but the cleaned
file still conflicts with the publisher's description that repeated responses
were removed. It does not establish the exact cleaning rule or authorize
silently dropping rows. The mode-target statistic remains uncomputed and
CREMA-D remains blocked for fitting.

## Fixed source and split

- Repository revision: `1658cd342dff90010aa843eaeebd53610a08b1dc`.
- Root tree SHA: `7b9c2b0c33f2fd9f8077d0d32b8616ec81422965`.
- TRAIN actor groups: 64; actor-ID SHA-256:
  `afa23991930caa197bdf2470b90e850e87cc485a16b896440d1a1df9ce65d515`.
- Clean file: 22,128,564 bytes, Git blob SHA-1
  `aa3f2d9cd65eeccd65c3ea643bed42e0d41c3d29`.
- Repeat-inclusive file: 25,828,543 bytes, Git blob SHA-1
  `6394e9762fc86f481b66378f54b7f158f55011b4`; SHA-256
  `3295d229a11db5addb3e222f1a3b885cc87b28deaf1e2950daeb42f86f6b952e`.

The clean table yielded 154,439 TRAIN rows and skipped 65,249 non-TRAIN rows
before reading participant or response fields. The repeat-inclusive table
yielded 170,011 actor-identifiable TRAIN rows, skipped 71,646 non-TRAIN rows,
and skipped 14,640 rows with no recognizable clip/actor identity before
reading participant or response fields. The latter rows could not be assigned
to the predeclared actor split and are excluded from this comparison.

Aggregate duplicate reconciliation: 2 keys; 4 clean-table rows; 5 matching
repeat-inclusive rows; both pairs share one session and have distinct source
positions; both first-position responses occur in the clean table; one later
repeat has a different response code. No IDs, labels, or row-level records are
included in the saved receipt.

## Method and limits

Both CSV payloads were fetched from the pinned Git revision and checked against
the Git tree blob IDs before parsing. Only rows assigned to the fixed TRAIN
actor set were considered. Rows without a recognizable clip actor and rows
from other splits were skipped before participant or label columns were read.
No response was selected or removed; no validation/evaluation labels, media,
model, GPU, or sealed audit were accessed. No fitting occurred.

The publisher README describes `finishedResponses.csv` as having repeated and
practice responses removed, while its processing script expects that cleaned
file. The source paper describes repeated presentations and a first-response
rule. These observations motivate a provenance question, but the table-level
match alone does not show that the publisher intended the retained first row
to override all duplicate records in this release.

Sources: [pinned publisher README](https://github.com/CheyneyComputerScience/CREMA-D/blob/1658cd342dff90010aa843eaeebd53610a08b1dc/docs/README.md),
[pinned processing script](https://github.com/CheyneyComputerScience/CREMA-D/blob/1658cd342dff90010aa843eaeebd53610a08b1dc/processFinishedResponses.R),
and [original CREMA-D paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC4313618/).

Local aggregate receipt:
`D:\CodexArtifacts\pretrained-reuse-r2-local\crema-d-repeat-response-reconciliation-20261207-attempt-01\result.json`
(SHA-256 `255522e3c9bbf760c351a56dd185276561c66a8640618d51788d6ff0a17e718c`).

The audit and tests are
[`reconcile_crema_d_train_repeat_responses.py`](../../scripts/reconcile_crema_d_train_repeat_responses.py)
and
[`test_reconcile_crema_d_train_repeat_responses.py`](../../tests/test_reconcile_crema_d_train_repeat_responses.py).
Their hashes are recorded in the
[manifest](../../manifests/pretrained_reuse/crema-d-train-repeat-response-reconciliation-20261207.json).

## Next gate

Before computing mode-target distances or fitting, establish from publisher
provenance whether the duplicate records are repeated presentations, an export
artifact, or another data issue, and what exact response rule produced the
clean table. Preserve the original bytes and this receipt. Do not use these
results to claim multimodal fusion quality.
