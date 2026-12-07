# CREMA-D first-response source recheck — 2026-12-08

## Purpose

The prior TRAIN-only target audit applied the original paper's rule that the
first presentation contributes to the vote target. This recheck asks whether
the two duplicate `(rater, clip, mode)` keys remaining in the publisher's
repeat-cleaned file are consistent with the earliest response in the pinned
repeat-inclusive file. It is a data-provenance check for the existing
mode-target diagnostic, not a new model experiment.

## Method and scope

- Pinned CREMA-D revision:
  `1658cd342dff90010aa843eaeebd53610a08b1dc`;
  tree `7b9c2b0c33f2fd9f8077d0d32b8616ec81422965`.
- Downloaded and Git-blob/SHA-256 verified `finishedResponses.csv` and
  `finishedResponsesWithRepeatWithPractice.csv`.
- Actor grouping and the predeclared TRAIN split were applied before reading
  participant or response fields. The CSV payloads necessarily include all
  rows; non-TRAIN response and participant fields were not used in the
  analysis or emitted.
- For duplicate TRAIN keys, required one session, unique integer `pos` values,
  exact containment of clean rows in the repeat-inclusive source, and equality
  between the earliest clean row and earliest repeat-inclusive row. Any failed
  condition stops the audit.
- The first response was then used in memory for the same per-clip,
  six-code vote-target distance diagnostic. No row was changed on disk.
- No media, model weights, validation/evaluation response labels, sealed audit,
  GPU, or training run was accessed.

## Findings

Both residual duplicate keys in the clean TRAIN table match the earliest
source-position response in the pinned repeat-inclusive file. One duplicate
pair has different emotion codes; the later row is not counted as an
independent vote. This cross-file match is consistent with the published
first-presentation rule. It does not identify the questionnaire assignment
slot for these specific pairs, so it is not proof of why the publisher's
repeat-cleaned table retains them.

The first-response target audit covers 5,235 clips from 64 TRAIN actors and
154,437 votes after excluding two later repeated rows. Each clip has 6–12
ratings per mode (median 10). The actor-macro unbiased squared-L2 distances
between mode-specific human vote distributions are:

| Mode pair | Mean distance | Actor-cluster bootstrap 95% interval | Clips |
|---|---:|---:|---:|
| Voice-only / face-only | 0.27715 | [0.25894, 0.29606] | 5,235 |
| Voice-only / audio-visual | 0.21328 | [0.19854, 0.22857] | 5,235 |
| Face-only / audio-visual | 0.05738 | [0.05204, 0.06279] | 5,235 |

Intervals use 10,000 actor-cluster draws, seed 17, over 64 exposed TRAIN
actors. They are descriptive uncertainty for this corpus, not held-out model
quality intervals. These values corroborate the earlier 1,000-draw result.

## Implication for multi-output Decision models

The data support a narrow premise: the same acted clip can receive different
human perceived-emotion target distributions when presented as voice, face,
or audiovisual input. This makes mode-conditioned supervision a reasonable
future experiment if licensing and task gates clear. It does not show that
separate model heads or losses improve quality.

For the proposed architecture, the evidence favors retaining the existing
shared-latent, separate-head implementation as the smallest testable baseline.
The already measured RoboCasa comparison gave higher Accuracy and lower
macro-NLL with a second loss, but its 15-scene validation interval crossed
zero and ECE worsened. The architecture is therefore promising but not
promoted. A late ensemble is appropriate only when its branches estimate the
same target; the three CREMA-D mode distributions are not interchangeable
targets, so averaging them is not justified by this audit. Cross-output
feedback and a general speech/drawing/action/prediction tree need a dataset
with those aligned targets and independent source groups.

CREMA-D remains unadmitted for fitting. It is one subjective acted-emotion
task, has only nine actor groups in the current validation split, unresolved
`N` wording, and unresolved ODbL/DbCL implications for distributing trained
weights. Do not treat this result as evidence for the broad multimodal product
or claim quality gains.

## Reproduction artifacts

- Audit script: `scripts/audit_crema_d_first_response_mode_targets.py`.
- Audit script SHA-256: `8b245f0319e842e9ee3e868e5d0b6b6906e8b908b350ed25aa713f48ddc9b02b`.
- Focused tests: `tests/test_audit_crema_d_first_response_mode_targets.py`.
- External aggregate receipt:
  `D:\CodexArtifacts\pretrained-reuse-world-representation\crema-d-first-response-targets-20261208-attempt-01\result.json`.
- Receipt SHA-256:
  `7a6d9cf8dc50a855d5e3c84a0f3074e97c76a7375bd96aa98b2f2f836e904e37`.
- Source base commit: `a57b8976ab87bc63a10ade19561a70f7a637a6d9`.
- Command: `python -m scripts.audit_crema_d_first_response_mode_targets --output <new-empty-output-path>`.
- CPU-only focused tests: 5 passed; targeted Ruff check passed.\n