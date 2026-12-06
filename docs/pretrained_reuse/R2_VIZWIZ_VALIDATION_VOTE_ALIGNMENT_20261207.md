# VizWiz train-derived development crowd-vote alignment — 2026-12-07

## Purpose and disposition

This one-shot CPU audit asks whether the fixed Path A paired-input model's
errors on its existing development split track disagreement among the ten
crowd answers. It reads only a development partition derived from the
publisher's TRAIN annotations and the already-saved prediction file. It does
not read publisher validation/test labels, images, model weights, or the
project sealed audit. It performs no model inference, fitting, calibration,
checkpoint selection, or row filtering.

The result is a post-hoc, selection-exposed data diagnostic, not an independent
quality estimate. Keep the fixed model, split, and predictions unchanged.

## Data alignment and provenance

- 5,131 frozen development rows, 1,169 normalized-question groups.
- The development split is constructed from publisher TRAIN records only; the
  frozen manifest states that every publisher TRAIN record was assigned
  exactly once and that publisher validation/test labels were not loaded.
- Every saved prediction was aligned by row index, target, fixed option order,
  and recomputed normalized-question-group SHA-256. Input hashes were checked
  before analysis.
- Internal split SHA-256:
  `bccc5c4c92d322b6d4ee1bf56429a779e2b563b4a115979c913eb500049e414e`.
- Prediction SHA-256:
  `392f94f9d041cbecc029a0c2a745e81197ca635440d5531f006ad9d21a493a7f`.
- Split manifest SHA-256:
  `86d065c347e0d1db4f6c093f118d90205c41a05806b192e1a7ff5fc6b8a7964f`.
- Aggregate receipt:
  `D:\CodexArtifacts\pretrained-reuse-r2-local\vizwiz-validation-vote-alignment-20261207-attempt-03\result.json`
  (SHA-256
  `fdc7682d0157419adaf609ab563abae2960ec3888706e24963accdc9edd2193d`).
- Implementation: [`audit_vizwiz_validation_vote_alignment.py`](../../scripts/audit_vizwiz_validation_vote_alignment.py).
- Implementation SHA-256: `c2d0f358d01674ca9d3bcfc65ba601196ff090aa466d6c724a9969caaa42ab7a`.

## Observed vote support and model behavior

For each row, “support” is the number of the ten annotators whose response
agrees with the publisher's binary answerability target. The vote fraction is
only a crowd-consistency signal; it is not an adjudicated probability that an
image is answerable.

| Crowd support for publisher label | Rows | Distinct question groups in stratum | Path A accuracy vs publisher label |
|---|---:|---:|---:|
| 0–4 of 10 | 6 | 6 | 33.33% |
| 5 of 10 (tie) | 244 | 147 | 44.67% |
| 6–7 of 10 | 1,009 | 407 | 59.37% |
| 8–10 of 10 | 3,872 | 880 | 87.47% |

Question groups can occur in more than one support stratum, so the group counts
are not additive. The lowest-support stratum is too small for a stable quality
estimate. Errors rise as vote support weakens, but even the strong-support
stratum is below the product aspiration. Therefore, label ambiguity is a
contributor worth tracking, but it does not by itself explain the model's
errors.

| Publisher label | Rows / question groups | Crowd majority support / tie / conflict | Accuracy | NLL | Brier | Mean predicted P(answerable) | Mean crowd answerable vote fraction |
|---|---:|---:|---:|---:|---:|---:|---:|
| Answerable | 3,748 / 848 | 3,648 / 100 / 0 | 92.48% | 0.2405 | 0.1296 | 0.8118 | 0.9089 |
| Unanswerable | 1,383 / 508 | 1,233 / 144 / 6 | 45.63% | 0.9608 | 0.6916 | 0.5374 | 0.2497 |

Brier uses the repository's binary multiclass convention (sum of squared
errors over both options). The unanswerable-label rows show a large difference
between the model's mean probability and the ten-vote fraction. However, this
is still a post-hoc comparison on the same development set used for checkpoint
selection, and crowd votes do not constitute independent adjudication. Do not
interpret it as a new calibration result or as permission to relabel examples.

## Interpretation and next data action

The votes show that the target is not uniformly clean: ties and weaker support
are associated with lower accuracy. Yet 1,233 of 1,383 unanswerable-label rows
have a strict crowd majority supporting that label, while model accuracy on
that class is 45.63%. This makes it unsafe to attribute the failure solely to
bad labels. The unresolved data question is whether the image itself provides
enough visual evidence on the difficult examples; the existing blinded
observability-review packet remains uncompleted and its key remains sealed.

Do not reuse this exposed split to compare architectures, tune thresholds,
change sampling, or select a model. Preserve the existing Path A artifact. A
future quality claim needs fresh source groups and independently adjudicated
labels, or a separately frozen train-only study whose narrower inference is
stated in advance. This report does not admit a new source or close the R2
multimodal gate.

## Reproduction and checks

```powershell
python -m scripts.audit_vizwiz_validation_vote_alignment `
  --validation D:\CodexArtifacts\pretrained-reuse-r2-local\vizwiz-splits-20261129-attempt-01\validation.jsonl `
  --predictions D:\CodexArtifacts\pretrained-reuse-r2-local\vizwiz-path-a-readout-20261129-attempt-03\paired-validation-predictions.jsonl `
  --manifest D:\CodexArtifacts\pretrained-reuse-r2-local\vizwiz-splits-20261129-attempt-01\manifest.json `
  --output D:\CodexArtifacts\pretrained-reuse-r2-local\vizwiz-validation-vote-alignment-20261207-attempt-03\result.json
```

The script fails closed unless all three frozen-input hashes, source manifest
provenance, row order, target, option order, question-group hashes, vote counts,
and probabilities match their expected contracts. Focused tests:
`python -m pytest -q tests/test_audit_vizwiz_validation_vote_alignment.py` — 4
passed. Focused Ruff check passed. No GPU, media pixels, publisher
validation/test labels, or sealed-audit data were accessed.
