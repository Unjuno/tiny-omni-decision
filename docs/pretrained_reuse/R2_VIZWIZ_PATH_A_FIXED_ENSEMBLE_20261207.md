# VizWiz Path A fixed ensemble diagnostic — 2026-12-07

## Scope and protocol

Performed a CPU-only, posthoc arithmetic mean of the saved probability vectors
from the existing `text_only`, `image_only`, and `paired` Path A conditions.
Weights were fixed in advance at 1/3 each. No model was loaded, no inference or
training occurred, and no weights, thresholds, examples, targets, or options
were tuned. The script verifies identical row order, group IDs, targets, option
order, valid probabilities, and matching image hashes between image-only and
paired predictions.

This is the same 5,131-row internal validation previously used for checkpoint
selection. It is exposed development data, not an independent evaluation or
sealed audit. All three readouts used the same binary answerability target;
this experiment does not test modality-specific losses, new branches, or
cross-attention fusion.

## Results

Row-weighted metrics on `[unanswerable, answerable]` options:

| Condition | Accuracy | NLL | Brier | ECE-15 | Unanswerable accuracy |
|---|---:|---:|---:|---:|---:|
| Text only | 73.07% | 0.5611 | 0.3777 | 0.0216 | 0.07% |
| Image only | 78.66% | 0.4589 | 0.2969 | 0.0102 | 44.11% |
| Paired | 79.85% | 0.4347 | 0.2811 | 0.0079 | 45.63% |
| Fixed equal-probability mean | 78.85% | 0.4573 | 0.2944 | 0.0398 | 30.66% |

The fixed ensemble is worse than paired alone on all four row-weighted metrics.
Paired minus ensemble comparison used 1,000 question-group bootstrap
resamples, seed 17. For ensemble-minus-paired, the 95% interval was
`[-1.854, -0.149]` percentage points for Accuracy and `[0.0148, 0.0292]` for
NLL (positive means worse). This posthoc interval is diagnostic only and does
not account for model/checkpoint selection on the same validation set.

Question-group-macro Accuracy/NLL were 0.6728/0.6171 (text only),
0.7307/0.5484 (image only), 0.7527/0.5180 (paired), and 0.7403/0.5267
(fixed mean). The ensemble therefore also trails paired under these macro
summaries.

## Artifacts and reproduction

- Script: `scripts/analyze_vizwiz_path_a_fixed_ensemble.py`.
- Tests: `tests/test_analyze_vizwiz_path_a_fixed_ensemble.py`.
- The posthoc reader and metric functions use NumPy only; CI does not need the
  model-training PyTorch dependency to collect or run these tests.
- Input prediction SHA-256 values and result hash are recorded in
  [`vizwiz-fixed-ensemble-20261207.json`](../../manifests/pretrained_reuse/vizwiz-fixed-ensemble-20261207.json).
- Local result: `D:\CodexArtifacts\pretrained-reuse-r2-local\vizwiz-fixed-ensemble-20261207-attempt-01\result.json`.
- Local result SHA-256:
  `dbc6cb18cb3f628be31cd5fee631422fefa839ad24c7c2cedb6044ad515705d`.

Reproduce with the repository `src` directory on `PYTHONPATH`, passing the
original prediction directory and a new, nonexistent output path. The analysis
script refuses to overwrite output. Do not use these results to tune ensemble
weights or promote a model.

## Interpretation

This particular equal-weight probability ensemble does not improve the
strongest existing paired condition. It is not evidence against all ensembles
or modality-specific objectives; those hypotheses were not tested. The low
unanswerable accuracy and the underlying label/data quality limitations remain
open. No new source was admitted, no labels were changed, and no new training
was started.
