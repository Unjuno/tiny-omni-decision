# sub-SEVIR validation transition diagnostic — 2026-12-01

## Scope and exposure

This post-hoc audit tests whether the saved Path A scores on the source-grouped
sub-SEVIR validation are explained by the persistence of the next-frame
lightning label. It joins the two already-saved, selected-checkpoint prediction
files to the frozen validation IDs and reads only the corresponding
`label_1d_class` values at each target frame and its immediately preceding
same-event frame. No features, model weights, inference, training, or GPU were
used.

**This validation has already been used for NLL checkpoint selection and is
exposed development data.** This report is a data/task validity diagnostic
only; it must not be used for another checkpoint choice, hyperparameter change,
or product-quality claim. The sealed audit was not opened.

## Frozen identity checks

- Validation: 2,184 samples, 423 source groups, 547 source events.
- Validation sample IDs, newline-terminated SHA-256:
  `9518de4db2249014392ba51eab36133b18e338d72b77d823853005d53bf63ba4`.
- Source-group split SHA-256:
  `2efe68a530b9a1a1ef3b6bf6aef4edd913f0f36af9f1d34cf898ac414b9092a7`.
- Zarr metadata SHA-256:
  `cdcef87021e848a08f661e7caa30abb7a31810d7326f7c9a286c468d0523101a`.
- Joint predictions SHA-256:
  `543fca252eda068f0355acec932441d673c3f90f746b7c856c2fac6a29de67e0`.
- Radar predictions SHA-256:
  `bff4cb76ebcbb1755bb74d0e291e680dc4ed1c151e3c30f191d7de28c6ad1158`.
- All saved prediction IDs, targets, event IDs, and `[no_lightning, lightning]`
  option orders matched the frozen split and selected source labels.

The conservative groups are metadata-derived proxies. NOAA storm IDs are
missing for part of the source, so these 423 groups do not prove complete
meteorological independence.

## Transition prevalence and fixed-model results

| Previous → target | Samples | Groups | Joint Accuracy | Radar Accuracy |
|---|---:|---:|---:|---:|
| 0 → 0 | 1,138 | 257 | 94.20% | 95.08% |
| 0 → 1 (onset) | 39 | 33 | 38.46% | 33.33% |
| 1 → 0 (cessation) | 34 | 28 | 58.82% | 58.82% |
| 1 → 1 | 973 | 188 | 91.06% | 90.54% |
| Changed targets (onset or cessation) | 73 | 58 | 47.95% | 45.21% |
| All targets | 2,184 | 423 | 91.25% | 91.39% |

The previous-label persistence rule scored **96.66%** overall. Its paired
source-group bootstrap difference versus the models was:

| Model − persistence | Overall Accuracy difference (95% CI) | Changed-target Accuracy | Changed-target difference vs persistence (95% CI) |
|---|---:|---:|---:|
| Joint | −5.40 pp `[−7.30, −3.60]` | 47.95% | +47.95 pp `[+41.93, +53.73]` |
| Radar | −5.27 pp `[−7.38, −3.41]` | 45.21% | +45.21 pp `[+36.67, +52.33]` |

Intervals use 2,000 paired percentile bootstrap draws of the 423 frozen source
groups (seed 17). The changed-target subset contains only 73 samples from 58
groups, including 39 onsets and 34 cessations, so its uncertainty is material.

## Interpretation

The high aggregate validation Accuracy is dominated by persistent labels: only
3.34% of validation targets change. Both learned readouts correctly identify
some rare changes, with 47.95% joint and 45.21% radar accuracy on changed rows,
but they make enough errors on persistent rows that their overall Accuracy is
below the trivial persistence rule. This is a concrete data/task issue, not
proof that the encoder or a recurrent architecture has reached a capability
limit.

The task therefore needs event-aware reporting (onset/cessation recall and
precision, transition detection, and calibration) alongside overall Accuracy.
Do not rebalance the loss or choose a new threshold based on this already-used
validation. Any such intervention needs a newly admitted, independently
grouped evaluation source or untouched cohort, with the event metric and
selection rule fixed before fitting. This result gives no basis for claiming a
95–98% general Decision model or for adding cross-attention/LSTM capacity.

## Reproduction

- Code: `scripts/pretrained_reuse/audit_subsevir_validation_persistence.py`.
- CPU regression tests: `tests/test_audit_subsevir_validation_persistence.py` (2 passed).
- Command used the preserved `zarr-reader-py311-v1` environment with Python
  3.11.9, NumPy 1.26.4, Zarr 2.18.7, numcodecs 0.15.1 and one Blosc thread:

```powershell
& C:\CodexArtifacts\pretrained-reuse-r2-active\zarr-reader-py311-v1\Scripts\python.exe -m scripts.pretrained_reuse.audit_subsevir_validation_persistence --zarr C:/CodexArtifacts/pretrained-reuse-r2-active/sub-sevir-train.zarr --split C:/CodexArtifacts/pretrained-reuse-r2-active/sevir-catalog-split-overlap-20261201-attempt-01/source-group-split-attempt-02.json --joint-predictions C:/CodexArtifacts/pretrained-reuse-r2-active/subsevir-patha-source-grouped-v1-attempt-01/joint/validation-predictions.jsonl --radar-predictions C:/CodexArtifacts/pretrained-reuse-r2-active/subsevir-patha-source-grouped-v1-attempt-01/radar/validation-predictions.jsonl --output C:/CodexArtifacts/pretrained-reuse-r2-active/subsevir-validation-persistence-audit-20261201-attempt-03/results.json --replicates 2000 --seed 17
```

- Saved result SHA-256:
  `c5f161b13dc53f681fa5dc4616db08fcfb2b7ea3367cc8406cc24aef183b3042`.
- CPU analysis took about eight seconds. No cloud cost, feature extraction,
  media decoding, model load, or training occurred.

See the [machine-readable receipt](../../manifests/pretrained_reuse/subsevir-validation-persistence-audit-20261201.json).
