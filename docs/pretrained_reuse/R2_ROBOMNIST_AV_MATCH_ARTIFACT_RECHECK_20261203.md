# RoboMNIST AV-match saved-result recheck — 2026-12-03

## What was checked

No model was trained or refit. The saved 2,000-row validation predictions were
matched row-by-row to the frozen manifest: example order, target option, pair
unit, and source audio/video group all matched. The 500 pair units pass the
manifest's grouping checks. Hashes for the manifest, feature-run metadata,
train-only readout, evaluation config, and prediction JSONL match the saved
evaluation metadata. `run.json` and `result.json` are byte-identical.

Recomputing Accuracy, NLL, Brier, ECE-15, mean confidence, and both paired
bootstrap comparisons from the saved probabilities reproduces the recorded
values exactly at the stored precision. See the machine receipt for hashes and
the recomputed values.

## Data and model interpretation

This readout used 1,780 frozen feature groups and a seed-17 train-only fit;
validation was not used for training, checkpoint selection, or calibration.
Joint AV accuracy is 53.35% versus 50.00% for each unimodal control, with a
paired 95% interval of +1.30 to +5.50 percentage points. However, the joint
readout memorized the training rows (100% train accuracy, NLL 0.0021) and
generalized weakly to the development validation (53.35% accuracy, NLL 1.2494,
Brier 0.7217, ECE-15 0.3074). This is severe overfitting and poor calibration.

The result supports only a small, task-specific AV matching signal. It does
not justify another tuning pass on the exposed validation, a temperature fit,
adding multi-output branches to this task, or a broad multimodal quality claim.
Validation was episode-disjoint, not room/device/scene held out; the benchmark
is an episode-level repetition-matching task rather than general-purpose
Decision behavior. No sealed audit, GPU, or new training was used.

## Reproduction artifacts

- Original evaluation report:
  [`R2_ROBOMNIST_AV_MATCH_EVALUATION_20261104.md`](R2_ROBOMNIST_AV_MATCH_EVALUATION_20261104.md)
- Machine recheck:
  [`robomnist-av-match-artifact-recheck-20261203.json`](../../manifests/pretrained_reuse/robomnist-av-match-artifact-recheck-20261203.json)
- Preserved external prediction output:
  `C:\CodexArtifacts\pretrained-reuse-r2\robomnist-av-match-readout-20261104-frozen-validation-attempt-01\validation-predictions.jsonl`
- The original features, readout weights, and validation predictions remain
  outside Git and were not modified.
