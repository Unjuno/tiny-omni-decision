# MAVD parent-recording paired bootstrap — 2026-12-02

## Purpose and evidence

This is a post-hoc uncertainty analysis of the already-saved, four-fold
leave-one-physical-site-out predictions from the narrow MAVD frozen-feature
pilot. It makes no new predictions, training updates, checkpoint selection,
or data access. The exact prediction JSONL was hash-checked by the analyzer:
SHA-256 `6bab6e27e37e6bb3a1c6aec83f087961b526db9934c15b48150907fade497718`.

The resampling unit is the source parent recording, reconstructed from the
publisher-derived clip ID by removing its final ten-second window index. The
analyzer verifies that all four compared conditions contain the same 2,160
sample IDs, targets, clip IDs, and site IDs, and that the resulting set has 19
parent recordings. It resamples those 19 recordings with replacement 10,000
times (NumPy PCG64, seed 17), preserving all four candidate decisions within
each sampled clip and pairing model outputs on the same rows. Intervals are
percentile 95% intervals of four-candidate macro Accuracy, NLL, and Brier
differences.

## Results

Positive differences favor the first model for Accuracy; negative differences
favor the first model for NLL and Brier.

| Paired comparison | Accuracy difference (95% interval) | NLL difference (95% interval) | Brier difference (95% interval) |
|---|---:|---:|---:|
| Joint cross-attention/GRU − audio-only | +3.56 pp [+1.88, +5.19] | −0.269 [−0.396, −0.136] | −0.0361 [−0.0517, −0.0203] |
| Joint cross-attention/GRU − video-only | +17.04 pp [+10.06, +24.15] | −0.188 [−0.703, +0.288] | −0.1113 [−0.1755, −0.0497] |
| Joint with auxiliary losses − joint Decision-only | −0.69 pp [−2.17, +0.64] | −0.065 [−0.155, +0.011] | +0.0045 [−0.0072, +0.0175] |

On this task, the saved joint model's advantage over audio-only is supported
across these 19 parent recordings: the paired intervals exclude zero for all
three reported metrics. This is useful evidence that video adds information
to the narrow synchronized class-presence Decision beyond the frozen audio
features. The joint model's advantage over video-only is less certain for NLL,
whose interval crosses zero. The auxiliary-loss trade-off remains uncertain:
NLL trends better while Accuracy and Brier intervals include no difference.

## Limits

These are descriptive development-CV intervals, not a blind test or a new
independent evaluation. There are only 19 parent recordings nested within four
physical sites; site-held-out folds and parent-recording resampling do not
establish broad population coverage. The original MAVD test-partition overlap
of the third-party Urbansas annotations remains unknown. Resampling does not
check whether the labels are correct and cannot repair the known scarcity of
rare positives (only 18 truck conjunction positives among 540 clips). The
result therefore supports a narrow fusion claim only; it does not substantiate
the 95–98% general Omni Decision target, and it is not a reason to widen the
model or add more loss branches before improving independent data coverage.

## Reproduction

Run from the repository root with NumPy available:

```powershell
python scripts/pretrained_reuse/bootstrap_mavd_parent_recordings.py `
  --predictions C:\CodexArtifacts\pretrained-reuse-r2-local\mavd-av-shared-latent-fit-20261201-attempt-02\predictions.jsonl `
  --output C:\CodexArtifacts\pretrained-reuse-r2-local\mavd-parent-recording-bootstrap-20261202.json `
  --replicates 10000 --seed 17
```

Analyzer: `scripts/pretrained_reuse/bootstrap_mavd_parent_recordings.py`.
Input hash, method, seed, replicate count, and results are retained in
`manifests/pretrained_reuse/mavd-parent-recording-bootstrap-20261202.json`.
The analysis is CPU-only and does not load media, encoders, or checkpoints.
