# MAVD fixed audio/video probability ensemble — 2026-12-01

## Question

Does combining two specialized branches with the same Decision target help on
the existing frozen-feature MAVD development comparison? This is a fixed,
post-hoc diagnostic of predictions already produced by the four-site
leave-one-site-out pilot. It does not fit, tune, or select a model, and is not
an independent or blind evaluation.

The earlier shared-latent experiment already tested the other part of the
proposal: audio and video heads with different annotation targets each apply a
loss through a shared cross-attention + GRU representation. Those auxiliary
heads predict audio-visible class labels, not the AV conjunction Decision
target, so averaging their outputs with the Decision output would be
semantically invalid. The comparison below instead averages the probabilities
from the audio-only and video-only Decision models, which share the same
binary target.

## Fixed method

- Source: the existing 17,280-row out-of-fold prediction ledger, with the
  `audio_only` and `video_only` rows joined by exact `sample_id`.
- Each pair was required to have identical target and held-out site.
- Ensemble: arithmetic mean of the two `probability_yes` values, with fixed
  0.5 / 0.5 weights and a fixed 0.5 decision threshold.
- No weights, thresholds, calibration maps, or per-site adjustments were
  estimated. No training, GPU, new data, or sealed audit was used.
- 2,160 paired predictions were emitted. The input ledger SHA-256 is
  `6bab6e27e37e6bb3a1c6aec83f087961b526db9934c15b48150907fade497718`.

## Results

| Decision readout | Accuracy | Balanced accuracy | NLL | Brier | ECE-15 |
|---|---:|---:|---:|---:|---:|
| Audio-only | 82.22% | 73.87% | 1.305 | 0.174 | 0.174 |
| Video-only | 68.75% | 65.49% | 1.224 | 0.249 | 0.228 |
| Fixed 50:50 probability ensemble | 82.22% | 74.51% | **0.536** | 0.146 | **0.103** |
| Joint audio/video cross-attention + GRU | **85.79%** | **79.66%** | 1.036 | **0.138** | 0.137 |
| Joint + auxiliary audio/video losses | 85.09% | 79.46% | 0.971 | 0.142 | 0.138 |

The ensemble leaves Accuracy unchanged from audio-only, while improving
balanced Accuracy by 0.64 points, NLL by 0.769, Brier by 0.027, and ECE-15 by
0.071. It provides a useful probability-quality signal, but does not match the
joint cross-attention model's Accuracy, balanced Accuracy, or Brier. The joint
model remains the strongest hard-decision result on this pilot; its small
sample size and exposed-CV status preclude product conclusions.

## Interpretation and limits

This result supports retaining a fixed-branch ensemble as a calibration
baseline when several branches predict the same target. It does not justify
adding separate speech-generation, drawing, motion, or latent-prediction
branches: MAVD contains none of those targets. It also does not show that
post-hoc ensembling is better than learned cross-modal fusion for decisions.

The existing data limitation is unchanged: 540 clips came from 19 parent
recordings and four sites; truck conjunction positives occur in only nine
recordings, and original MAVD test overlap is unknown. Do not continue
architecture or ensemble sweeps on this corpus. The next meaningful step is a
new rights-cleared cohort with more independent parent recordings, rare-class
support, and targets that truly represent the intended output branches.

## Reproduction

```powershell
python scripts/pretrained_reuse/evaluate_mavd_audio_video_probability_ensemble.py `
  C:\CodexArtifacts\pretrained-reuse-r2-local\mavd-av-shared-latent-fit-20261201-attempt-02\predictions.jsonl `
  --output-dir C:\CodexArtifacts\pretrained-reuse-r2-local\mavd-av-probability-ensemble-20261201-attempt-02
```

The result receipt is
[`mavd-av-probability-ensemble-20261201.json`](../../manifests/pretrained_reuse/mavd-av-probability-ensemble-20261201.json).
The emitted 2,160-row ensemble prediction ledger is outside Git at
`C:\CodexArtifacts\pretrained-reuse-r2-local\mavd-av-probability-ensemble-20261201-attempt-02\ensemble-predictions.jsonl`
with SHA-256
`8de07aaaf9fd8fcf5ff8e9e75ae6a585bffec78104d468be3ea0299ebbb80dc6`.
