# CREMA-D TRAIN human-vote mixture diagnostic — 2026-12-07

## Result

A fixed 50:50 mixture of voice-only and face-only human vote distributions
was farther from the independent audio-visual human vote distribution than
face-only votes were. This is a label-space ensemble diagnostic on TRAIN only;
it is not a model result and does not measure learned cross-attention, separate
losses, model accuracy, or general multimodal capability.

| Human vote distribution | Mean unbiased squared-L2 distance to AV target | 95% actor-bootstrap interval |
|---|---:|---:|
| Face-only | 0.057381 | [0.052045, 0.062793] |
| Fixed 50:50 voice + face | 0.066043 | [0.062009, 0.070039] |
| Mixture minus face-only | +0.008662 | [+0.002958, +0.014348] |

Positive differences mean the fixed mixture is farther from AV votes. The
interval for the paired difference is above zero in this sample. It suggests
that simply averaging the two unimodal human distributions does not reproduce
the AV target as closely as the face-only distribution for this task. It does
not show that audio is unhelpful to a model: a learned conditional fusion may
use cues differently, and this target is subjective acted-emotion annotation.

## Method and scope

- Source: CREMA-D pinned revision
  `1658cd342dff90010aa843eaeebd53610a08b1dc`.
- TRAIN only: 5,235 clips from 64 actors. Non-TRAIN labels and rater IDs were
  skipped before reading them. The published first-response rule was applied.
- Voice-only and face-only vote distributions were mixed with fixed weights
  `0.5 / 0.5`; the weights were set before the calculation and were not tuned.
- The statistic is the unbiased squared-L2 distance between categorical vote
  distributions. The fixed mixture distance uses the identity
  `||(V+F)/2-A||² = (||V-A||² + ||F-A||²)/2 - ||V-F||²/4` applied to the
  independently estimated pairwise distances.
- Same-clip raters were disjoint across all three modes (zero overlap), so the
  independent-vote estimator passed its gate.
- Uncertainty uses 10,000 paired bootstrap draws of the 64 actor groups,
  seed 17. The same actor draws were used for face-only, mixture, and their
  difference.
- No media, model, held-out labels, or GPU were used. No fitting or checkpoint
  selection occurred.

The estimate concerns correspondence between human label distributions on
this TRAIN corpus. It is not a human accuracy upper bound. CREMA-D remains a
single acted-emotion task with only nine validation actors; its separate
licensing, model-weight, and task-scope gates still block fitting. Do not use
this result to tune any model or infer the user's speech/drawing/action/future
prediction branch objectives.

## Reproduction

```powershell
uv run --with numpy python -m scripts.audit_crema_d_train_human_mix `
  --output D:\CodexArtifacts\pretrained-reuse-r2-local\crema-d-human-mix-20261207-attempt-01\result.json
```

The script verifies the source revision, Git blob SHA-1, and response SHA-256
before computing the TRAIN-only statistic. It refuses to overwrite output.

- Response SHA-256:
  `5eab9668f6adc2666b0179ae80553a50a5172dbc9812e582cd0ffa7bc0dd237e`
- Result SHA-256:
  `8b3fd8d4e00e70583edb7a13815829738159570122c5f4d00635d332b264b01f`
- Script SHA-256:
  `ba86dae229c74aa5770b465bb8011c28f030039be62de763d6760b6960ad8b95`
- Test SHA-256:
  `3a1841779f076e4aeedf9fc29287d195b9830377175253b7bb22e4284fcf227c`
- Machine-readable manifest:
  [`crema-d-train-human-mix-20261207.json`](../../manifests/pretrained_reuse/crema-d-train-human-mix-20261207.json)

