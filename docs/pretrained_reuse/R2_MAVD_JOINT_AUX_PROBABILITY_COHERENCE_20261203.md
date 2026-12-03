# MAVD auxiliary-output probability coherence audit — 2026-12-03

## Purpose and disposition

This post-hoc, label-free audit asks whether the saved MAVD audio, video, and
audio-and-video Decision probabilities can be interpreted as marginals of one
joint distribution for the same clip and candidate. It does not refit a model,
recompute predictions, read targets, choose a model, or establish task quality.

The result finds material self-inconsistency in some saved output triplets. It
does **not** show that a branch is individually inaccurate, identify gradient
conflict as the cause, or demonstrate that a four-state output would improve
Decision quality. The source remains a narrow exposed development cohort.

## Fixed input and rule

- Source prediction ledger: the previously saved MAVD four-site development
  cross-validation ledger, SHA-256
  `6bab6e27e37e6bb3a1c6aec83f087961b526db9934c15b48150907fade497718`.
- Selected rows: `joint_aux` only; 2,160 unique clip/candidate rows.
- The audit uses only `sample_id`, `clip_id`, `candidate`, `group_id`, and the
  three saved probabilities. It does not use target fields.
- Let `A` mean that the candidate is present in the audio annotation and `V`
  mean that it is present in the video annotation. A valid common joint must
  satisfy the Fréchet bounds:

  `max(0, p(A) + p(V) - 1) <= p(A and V) <= min(p(A), p(V))`.

- Per-row violation is the distance of `p(A and V)` outside that interval.
  `1e-6` is the numerical tolerance; `0.05` flags a discrepancy above five
  probability points. The audit was stratified by candidate, site, and parent
  recording. No threshold, head, or model was changed.

## Result

| Scope | Rows | Outside bounds >1e-6 | Outside >5 pp | Below lower bound | Above upper bound | Mean violation | Maximum |
|---|---:|---:|---:|---:|---:|---:|---:|
| All | 2,160 | 1,132 (52.41%) | 103 (4.77%) | 350 | 782 | 0.01240 | 0.89905 |
| Car | 540 | 485 | 39 | 257 | 228 | 0.01580 | 0.57187 |
| Bus | 540 | 207 | 40 | 42 | 165 | 0.02129 | 0.89905 |
| Motorbike | 540 | 194 | 15 | 41 | 153 | 0.00704 | 0.52861 |
| Truck | 540 | 246 | 9 | 10 | 236 | 0.00548 | 0.72577 |

Violations above five points occurred at all four sites (13, 27, 24, and 39
rows). The 52.41% threshold is sensitive to small departures from exact
coherence; the 4.77% above-five-point rate is the more practically legible
warning. This is a property of model outputs, not an accuracy or calibration
score against labels.

## Interpretation for the proposed architecture

The prior multi-loss model already uses cross-attention and a shared temporal
latent with separate conjunction, audio-label, and video-label heads. Its
auxiliary losses improved Decision NLL slightly, but did not consistently
improve Accuracy, Brier, or ECE. The coherence audit adds a distinct finding:
the three probabilities cannot always be treated as a single internally
consistent belief state.

A future controlled candidate is a four-outcome softmax for `neither`,
`audio-only`, `video-only`, and `both`. Derive `p(A)`, `p(V)`, and `p(A and V)`
by summing those mutually exclusive outcomes. This enforces logical
consistency by construction, but **is not authorized for fitting on the same
exposed MAVD cohort**. It should be compared with the saved model only on a new,
rights-cleared cohort with enough independent parent recordings and rare
positives. Preserve the existing fixed same-target audio/video ensemble as a
calibration baseline; do not average semantically different branch outputs.

Data quality is still the limiting gate. MAVD has 19 parent recordings from
four sites, only nine recordings with any truck-positive target, and an
unknown amount of overlap with the original MAVD test sources. See the
[parent coverage audit](R2_MAVD_PARENT_TARGET_COVERAGE_20261201.md) and
[paired uncertainty report](R2_MAVD_PARENT_RECORDING_BOOTSTRAP_20261202.md).
No new dataset is admitted by this audit.

## Reproduction and artifacts

The audit is implemented in
[`audit_mavd_joint_aux_probability_coherence.py`](../../scripts/pretrained_reuse/audit_mavd_joint_aux_probability_coherence.py)
with CPU regression coverage in
[`test_audit_mavd_joint_aux_probability_coherence.py`](../../tests/test_audit_mavd_joint_aux_probability_coherence.py).

```powershell
python scripts/pretrained_reuse/audit_mavd_joint_aux_probability_coherence.py `
  C:\CodexArtifacts\pretrained-reuse-r2-local\mavd-av-shared-latent-fit-20261201-attempt-02\predictions.jsonl `
  --output D:\CodexArtifacts\pretrained-reuse-r2-local\mavd-joint-aux-coherence-20261203-attempt-01\coherence.json
```

The output JSON is outside Git at the path above, SHA-256
`7ad3cc093bebb38b06827a6a8c80a96752cf96f1f140209bb805e39ce5c706e7`.
It records the input and script hashes and per-parent summaries. The compact
checked-in receipt is
[`mavd-joint-aux-probability-coherence-20261203.json`](../../manifests/pretrained_reuse/mavd-joint-aux-probability-coherence-20261203.json).
Seven focused CPU tests pass and Ruff passes. No GPU, model weights, media,
targets, publisher test, or sealed audit were accessed; no existing run or
artifact was changed.
