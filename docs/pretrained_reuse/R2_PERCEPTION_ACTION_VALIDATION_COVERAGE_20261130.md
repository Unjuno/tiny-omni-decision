# Perception action auxiliary validation coverage (2026-11-30)

## Finding

The pinned Perception Test action-localization labels support a controlled
video Decision plus action-objective comparison on the existing frozen eight-
frame VideoPrism features. This is sufficient to test whether a distinct,
masked action loss changes the Decision readout; it does not establish robot
action quality, task success, or general multimodal performance.

The source train archive has 12,500 action intervals across 1,906/1,955 frozen
training videos. The existing uniform eight-frame sampling intersects 7,168
intervals (57.34%), leaving uncovered intervals masked rather than treated as
negative labels. A pinned-validation annotation audit now finds 26,061 intervals
across 3,976/4,101 development videos; 15,162 intervals (58.18%) intersect the
same eight sampled frames, yielding 18,607 annotated sampled frames. Thus the
action branch has nontrivial held-out development coverage under the exact
current feature sampling policy.

## Class coverage and limits

The action vocabulary is derived from training annotations only (60 classes).
All 60 train classes occur in validation. One additional validation-only label
ID occurs four times; it is out of vocabulary and must be ignored/reported, not
added to the train vocabulary. Among the 60 train-vocabulary classes,
validation interval counts have min/median/max 4/96/3,663; sampled annotated
frame counts have min/median/max 3/108/2,390. Two classes have only three
sampled validation frames, so their per-class estimates are unstable. The
runner's masked soft-target cross-entropy preserves overlapping action labels
without inventing negatives.

This is enough coverage for a **development-only auxiliary-loss ablation** if
the action head is evaluated separately and its sparse classes are disclosed.
It is not enough to claim all action classes are solved. Decision results
remain limited by the existing MCQA corpus: exposed question templates,
uncertain source-label review, class imbalance across reasoning types, and
non-blind development validation. Action labels do not repair those Decision
limitations.

## Reproduction and scope

- Source: `google-deepmind/perception_test`, revision
  `3938d2f1ba3a6b502025741cea4cd73c7b3bdfaf`.
- Frozen Path A MCQA video groups: 1,955 train / 4,101 development validation;
  source and media identities remain disjoint by the existing corpus checks.
- Annotation archives: pinned train SHA-256
  `9eaa6aad3fabdf4cde4955f333cfddf3b9e6839c5abcb271afa410870f640d78` and
  validation SHA-256
  `eeefeb43955b1850b5e521ad774fe66675baac0a2a06617bd83ffbe43aaf03d7`.
- Decompressed validation `all_valid.json` SHA-256:
  `05445b4a14a0d893017ffa2bf8ba530eb8874f27c6031ea45642818878a861e9`.
- Audit used the existing runner's pinned archive/hash checks,
  `build_action_frame_targets` and exact eight-frame policy. It read training
  and development-validation annotations only; no test or sealed-audit data,
  model fit, checkpoint selection, or GPU use occurred.

The user-proposed separate-output-loss concept maps to an already tested
prototype: shared causal LSTM, text-conditioned Decision cross-attention,
masked action cross-entropy, and next-feature cosine prediction. This report
supports trying the preregistered three-arm comparison (Decision only,
Decision+Action, Decision+next-feature) on the current development corpus. It
does not support adding speech, drawing, or a sensor-action head without
auditing their separate input paths and labels first.
