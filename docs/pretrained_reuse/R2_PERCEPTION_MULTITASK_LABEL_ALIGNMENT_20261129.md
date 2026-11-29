# Perception Test train-only multitask label alignment

## Finding

The frozen Path A corpus still has one three-choice MCQA target per question.
However, a separate official Perception Test `all_train.json` archive contains
other annotation families for the same training videos. A CPU-only audit found
that its MCQA questions match the frozen MCQA train archive exactly for all
1,955 train video IDs and all 7,392 frozen question rows. The non-MCQA labels
are therefore potential auxiliary targets on the same video cohort; they were
not synthesized from the MCQA answers.

The audit read training annotations only. It did not open validation or test
annotation archives, alter the frozen corpus, or read feature caches. Results:

| Upstream task | Train videos with labels | Annotation entries |
| --- | ---: | ---: |
| Action localization | 1,906 | 12,500 |
| Sound localization | 1,932 | 23,338 |
| Object tracking | 1,955 | 31,864 |
| Point tracking | 21 | 1,383 |
| Grounded question | 584 | 1,172 |

The same eight endpoint-inclusive frame indices used by Path A intersect
7,168/12,500 action intervals (57.344%). All 12,500 intervals have valid
ordered frame bounds within the source video's `num_frames`; 5,332 intervals
(42.656%) contain none of the eight sampled frames. At least one interval is
sampled in 1,897/1,906 action-labeled videos. There are 60 action labels in
this cohort. Interpreting source timestamps as microseconds, all 25,000
start/end timestamp pairs also map to their annotated frame IDs within 0.5
frame using each video's recorded frame rate. This is a consistency check of
annotation fields, not an independent review of event semantics. An action
auxiliary head attached to the current eight-frame cache would have sparse
positive temporal supervision; treating unobserved intervals as negatives
would be unjustified. A later comparison
must mask unsampled positives or use a separately declared denser feature
extraction, and must define its sampling/label policy before fitting.

The per-label breakdown finds zero classes with zero sampled segments, but
coverage is uneven: 4/60 classes have under 30% interval coverage; 4/60 have
fewer than five total segments. Class counts range from 2 to 1,764 (median
49). Any later auxiliary objective must disclose this skew and use a
predeclared class-weighting or sampling rule rather than relying on aggregate
event coverage.

This changes the data feasibility assessment, not the active Path A experiment.
It provides a plausible future multi-loss design: shared temporal video
features with the existing MCQA decision objective and a distinct action
localization objective. The action annotations have labels and time intervals;
they are not speech-generation, drawing, or general motion-control labels.
Sound localization is present, but adding it needs a verified audio input path
and its own leakage-safe validation. Object tracking needs spatially resolved
features and a different output head; the current `[8,768]` temporal cache is
not evidence that this task is supported. Point tracking is too sparse for a
cohort-wide objective. Grounded questions could be a later text-grounding task,
but need target-schema and overlap analysis before use.

## Provenance and reproducibility

- Source: `google-deepmind/perception_test`, revision
  `3938d2f1ba3a6b502025741cea4cd73c7b3bdfaf`.
- Pinned README and LICENSE Git blob IDs:
  `505cd675d6759962202747c2fd4970074a027df4` and
  `d645695673349e3947e8e5ae42332d0ac3164cd7`. The README identifies the
  non-software materials as CC BY 4.0.
- All-task `train_annotations.zip` SHA-256:
  `9eaa6aad3fabdf4cde4955f333cfddf3b9e6839c5abcb271afa410870f640d78`.
- Decompressed `all_train.json` SHA-256:
  `3abddf196dc4a1fc0c601ef96010f57506531c2975027b611af14e5d2913ab76`
  (132,417,530 bytes).
- Frozen MCQA train archive SHA-256:
  `e28bfb68f2b5de827bb76053f9415261e057b29f33cf18174f234535e4dcf073`.
- Frozen Path A `train.jsonl` SHA-256:
  `d47113712091559b7d8c8f939201ecbb6f5179371bb6b8fae12a8c280f491cf1`.
- Initial alignment audit SHA-256:
  `1010463bc1b9b91ed09e3dd5c0c1a461978006ed3709e62c70a677d188f74fac`.
- Extended alignment and frame-coverage audit SHA-256:
  `73181768a54a83a125006719d3cde35eadf0245b39fc9959ea6426e44ad1fd2b`.
- Timestamp/frame consistency audit SHA-256:
  `36d86b1b86d89f4559e1caab8cec98844c66604d9716fce819b95040879a2004`.
- Per-label coverage audit SHA-256:
  `6bc5875f7a1dc9a6e45073d9947a0236c4fbb2efcaa9acaa9c16c42b79244da2`.
- Output artifacts (attempts 01–05; attempts 04 and 05 are byte-identical):
  `D:\CodexArtifacts\pretrained-reuse-r2-local\perception-multitask-alignment-audit-20261129-attempt-01\audit.json`
  `D:\CodexArtifacts\pretrained-reuse-r2-local\perception-multitask-alignment-audit-20261129-attempt-02\audit.json`
  `D:\CodexArtifacts\pretrained-reuse-r2-local\perception-multitask-alignment-audit-20261129-attempt-03\audit.json`
  `D:\CodexArtifacts\pretrained-reuse-r2-local\perception-multitask-alignment-audit-20261129-attempt-04\audit.json`
  `D:\CodexArtifacts\pretrained-reuse-r2-local\perception-multitask-alignment-audit-20261129-attempt-05\audit.json`
- Re-run using `scripts/audit_perception_train_multitask_overlap.py` and the
  three pinned local inputs above. The script streams the large all-task JSON,
  verifies source and corpus hashes, exact MCQA question content, unique video
  and question identities, and task-label counts.

## Limits and next step

This is structural alignment evidence, not a human label-quality audit. It
does not establish that action segments are always visually unambiguous, that
train and validation are independent by participant or filming scenario, or
that the labels improve MCQA. It does not report model quality.

Keep the active Path A configuration, frozen corpus, checkpoints, and GPU
feature extraction unchanged. Complete and evaluate the existing frozen
feature Path A baseline first. If that evidence supports an auxiliary-loss
experiment, use only train-aligned action intervals for a separate, new
experiment ID and output directory. Before fitting, inspect label validity
(time/frame ranges, missingness, label frequency), join the existing frozen
validation videos to the official validation annotation source without
touching any sealed audit, define the action metric and split groups, and
prove no source-video overlap. Compare MCQA-only versus MCQA+action with the
same encoder features, seed, update budget, and decision-validation IDs.
Select neither shared-Lens nor multi-output architecture from label counts
alone.

## Test record

Focused regression tests: `9 passed`, including exact sampler parity at five
video lengths; full suite with GPU visibility disabled:
`3,218 passed, 14 skipped`. Ruff: `All checks passed`. No model fit, GPU
operation, or validation/test annotation read was part of this audit.
