# Spoken Palette audiovisual Path A — existing result review

## What this result establishes

An existing frozen-feature Decision fit provides a controlled speech-plus-image
mechanism test: choose the supplied screen action whose displayed color was
spoken in a real Lombard Grid audio clip. The output is a typed four-option
probability distribution over opaque option IDs. The audio is real recorded
speech; the palette screens are generated still images. The task uses no source
video and does not test natural visual understanding or temporal reasoning.

The data contract is deliberately factorial. It uses four colors, all 24 color
layouts, randomized option IDs/order, and balanced target positions. The task
manifest reports that audio-only and image-only inputs are individually
uninformative at the 25% four-choice ceiling, while the paired inputs determine
one action. The screenshot contains no query or target text. This is good
evidence that the controlled task requires both inputs, not evidence for a
general audiovisual model.

## Fixed experiment and metrics

| Item | Value |
|---|---|
| Audio source | Sheffield/Lombard-Grid, locally hash-pinned release, CC-BY-4.0 per project manifest; original TRAIN rows only |
| Group split | 24 train / 4 calibration / 4 selection / 4 evaluation speaker groups; no group, source-ID, audio-hash, screen-hash, or normalized-content overlap |
| Independent source rows | 2,694 train; 595 calibration; 394 selection; 397 evaluation |
| Repeated four-choice decisions | 64,656 train; 14,280 calibration; 9,456 selection; 9,528 evaluation |
| Screens | 96 generated identities overall; 24 unique screen hashes in each split |
| Frozen encoders | DINOv2-Small 22,056,576 parameters; Whisper-Tiny encoder 8,208,384 parameters |
| Trainable head | 98,561 parameters; total pre-quantization resident parameters 30,363,521 |
| Selection | Seed 17; epoch 5 selected by selection macro-color NLL; 3,036 updates over 12 completed epochs |
| Execution | CPU, 93.45 seconds fit plus evaluation, no cloud cost |

On the one-time development evaluation (397 utterances from only four speaker
groups), the matched model produced Accuracy `0.999895`, NLL `0.001190`, Brier
`0.000409`, ECE-15 `0.000863`. These are not 9,528 independent utterances:
9,528 is the repeated option-level decision count. This evaluation was used
after checkpoint freeze and is now exposed development evidence, not a blind
test.

Saved input interventions on the same evaluation IDs produced:

| Condition | Accuracy | NLL | Interpretation |
|---|---:|---:|---|
| Matched audio and screen | 0.999895 | 0.001190 | Near-ceiling on this constructed task |
| Mean-replaced audio | 0.249370 | 1.717622 | Near four-way chance |
| Replaced visual content, coordinates retained | 0.250000 | 1.386999 | Four-way chance |
| Wrong-color audio donor | 0.000000 | 13.394560 | Confidently follows the incorrect spoken color |
| Wrong-layout screen donor | 0.16 | 11.18 | Layout mismatch substantially harms decisions |

The separate target-absent intervention found that the current runtime still
always returns a four-choice distribution; no abstention option or threshold
was trained. Do not treat its uncertainty response as a calibrated abstention
policy.

## Data-quality interpretation and limits

- Good controls: factorial color/layout balance, opaque randomized choices,
  explicit chance baselines, group-disjoint sources, and saved matched versus
  counterfactual predictions.
- Limited coverage: four color words, 36 speaker groups across all four splits,
  four evaluation groups, and only 96 generated screens. The task is simple
  symbolic grounding over a fixed interface.
- Selection shows some overfit: best selection macro-color NLL was `0.01373`
  versus `0.01497` at the last checkpoint, while final train macro-color NLL
  was `0.0000199`.
- The source release has a local hash snapshot rather than an immutable
  upstream revision. The original Lombard Grid source validation has already
  been used by other project development experiments; it is not a fresh blind
  audit for this task.
- The result demonstrates a compact, task-specific Path A interface. It does
  not establish broad audio, natural-image, video, temporal, text, or sensor
  quality, nor does it justify adding multi-output losses or cross-attention:
  there is one narrow decision target and the selected result is already at
  ceiling.

## Reproducibility and artifact provenance

This is a read-only reconciliation of the original completed run; no model,
data, or evaluation was changed or rerun for this report.

- Source commit recorded by the run: `2db54c9b74f3548083983ce4d505d2736918e92c`.
- Task config SHA-256: `d6fe92c1a702fef8dc20f4f25c1138e4079dcef022c9168e15134035db771996`.
- Task corpus manifest SHA-256: `b75a9e5ea629b8e1d8cb188ef4ee9c9a9b3e784b0f387ce9eed0a27072d72c7a`.
- Source admission manifest SHA-256: `5876e57a4c71108fe3483fde6e18f3977121942c9208567488f042247626577d`.
- Audio feature bank SHA-256: `e09aab88f31957c53c2e48f38a7e79971739efc916547cd5fd3dd6a1bca0a509`.
- Selected checkpoint SHA-256: `48b4a12401f9da88472b290536ca5e3fe3b708319af9d221caa5ce4b75e9c1b5`.
- Evaluation predictions SHA-256: `f46ceefd1f4c2a249e66c96bb2c5c3826d2faeb91ef3ded4653514f3245b38b7`.
- Result JSON SHA-256: `ff1c817b870a24e1b7616c845e17188e01937e355e04f761255f41d038406085`.
- External result directory: `C:\CodexArtifacts\pretrained-reuse-r2\spoken-palette-av-decision-v1-fit-attempt-01\`.
- External task corpus: `C:\CodexArtifacts\pretrained-reuse-r2\spoken-palette-av-decision-v1-attempt-02\`.

The original scripts, tests, runtime, and detailed intervention report remain
in the separate `codex/pretrained-reuse-next-20261115` worktree; that worktree
has unrelated uncommitted files and was not modified here.
