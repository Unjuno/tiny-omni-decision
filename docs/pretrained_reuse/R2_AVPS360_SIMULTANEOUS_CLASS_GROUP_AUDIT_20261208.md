# AVPS-360 simultaneous cross-class TRAIN audit — 2026-12-08

## Result

This label-only audit found **887 one-second TRAIN frames** with at least two
different sound classes attached to distinct, visibly masked person tracks.
They occupy **492 five-second windows** in **49 recordings across only six
room groups**. The result shows that simultaneous cross-class examples exist;
it does not establish a usable independent evaluation set or a product-quality
task.

The strongest class-pair support is female/male speech (356 windows in four
rooms), male speech/laughter (100 windows in six rooms), and female
speech/laughter (81 windows in four rooms). Pairs involving clapping are rare:
female speech/clapping appears in three windows across two rooms; male
speech/clapping appears in two windows in one room. The corpus is therefore
not a balanced multi-event dataset, and the six rooms remain the effective
independent-group count.

## Scope and method

The audit reads only annotation objects mapped to the 49-recording frozen
STARSS23 TRAIN allowlist. It counts a cross-class co-occurrence only when the
classes belong to distinct tracks and both tracks have a visible person mask
at the same 1 Hz annotation frame. Five-second windows are formed as
`floor(frame_index / 5)` relative to the first annotation frame. It does not
read media, validation/test labels, the sealed audit, or model predictions.

The annotation JSON contains records outside the allowlist. The executable
scanner raw-scans 217 non-allowlisted annotation objects for their routing ID
and decoded **zero** of them. The preflight report's earlier exploratory parse
disclosure still applies; those outside records are not blind data.

Pinned inputs:

- AVPS-360 v2.0 annotation JSON SHA-256:
  `d2e983115998e8258fe9697387f641bdb97beaec99853fd4babf942ea282c8d9`.
- STARSS23 TRAIN allowlist SHA-256:
  `571c2b537a809b2f92c9289fd932c20e0169ca1c0e38f4dc0f4c6ad6ef2ac978`.
- Audit implementation SHA-256:
  `6abe4ad4c4abda33d3332408b1d9f22fe70a526e5935d419d6660acecdd6f260`.
- External result SHA-256:
  `9724a85c9ef2db15684aae5d10aeb910d39dac4f27b33f0258d3a27ef2df707e`.

External result:
`D:\CodexArtifacts\pretrained-reuse-r2-local\avps360-simultaneous-cross-class-audit-20261208-attempt-02\report.json`.

## Data and model decision

This makes a future *training-only task-construction* study more concrete:
simultaneous class labels and distinct visible people could support separate
audio-event and visual-region targets, with a cross-modal source association
as a third output. It does **not** show that the present sector-choice target
needs audio, and it does not validate such a new target. The prior AVPS-360
readout remains a negative result for its current target: video-only beat
audio-video fusion, and audio-shuffle controls found no measurable paired
audio contribution.

Do not fit another model on this six-room cohort or call it independent quality
evidence. Before any new multi-output fit, require a rights-cleared expansion
with substantially more independent rooms/scenes, event-level target review,
and fixed train/validation groups. Preserve the prior Path A readout and its
exposed development evidence as-is.

## Reproduction and checks

```powershell
python -m scripts.audit_avps360_simultaneous_class_groups `
  --annotations C:\CodexArtifacts\pretrained-reuse-r2\avps-360-train-only-preflight-attempt-01\AVPS-360_dev_annotations.json `
  --train-split docs\pretrained_reuse\starss23-splits-v1\train.jsonl `
  --output D:\CodexArtifacts\pretrained-reuse-r2-local\avps360-simultaneous-cross-class-audit-20261208-attempt-02\report.json
```

The focused tests passed (**4 passed**) and Ruff passed for the new script and
tests. No model, GPU, cloud compute, training, evaluation, or sealed-audit data
was used. The machine-readable receipt is
[`avps360-simultaneous-cross-class-audit-20261208.json`](../../manifests/pretrained_reuse/avps360-simultaneous-cross-class-audit-20261208.json).
