# RoboCasa Path A feature-cache data-quality audit — 2026-12-07

## Result

`PASS_FIXED_CACHE_INTEGRITY_WITH_TARGET_SUPPORT_WARNINGS`. This audit
recomputed split counts, group/media separation, class support, and
train-versus-validation metrics from the **already frozen feature cache and
saved run records**. It did not refit a model, select a new checkpoint, decode
more video, read sealed/target data, or alter an existing artifact.

The cache is internally aligned: the selected training and validation rows
have 3,045 / 731 examples, 68 / 15 `layout_id:style_id` groups, 68 / 17 video
assets, and 17 instructions each. Group overlap and video SHA-256 overlap are
both zero. This verifies split mechanics; it does not make 15 validation
groups a large or independent human population.

## Target support findings

| Target | Train support | Validation support | Data-quality implication |
|---|---:|---:|---|
| Future subtask 58 | 680 examples / 68 groups | 186 / 15 | Within-family simulated task label |
| Future subtask 59 | 614 / 68 | 131 / 15 | Within-family simulated task label |
| Future subtask 60 | 52 / 52 | 14 / 13 | Rare class; validation estimate is unstable |
| Future subtask 61 | 758 / 62 | 178 / 15 | Not represented in six of the 68 train groups |
| Future subtask 62 | 387 / 68 | 87 / 15 | Within-family simulated task label |
| Future subtask 63 | 554 / 68 | 135 / 15 | Within-family simulated task label |
| Gripper sign transition | 340 positive / 2,705 negative | 85 / 646 | 11.2% train / 11.6% validation positive; accuracy alone is weak evidence |

The gripper transition occurs at least once in every train and validation
group, but remains imbalanced within every group. The saved selected-checkpoint
auxiliary metrics report 90.01% accuracy; the always-negative validation
predictor would already score 88.37%. The small difference must be interpreted
with NLL/Brier, positive-class recall, and uncertainty—not accuracy alone.
Positive-class recall was not saved in the original prediction JSONL, so this
audit does not claim it.

## Overfit signal at the validation-selected epoch

These are paired readings of the saved training metrics at each selected
epoch and the saved selected-checkpoint validation metrics. Training metrics
are descriptive; validation was used for selection and has only 15 groups.

| Candidate | Selected epoch | Train accuracy | Validation accuracy | Train macro NLL | Validation macro NLL | Train ECE-15 | Validation ECE-15 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Feature concatenation + LSTM | 3 | 92.48% | 87.28% | 0.331 | 0.456 | 0.037 | 0.018 |
| Cross-attention, stage loss | 4 | 91.69% | 85.23% | 0.304 | 0.458 | 0.042 | 0.024 |
| Cross-attention, two losses | 12 | 96.32% | 87.69% | 0.136 | 0.426 | 0.013 | 0.070 |

The two-loss candidate has the largest selected-epoch accuracy gap (8.63
points) and a 0.0577 higher validation ECE than training. This is consistent
with overfitting and calibration degradation. It does not identify whether
the cause is model capacity, task-family repetition, weak group diversity, or
the validation-selection process. The paired group-bootstrap comparisons in
the original report include zero and remain inconclusive.

## Interpretation and next data gate

The recent experiment supports a narrow claim: separate auxiliary losses can
change a shared temporal readout on a one-family simulator corpus. It does not
support the broad cognitive or four-modality claim. The current data has 17
wording variants of one high-level kitchen task, derived simulator stage
labels, 15 validation groups, and an imbalanced action-derived auxiliary
label. That limits what can be learned about broad decision quality even
though there are thousands of windows.

Therefore, the next quality-bearing step is to admit or construct a
**source-diverse, group-independent, semantically validated task set**, with
enough examples for each output target and explicit single-input versus
joint-input controls. Do not respond to this audit by adding model capacity,
reweighting the current auxiliary loss, or tuning the exposed validation.
Keep the frozen VideoPrism readout as the Path A reference and compare a new
source only after its rights, group split, label provenance, and task contract
pass the data gate.

This is still not an audio, image, general text, or natural-world Decision
quality result, and it does not meet the 95–98% aspiration.

## Reproduction

The audit code is [`scripts/audit_robocasa_patha_data_quality.py`](../../scripts/audit_robocasa_patha_data_quality.py).
Its three focused CPU tests pass and Ruff passes. The command reads the fixed
external artifacts and refuses to overwrite its output:

```powershell
python scripts/audit_robocasa_patha_data_quality.py `
  --features C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-videoprism-temporal-features-20261206-attempt-02\frozen-features.npz `
  --feature-metadata C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-videoprism-temporal-features-20261206-attempt-02\run-metadata.json `
  --run-metadata C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-temporal-decision-readouts-20261207-attempt-01\run-metadata.json `
  --training-history C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-temporal-decision-readouts-20261207-attempt-01\training-history.jsonl `
  --output C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-patha-data-quality-audit-20261207-attempt-01\audit.json
```

The feature-cache SHA-256 is
`bcef0a745a5e0047b2f21159d36fa5b9ba0605d942335394a88b2f3b66df9f07`; the
audit output SHA-256 is
`d8e55811efdbaba3d2093f81aa7760ece4141d9808de3650c672f390834fae4b`.
The audit JSON is stored outside Git alongside the source cache and checkpoints.

## Sources and retained records

- [Frozen split and model result](R2_ROBOCASA_STEAM_IN_MICROWAVE_FRESH_SPLIT_20261206.md)
- Frozen feature metadata is retained at
  `C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-videoprism-temporal-features-20261206-attempt-02\run-metadata.json`.
- [Audit script](../../scripts/audit_robocasa_patha_data_quality.py)

No weights, media, or feature cache were added to Git. The source archive,
feature cache, validation predictions, run metadata, and best checkpoints
remain unchanged.
