# RoboCasa fixed saved-prediction ensemble diagnostic — 2026-11-30

## Scope

This is a CPU-only, no-training diagnostic of a fixed 50:50 ensemble of the
preserved `cross_attention_multitask` and `late_fusion_multitask` readouts.
Action and future-state predictions are averaged in both train-normalized and
raw coordinates. The Coffee stage output uses the arithmetic mean of each
model's softmax probabilities; the saved class order was checked to match.
Predictions, targets, sample IDs, and order were checked against the frozen
validation records before aggregation.

The 1,455-row, 57-scene validation set was already used for checkpoint
selection and prior diagnostics. Results are exposed-development diagnostics,
not blind evaluation, not a new test, and not a basis for product promotion.
No model weights were loaded or changed, no training ran, and no GPU was used.

## Results

| Saved-output arm | Macro normalized action MAE ↓ | Macro normalized future-state MAE ↓ | Coffee stage Acc ↑ | Stage NLL ↓ | Stage Brier ↓ | Stage ECE-15 ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Cross-attention multi-task | 0.33587 | 0.22256 | 0.97603 | 0.09791 | 0.03830 | 0.01912 |
| Late-fusion multi-task | 0.34861 | 0.24942 | 0.95320 | 0.22174 | 0.08224 | 0.03953 |
| Fixed 50:50 ensemble | **0.32822** | **0.21649** | 0.96804 | 0.09948 | 0.04697 | 0.01396 |

Action MAE was macro-averaged over the three task workflows. A paired scene
bootstrap of ensemble-minus-arm macro normalized action MAE used 10,000
replicates, seed 17, and all 57 validation scene groups:

| Contrast | Difference | Descriptive 95% percentile interval |
|---|---:|---:|
| Ensemble − cross-attention multi-task | −0.00765 | [−0.01163, −0.00363] |
| Ensemble − late-fusion multi-task | −0.02039 | [−0.02443, −0.01655] |

The fixed ensemble improves the two continuous-output macro point metrics over
both component arms on this validation. Its stage accuracy/NLL/Brier are worse
than cross-attention alone, while ECE is lower. This is not an independent
replication: both component checkpoints were selected on this same validation
set, so ensemble gains are descriptive and may be selection-affected. It also
combines two separate heads and does not create a single unified model or a
supplied-option probability interface.

## Saved-input provenance

- Source training result SHA-256:
  `e2e341ed98c76a8b66b01f419b562e93a9f657805ec270ca5ed6047da53a33c9`
- Cross-attention validation prediction SHA-256:
  `6dac527cfce79f9d0114bd89b6156047cbd1efe8d57721649d4fc463bef5f218`
- Late-fusion validation prediction SHA-256:
  `fa3dcaa7ee7e3a0841c904b7ed891ba69a66fc40e74f699499cfa447dfc5078d`
- Sample records SHA-256:
  `23e0eab66898744ca3a1765f68c0813d0d24e0b30feabcafa7ee36673e8e063d`
- Cross-attention best checkpoint SHA-256:
  `790184eaf6191541f0630ac9bb3cf08bff71b82c10fea36c37d82f9f9ffeae24`
- Late-fusion best checkpoint SHA-256:
  `ab918094457d811bff8626b2371b0bb46284df31c6015ca24bd2caeea08957c7`
- Both saved best-checkpoint file hashes matched their run receipts; stages
  used the same class order: `done`, `place`, `pick`, `execute`.
- Script SHA-256: `5340f43d1cf6ba153e77684138ce5f22d87ecc838ea8cca0724831d3d7162920`.
- Machine result SHA-256:
  `1b83ada9f0cac270057ed57344015d66b148e831fafc7660d1a26e64e0970ba0`.
- The machine result and per-example ensemble predictions are outside Git at
  `D:\CodexArtifacts\pretrained-reuse-r2\robocasa-multitask-fixed-ensemble-20261130-attempt-03\`.

Attempt 01 is retained but superseded because its stage aggregate included
non-Coffee sentinel targets. Attempt 03 correctly limits stage metrics to the
Coffee task and validates the stage-class order. Attempt 02 had the corrected
metrics but preceded the final explicit class-order check.

## Data and task implications

This source has three kitchen workflows, 315 human demonstration episodes,
285 globally grouped scene keys (228 train / 57 validation), no audio, mostly
fixed instructions, and simulator-derived Coffee stages. The companion train
label audit shows sparse/imbalanced action channels; these targets are human
demonstrations, not success labels for arbitrary candidate actions. CLEVR-4's
72,010 checked image labels are internally consistent but are static image
taxonomy targets. Neither dataset supplies synchronized speech, drawing,
action-outcome, and future-prediction supervision for a general multi-output
world representation.

The result supports testing simple prediction averaging as a narrow baseline,
but not adding a large output tree or closed-loop generation. Before another
training run, prioritize more task identities and independently grounded
targets, including scenes where video changes the correct action. Preserve
scene grouping, report target-type/class support, and require input-removal or
counterfactual controls. Keep all validation already used here out of future
checkpoint or loss selection.

## Reproduction

```powershell
python scripts/pretrained_reuse/ensemble_robocasa_saved_predictions.py `
  --artifact-root C:\CodexArtifacts\pretrained-reuse-r2\robocasa-multitask-shared-branches-20261130-attempt-01 `
  --sample-records C:\CodexArtifacts\pretrained-reuse-r2\robocasa-multitask-samples-20261130-attempt-01\records.jsonl `
  --output-dir D:\CodexArtifacts\pretrained-reuse-r2\robocasa-multitask-fixed-ensemble-20261130-attempt-03
```

The runner refuses to overwrite an existing output directory and does not
access the source archive, validation media, or model checkpoints.
