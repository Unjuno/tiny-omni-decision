# RoboCasa 4-second frozen-video prediction: scene-grouped CV (2026-12-01)

## Decision

The 4-second target has real temporal variation, but this small learned
predictor did **not** beat copying the current frozen DINO feature. The
video+state+instruction model was modestly better than the matched video-only
input arm, yet both learned arms were worse than persistence on both
sample-weighted and macro-task MSE. Do not add this future-feature branch to a
Decision model on the strength of the target-support audit alone.

This tests latent prediction only. It is not option-choice Accuracy, task
success, or general Omni quality. The fixed Y-direction choice label was
excluded because the separate [task-semantics audit](R2_ROBOCASA_ACTION_OPTION_TASK_SEMANTICS_20261201.md)
showed that it is constant for NavigateKitchen and semantically mismatched
across the four workflows.

## Data and leakage controls

- Source: `robocasa/robocasa@e1e5355827e76b937255d252d053017e9a225bbd`, whose
  pinned repository declares CC BY 4.0 for these datasets. This fit used only
  already cached, frozen TRAIN features and targets.
- The 4-second pair is an exact +80-frame join at 20 Hz, within the same task,
  episode, layout/style scene group, and TRAIN split.
- 7,600 pairs span 364 distinct scene groups and 400 task/episode assets:
  CloseBlenderLid 814 pairs / 82 groups / 82 episodes; LoadDishwasher 2,706 /
  78 / 79; NavigateKitchen 412 / 154 / 160; StirVegetables 3,668 / 76 / 79.
- Five deterministic outer folds partition all 364 scene groups. Each outer
  fold is evaluated once and never used for checkpoint selection. The other
  groups are divided into inner-train and inner-validation groups; checkpoint
  selection and normalization use inner-train/validation only.
- The compressed feature/target NPZ containers also include the previously
  exposed development-validation rows. Loading them materializes those
  arrays, but the data loader parses TRAIN records only and indexes only TRAIN
  rows for fitting, metrics, and fold construction. No validation value was
  summarized or selected on; no sealed audit was opened.

## Fixed comparison

Both learned arms use the same 284,608-parameter readout: video and proprioceptive
LSTMs, a text projection, two shared latent queries, cross-attention, a
feed-forward block, and a 768-D future DINO prediction head. Encoders and
features are frozen. The arms are video-only and video+state+instruction.
Inputs and target are normalized using each fold's inner-train rows only.

Baselines, computed using that same fold's target normalization:

- Persistence: copy the current DINO feature.
- Training mean: predict the training mean.
- Linear extrapolation: extend the last one-second DINO feature change four
  times. This baseline is unstable on these features and is reported as a
  diagnostic, not used for selection.

Seed 17; AdamW, learning rate `1e-3`, weight decay `1e-4`, batch size 128;
maximum 50 epochs, patience 8, `min_delta=1e-4`. The selected checkpoint is
minimum inner-validation normalized MSE. The CUDA run used
`CUBLAS_WORKSPACE_CONFIG=:4096:8` and deterministic algorithms.

## Outer-fold results

Normalized MSE, lower is better. Main comparison reports both sample-weighted
and equal-weight macro-task means.

| Arm / baseline | CloseBlenderLid | LoadDishwasher | NavigateKitchen | StirVegetables | Macro task | Sample weighted |
|---|---:|---:|---:|---:|---:|---:|
| Persistence | 0.467 | **0.251** | 2.320 | **0.461** | 0.875 | **0.488** |
| Training mean | 1.274 | 1.313 | 1.644 | 0.834 | 1.266 | 1.096 |
| Linear extrapolation | 85.882 | 39.174 | 654.190 | 67.883 | 211.782 | 91.373 |
| Video-only learned | 0.563 | 0.681 | 1.316 | 0.573 | 0.783 | 0.651 |
| Video+state+instruction learned | 0.537 | 0.663 | **1.050** | 0.584 | 0.708 | 0.632 |

The full-input arm improves on video-only in three tasks and slightly worsens
StirVegetables; the aggregate gain does not make either learned arm beat
persistence. Relative to
persistence, video+state+instruction is worse by 0.1842 sample-weighted MSE
(paired scene-bootstrap 95% CI 0.1586 to 0.2099) and by 0.0386 macro-task MSE
(task-balanced scene-bootstrap 95% CI 0.0187 to 0.0591). The task-balanced
comparison of video+state+instruction versus video-only favors the full-input
arm by 0.0317 (95% CI −0.0397 to −0.0237); the sample-weighted difference is
−0.0069 (95% CI −0.0137 to −0.0002). State and instruction were added
together, so this run cannot attribute that difference to either one alone.

Uncertainty uses 2,000 paired scene-group bootstrap replicates, seed 17.
Sample-weighted intervals resample the 364 groups and pool rows. Macro-task
intervals give each of the four tasks equal weight and condition bootstrap
draws on retaining at least one group from each task. This is one seed on one
development dataset; it is not an independent publisher test.

## Training, integrity, and cost

- Each fold trained 5 epochs before the selected checkpoint; runs continued
  12–13 epochs until the fixed patience rule stopped them. Selected train to
  inner-validation MSE gaps were 0.086–0.191 for video-only and 0.138–0.213
  for video+state+instruction.
- Across folds, video-only used 2,709 optimizer updates and 344,574 sample
  presentations (125,806 through selected checkpoints). The full-input arm
  used 2,752 updates and 350,049 presentations (131,281 through selected
  checkpoints). All 7,600 unique pair IDs entered an inner-training fold.
- Five outer folds × two arms produced 10 best checkpoints. The runner reloads
  each checkpoint on CUDA and aborts before writing that arm's training
  history if its predictions differ by more than `1e-7`; all ten histories
  exist. An independent CPU reload also ran. CPU-vs-CUDA output differences
  were 0.00106–0.00171 max absolute, so cross-device predictions are not
  claimed bit-identical.
- Hardware: local NVIDIA RTX 3080 Laptop GPU, 16 GiB; Python 3.11.9,
  PyTorch 2.6.0+cu124, NumPy 2.4.6. The effective config observed 16.0 GB free
  VRAM before training. **Peak VRAM was not recorded**: the training completed
  its five folds and OOF predictions, then a summary-key typo prevented the
  peak counters from being serialized. Finalization was reconstructed from
  saved fold histories, checkpoints, normalizers, and OOF predictions; no
  training was repeated. Artifact-window time from effective-config creation
  through OOF prediction write was 72.4 seconds; this excludes input loading
  and final integrity replay. Paid compute: $0.
- Attempt 01 stopped before the first forward because PyTorch required the
  deterministic CUBLAS environment variable. It wrote only its config/split
  manifest and no checkpoint. Attempt 02 used the explicit variable above;
  all training completed. Its metadata assembly then hit a pluralization typo
  after saving all results. The post-hoc finalizer corrected the summary and
  verified fold partitions, train-only normalizers, checkpoint identities,
  OOF coverage, and saved predictions.

## Interpretation and next gate

The train-only target-support audit was right that 4 seconds contains more
change, but change is not enough: the learned representations did not improve
on persistence for three of four workflows and lost on the pooled sample
metric. The modest relative gain from adding state and instruction does not
rescue future DINO prediction. Treat this auxiliary target as **not supported
for expansion within this experiment**, not as evidence that pretrained
representations or temporal models cannot work.

The next data gate should prioritize synchronized examples with task-relevant,
non-persistent outcomes and one consistent label contract (or report tasks
separately). Keep the persistence and metadata baselines, and do not reuse the
previous development validation or the opened target-human archive to select
another model. No action Decision, audio branch, product package, or parameter
compression was tested here.

## Reproduction and artifacts

Training command (attempt 02):

```powershell
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
python -m scripts.pretrained_reuse.fit_robocasa_four_second_group_cv `
  --samples C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-expanded-stage-samples-20261201-attempt-01 `
  --features C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-expanded-stage-frozen-features-20261201-attempt-01 `
  --output C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-four-second-group-cv-20261201-attempt-02 `
  --device cuda
```

All large output remains outside Git at
`C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-four-second-group-cv-20261201-attempt-02\`.
The effective config, deterministic outer-fold index, five fold normalizers,
ten best checkpoints, per-fold histories, OOF predictions, run metadata, and
integrity validation are preserved there. SHA-256 values are recorded in
`manifests/pretrained_reuse/robocasa-four-second-group-cv-20261201.json`.
