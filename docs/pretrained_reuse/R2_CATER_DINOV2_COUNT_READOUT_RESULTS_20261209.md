# CATER DINOv2 Count Readout Results — 2026-12-09

## Scope and data quality

This is a narrow development experiment for one video Decision question:
given frozen DINOv2 features for frames 17–23, select the number of distinct
foreground objects visible at CATER frame 24 from the fixed options 0–10. The
label is computed from foreground mask channels 1–10; channel 0 is background.
Frame 24's feature is excluded from the Decision input and is used only as the
future-feature target in one auxiliary-loss arm. The model is not trained to
generate speech, drawings, actions, or sensor outputs.

All 100 pinned TRAIN shards were streamed and verified. The derived split has
31,752 train and 7,612 validation videos, with unique exact video hashes and
zero train/validation hash overlap. Validation contains labels 4–10 with at
least 113 examples per observed label. Train support is highly unequal (486
examples for label 4 and 4,601–5,396 for labels 5–10); labels 0–2 have no
training examples, while label 3 has one training example and no validation
examples. The fixed 11-option output remains intact; no examples or options
were removed. No quality claim is made for labels 0–3. Repository manifests
show no earlier CATER corpus, but exact pixel/content overlap with every
external legacy cache could not be verified.

The frozen encoder is `facebook/dinov2-small@ed25f3a31f01632728cabb09d1542f84ab7b0056`
(22,056,576 parameters; checkpoint SHA-256
`ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1`). It was
run on the local RTX 3080 Laptop GPU using Python 3.11.9, PyTorch 2.6.0+cu124,
CUDA runtime 12.4. Raw media was not persisted. All attempts use seed 17,
AdamW (`lr=1e-3`, `weight_decay=1e-4`), batch 512, and fresh readout
initialization. Attempt 02 is not an optimizer resume.

## Measured comparison

Each metric below is from the validation-NLL-selected checkpoint, except
Attempt 01 linear arms which reached the epoch cap and Attempt 02 mean-linear
which selected its final epoch. Validation has 7,612 examples. Macro accuracy
is the mean recall over validation-present classes 4–10 only.

| Attempt / arm | Epochs run (best) | Trainable params | Accuracy | Macro accuracy | NLL | Brier | ECE-15 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 01 last-frame linear | 200 (200) | 4,235 | 45.90% | 40.02% | 1.2853 | 0.6623 | 0.0987 |
| 01 mean-feature linear | 200 (200) | 4,235 | 47.37% | 41.28% | 1.2608 | 0.6507 | 0.1071 |
| 01 temporal LSTM | 84 (64) | 264,587 | 66.32% | 60.40% | 0.7860 | 0.4558 | 0.0266 |
| 01 LSTM + future-feature loss | 84 (64) | 314,123 | 66.55% | 62.65% | 0.7825 | 0.4530 | 0.0259 |
| 01 fixed equal-probability ensemble | 84 (64/64) | — | 66.61% | 62.07% | 0.7808 | 0.4524 | 0.0297 |
| 02 last-frame linear | 1,000 (999) | 4,235 | 52.72% | 47.52% | 1.0930 | 0.5950 | 0.0805 |
| 02 mean-feature linear | 1,000 (1,000) | 4,235 | 55.53% | 48.64% | 1.0589 | 0.5762 | 0.0979 |
| 02 temporal LSTM | 1,000 (128) | 264,587 | 67.88% | 64.74% | 0.7549 | 0.4376 | 0.0414 |
| 02 LSTM + future-feature loss | 1,000 (107) | 314,123 | 67.30% | 64.29% | 0.7513 | 0.4378 | 0.0204 |
| 02 fixed equal-probability ensemble | 1,000 (128/107) | — | 68.22% | 65.09% | 0.7421 | 0.4324 | 0.0238 |

The LSTM clearly outperformed static readouts on this temporal count task. In
Attempt 02, paired video bootstrap (10,000 resamples, seed 17,001) gave LSTM
minus last-frame accuracy +15.16 percentage points (95% percentile interval
+13.87 to +16.49) and NLL −0.3381 (−0.3560 to −0.3199). LSTM minus mean-feature
accuracy was +12.35 points (+11.14 to +13.58), NLL −0.3041 (−0.3209 to
−0.2875). These are validation-based, selection-exposed diagnostics, not
blind-audit confidence intervals.

The auxiliary future-feature prediction objective did not show a clear
Decision-task gain over the plain LSTM in Attempt 02: accuracy difference
−0.58 points (95% interval −1.25 to +0.08), NLL difference −0.0035
(−0.0102 to +0.0033). The initial eight-batch shared-gradient cosine averaged
+0.146, which is only a local optimization diagnostic and does not establish
useful task specialization. The fixed equal-probability ensemble scored 68.22%
accuracy and 0.7421 NLL; because its component checkpoints and comparison were
selected using the same validation set, this is exploratory and not an
independent ensemble win.

## Learning curve and overfitting

Attempt 01 stopped its recurrent arms at epoch 84 after the best checkpoint at
64, while training CE continued to fall. The longer Attempt 02 moved the best
Decision LSTM checkpoint to epoch 128 and the auxiliary arm to epoch 107.
Thus the short run would have missed later validation improvement on this
seed and task. However, at epoch 1,000 both recurrent arms had near-zero train
CE and severe validation deterioration: the plain LSTM ended at 61.17%
accuracy, NLL 4.0291, Brier 0.7250, ECE 0.3466; the auxiliary arm ended at
62.15%, NLL 3.5283, Brier 0.6970, ECE 0.3337. Best and final checkpoints are
separate. Longer training improved the selected checkpoint modestly but
strongly overfit at the final checkpoint; this is evidence against treating a
larger epoch budget as an automatic quality improvement.

The linear arms' validation NLL kept improving through 1,000 epochs, so their
learning curves did not establish a plateau. This is not evidence that further
training will generalize. No further seed or epoch extension was run.

## Compute and reproducibility

| Attempt | Start–finish UTC | Elapsed | Peak CUDA allocation | Feature/cache source |
|---|---|---:|---:|---|
| 01 | 2026-12-08 20:08:45–20:10:50 | 120.1 s | 128,764,928 bytes | pinned extraction metadata SHA-256 `0557350b773cf62d24a224cfc485e0cdea0318075410c718adc7af4d66351ffa` |
| 02 | 2026-12-08 20:14:44–20:29:39 | 889.6 s | 128,764,928 bytes | same frozen features and validation IDs |

Attempt 02 output is external to Git at
`C:\CodexArtifacts\pretrained-reuse-r2-local\cater-count-dinov2-readouts-20261209-attempt-02`.
Its effective-config SHA-256 is
`5135c4782a1e66bca89edbfcd6a8a6c55944a5560dd1b684a9075e7d79c0451a`, code
SHA-256 `b6a72d08a4f95d5c0c0cf220ae4fd87dbed3c1cadce80c88f6f20b57fa3de857`,
training-results SHA-256
`47384b287907a64be0b50a6ef304a26f27d68dba5da7206eac0645b902c7663c`, and
validation-predictions SHA-256
`3ebead1cb18d87251a9927042816f840504b0cadb29f4af72a540a7db3856402`.
The per-file checkpoint hashes are in that run's `artifact-hashes.json`.
Attempt 01 results SHA-256 is
`10bb6349aa1a69d270ad30566dd0f0e006530dc5659083d72502a934e787b123`.
Full curves, per-class metrics and per-example predictions remain in the
external run directories; model weights and media are intentionally not
committed.

## Interpretation and next data gate

This experiment supports reusing a pretrained visual representation with a
small temporal Decision readout for this specific synthetic-video object-count
question. It does **not** test multimodal fusion, arbitrary video reasoning,
human video, or the product's text/image/audio/video target. It is not evidence
for 95–98% quality. The observed validation accuracy is below 70%, and rare or
unsupported choices remain a data limitation.

The data lesson is concrete: before adding more branches or losses, obtain a
task distribution with adequate support for every option, verify labels against
the underlying assets, and evaluate on source-grouped validation plus an
untouched audit. Future auxiliary outputs should use real, aligned targets and
must show a paired gain on the primary Decision task; the current future-feature
loss did not. Do not infer generalization from synthetic CATER counts alone.

The official TEST payload and sealed audit were not opened. No existing
Teacher, v1/v2 artifact, worktree, checkpoint, or live external training
process was modified. At the time of the read-only process check, a separate
Orbitune Python process owned the GPU; no new GPU job was started afterward.
