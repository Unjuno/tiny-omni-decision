# EgoViz shared-world-state and auxiliary-loss pilot — 2026-11-29

## Decision

This is a **CPU-only engineering diagnostic**, not an admitted product-quality
result. The fixed logit ensemble of a late-fusion head and a cross-attention
head was the strongest of the tested readouts, but its NLL and Brier score were
worse than a uniform four-choice predictor. Cross-attention alone lost to late
fusion. Adding a future-IMU regression loss to the shared visual projection did
not consistently improve the decision head or the future prediction baseline.
Do not promote this architecture or call the result multimodal action
understanding. R2-M remains open.

The source is the existing EgoViz-120 cache. Its publisher declares CC BY 4.0,
but this project keeps the source **REVIEW / not admitted for quality claims**:
activity labels are model-generated rather than human-verified, the 48
`group_id`s are capture sessions rather than verified independent people, and
the existing merged cache does not record the exact pretrained checkpoint
revisions that produced its feature arrays. No new media was acquired. The
exposed 307-row development split was not used for fitting or scoring; only
677 paired rows from the source-train sessions were passed to the readout.

## Question and fixed comparison

The engineering question was whether differently supervised outputs help a
shared representation: a four-choice video-to-IMU timestamp match at inference,
plus an auxiliary prediction of the next measured IMU window during training.
The auxiliary head is discarded at inference. A late-fusion vs cross-attention
comparison and a fixed 0.5/0.5 logit ensemble were included.

All three trained heads used seed 17, four-fold stratified group CV, 12 epochs,
batch size 32, AdamW (`lr=0.001`, `weight_decay=0.0001`), gradient clipping at
1.0, and the same train rows. Each of the 48 source-train capture sessions was
held out in exactly one fold; folds held out 12 sessions each. Per-fold
training sizes were 505–509; validation sizes were 168–172. Feature and target
normalization statistics were fitted on each fold's training rows only.

Each fold/model fit made 192 optimizer updates (16 minibatches × 12 epochs),
for 2,304 updates total across the three heads and four folds. Each model saw
all 677 unique examples in three training folds and once in its held-out fold;
training-row presentations were therefore repeated across folds by design.
There was no best-checkpoint selection, early stopping, or training-loss curve;
the fixed 12-epoch endpoint was evaluated. The ordered 677 sample-ID hash is
`e40aeb24e3f1832b8f8bb54b5ae79fec17ed51bc5309381111545cafd07d5b32`.

| Readout | Trainable parameters | Objective |
| --- | ---: | --- |
| Late fusion | 112,961 | four-choice cross-entropy |
| Shared cross-attention | 129,601 | four-choice cross-entropy |
| Cross-attention + future IMU output | 210,337 | cross-entropy + `0.2 ×` standardized next-window MSE |
| Fixed logit ensemble | no additional fit | mean of late-fusion and cross-attention logits |

The auxiliary coefficient 0.2 was a single fixed pilot value, not tuned or
scale-balanced across tasks; this result only describes that setting.

Each video input had 8 cached tokens of width 768. Each of the four candidate
IMU inputs had 96 cached tokens of width 512. The cross-attention head used a
64-wide, four-head attention block. The prediction head regressed a standardized
6 × 128 raw IMU window from the shared projected visual state. No model weights
were written; the full out-of-fold predictions were retained.

## Results

All figures are from the same 677 out-of-fold predictions. A uniform predictor
has expected accuracy 25%, NLL `ln(4)=1.3863`, and Brier 0.75.

| Readout | Accuracy | NLL | Brier | ECE-15 | Mean confidence |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uniform reference | 25.00% | 1.3863 | 0.7500 | 0.0000 | 0.2500 |
| Late fusion | 41.80% | 3.1182 | 0.9478 | 0.3963 | 0.8143 |
| Cross-attention | 35.01% | 3.1791 | 0.9853 | 0.4144 | 0.7613 |
| Cross-attention + future-IMU loss | 36.63% | 3.1507 | 0.9546 | 0.3976 | 0.7639 |
| Fixed late + cross-attention logit ensemble | 41.06% | 2.7332 | 0.9218 | 0.3748 | 0.7770 |

The models beat four-choice chance in Accuracy but are severely overconfident:
every learned readout has worse NLL and Brier than uniform. The ensemble has
better NLL than either member, yet still has NLL 2.73 versus 1.39 for uniform.
This is not calibrated Decision quality.

Paired bootstrap resampled source groups (10,000 replicates, seed 17,
percentile 95% intervals). With only 48 capture sessions and unknown
participant independence, all intervals are low-power.

| Paired difference (right − left) | Accuracy | NLL |
| --- | --- | --- |
| Cross-attention − late fusion | −6.81 pp [−10.71, −2.96] | +0.068 [−0.357, +0.510] |
| Cross-attention + auxiliary − cross-attention | +1.64 pp [−2.11, +5.20] | −0.042 [−0.383, +0.329] |
| Fixed ensemble − cross-attention | +6.05 pp [+2.94, +9.24] | −0.455 [−0.731, −0.207] |

The auxiliary future-window MSE, on the fold's training-standardized target,
was 0.816, 1.475, 0.847 and 1.119. A zero-valued prediction scored 0.874,
1.399, 0.843 and 1.095 on those same folds (mean 1.053). The learned predictor
did not improve this baseline consistently; its mean MSE was 1.064. No
gradient-conflict measurement or PCGrad run was done.

## Data and integrity

The train-only future-window audit paired 677 of 773 rows. The 96 excluded
rows had no following train window. All 677 current windows and future windows
were unique, and each pair remained in the same `chunk_id`, capture session,
and source-train split. The future 2-second window starts at the current
2-second interval end and never occurs among the current four candidates. The
paired set covers 48 unique chunks across 48 capture sessions.

Hashes:

| Input/artifact | SHA-256 |
| --- | --- |
| `train-samples.jsonl` | `9e108f5d5ba2c756321c96b4ab47a0a387b146883367066499db7eea214d8245` |
| `imu-windows.npy` | `26e31282046ec47ff358ba0c18d1e46650fb78d03868186ff239b43f8f206554` |
| `video-features.npz` | `17b14afdfef6255a11662cd5989732ef4a15a11bdea737f4b8582f233dc9b28c` |
| `sensor-features.npz` | `4c2201b13403ce5f395591b876fdd78ae9b3a99cff7898556eaa3694f28af431` |
| Pair audit JSON consumed by the model run | `5c173e1d04e9dad833f28b277188c3a991ba40596451be99bd4c349647b97ca5` |
| Pair content hash | `056ec3ba9d75d5a70e51862956c7e96ed009a247506e2a939aa76dc06c5ff45d` |
| Hardened train-only re-audit JSON | `69aa6dfcc847ad963e240802929ca94366851b75956c1e81d867d90ec10f8012` |
| Out-of-fold result JSON | `18eac223f1a9d40037db7fe012fd01f3f6ec48e7de981cb0398cc1d8558e9152` |

For the valid run, the feature loader materialized 677 train video rows and 773
sensor windows needed by the train candidates/future targets. It streamed and
discarded non-selected NPZ rows without constructing their NumPy feature
tensors. The development feature rows materialized count is zero. No
development labels, sealed audit, media, or pretrained checkpoint were loaded
or scored.

Access nuance: the initial pair-audit script used by the model run called a
finite-value check over the entire shared 1,080-window raw IMU array. That scan
read development-associated sensor values for validation only, although no
development labels or examples entered pairing, fitting, or scoring. Do not
describe the original audit as having zero development-side raw-data access.
The hardened audit script now checks finiteness only for current/future
windows referenced by source-train rows. Its separate re-audit produced the
same pair-content hash (`056ec3…`) and 677 pairs. The model run used the earlier
JSON file, whose exact hash is listed above.

The cached feature archive's exact encoder checkpoint revisions and licenses
are not recoverable from the merged cache report alone (`runner_sha256` is
present, exact source model revisions are not). Therefore this run does not
qualify as a reproducible pinned-checkpoint reuse result and cannot support a
complete resident-parameter or package-size claim.

This grouped CV is also not a blind evaluation: the same train cache was used
in historical EgoViz readout fits, and the architecture question was motivated
by previously observed development behavior. Group separation prevents
within-run train/validation leakage, but it cannot erase that history or turn
the synthetic timestamp-matching target into a trusted natural Decision label.

## Execution record

- Source branch/commit: `codex/r2-egoviz-future-imu-20261129`,
  `583853d6bea34f3da424c8b8e7adfcd8e8e84af6`.
- Runner SHA-256 at model-run time: `audit_egoviz_future_imu_pairs.py`
  `2175c6c4878df0bf156ffed4ce9b95046a872444967fbdddf7630b0a6d03d602`;
  `fit_egoviz_fusion_auxiliary_cv.py`
  `c050338c3095851c533a56c646ec834f5ba4c93a054c5c61d83c02c4e8687996`.
- The hardened train-only pair-audit runner is now
  `3c047b70e0101dd0eca242064ea0afac7f934705884747a17abdfa56967121e9`.
- Valid command: `python scripts/fit_egoviz_fusion_auxiliary_cv.py --train
  C:\CodexArtifacts\egoviz-train-coverage-merged-20261030-attempt-01\train-samples.jsonl
  --imu-windows C:\CodexArtifacts\egoviz-train-coverage-merged-20261030-attempt-01\imu-windows.npy
  --video-features C:\CodexArtifacts\egoviz-train-coverage-merged-20261030-attempt-01\video-features.npz
  --sensor-features C:\CodexArtifacts\egoviz-train-coverage-merged-20261030-attempt-01\sensor-features.npz
  --future-pairs C:\CodexArtifacts\egoviz-future-imu-audit-20261129-attempt-01\future-imu-pairs.json
  --output C:\CodexArtifacts\egoviz-fusion-aux-cv-20261129-attempt-03\fusion-aux-cv.json
  --epochs 12`.
- Environment: Windows, Python 3.11, PyTorch 2.6.0+cu124, CPU-only, 4 CPU
  threads. No CUDA operation, GPU allocation, cloud compute or paid service.
  Wall time was 50.62 seconds. No VRAM or model-load runtime is claimed.
- The first attempt was safely stopped when review found it had materialized
  all feature rows before filtering train IDs; no metrics were used. The second
  attempt completed fitting but strict JSON serialization rejected `NaN` for
  non-applicable future MSE; its 1,153-byte partial JSON is preserved at
  `C:\CodexArtifacts\egoviz-fusion-aux-cv-20261129-attempt-02\fusion-aux-cv.json`
  (SHA-256 `019746b8fb8c53770cfd699eddd169aae7dca1b159a25d7191d16a73991d8f3f`)
  and was not used. The third attempt corrected the loader and used JSON `null`;
  its new output is outside Git. Neither failed attempt overwrote inputs or
  prior artifacts.

## Conclusion and next gate

This result does **not** support adding the tested cross-attention block or
future-IMU output to Path A. The fixed ensemble improves calibration relative
to cross-attention alone but remains much worse than uniform probabilities.
The auxiliary task does not show a dependable benefit. The dominant blockers
are data quality/task admission and missing feature-checkpoint provenance, not
evidence that a larger or more complex fusion layer is needed. Keep all R2-M
product and R4 gates open. A next measured quality study needs trusted target
labels, verified independent source identities, exact pretrained feature
checkpoint revisions/licenses, and a frozen source-disjoint validation set.
