# R2 Perception frozen-feature Path A results (2026-11-30)

## Scope and status

This is a development-only video-plus-text multiple-choice experiment using frozen pretrained features. It does not establish broad decision quality, blind generalization, or audio, image, sensor, or generation quality. The validation set is development data and was used for checkpoint selection. No sealed audit was loaded.

The run completed all five arms at 8,192 optimizer updates (seed 17, batch 128, evaluation every 128 updates). It ran on the local NVIDIA GeForce RTX 3080 Laptop GPU with PyTorch 2.6.0+cu124 / CUDA 12.4. Total reported training time was 306.845 seconds; per-arm peak VRAM was approximately 0.28–0.31 GiB. The output is outside Git at `D:\CodexArtifacts\pretrained-reuse-r2-local\perception-mcqa-path-a-videoprism-20261130-attempt-01`.

## Frozen data and provenance

Perception Test revision `3938d2f1ba3a6b502025741cea4cd73c7b3bdfaf` was used. Frozen train contains 7,392 questions / 1,955 videos (JSONL SHA-256 `d47113712091559b7d8c8f939201ecbb6f5179371bb6b8fae12a8c280f491cf1`). Frozen validation contains 13,994 raw questions / 4,101 videos (JSONL SHA-256 `6b2bf956d5336a8c84f06ad6463668a8e36c26ab364ce689fc961b9d7f758067`). There is no train/validation video identity or media SHA overlap. Three validation rows with duplicate normalized choices were excluded by the fixed rule, leaving 13,991 scored rows; frozen source rows were not changed.

The frozen VideoPrism feature manifest SHA-256 is `191194080b8cd82cb81fd2c8e4d93d141553714bf9f200c0249eaecb9c9900ba`. It contains 6,056 features (1,955 train, 4,101 validation), all receipts passed a CPU replay of key, media hash, file hash, tensor hash, finite-value and `[8,768]` shape checks. Encoder: `google/videoprism-base-f16r288`, revision `be719a406d563b66f0ac969e7c94bab8e997c81a`, checkpoint SHA-256 `61fa62eedbe4f8d4ba76a99a8b79abd0137426a4931c48204ab70446b6411f29`. The completed feature manifest says `resumed=false`, although the run was resumed after an initial Windows permission error; that metadata field is inaccurate and the original artifact is retained unchanged.

Data quality limits remain material: all 132 normalized question templates occur in both splits; a text-pair prior scores 55.11%, and the learned text-only arm scores 55.81%. A prior 42-case visual review yielded 5 clear, 3 probable, 32 uncertain and 2 invalid duplicate-option cases; this is a small diagnostic, not a label accuracy estimate. Validation exposure history is incomplete: 1,159 validation video IDs were previously exposed; 4,101 are treated as development, not blind. Participant/script-level grouping is unknown. Reasoning labels are imbalanced: train descriptive/explanatory/predictive/counterfactual = 6,144/852/247/149; scored validation = 11,502/1,882/317/290.

## Protocol

The effective configuration is preserved in the run's `effective-config.json`; its SHA-256 and all data/feature hashes are in the run artifacts. Seed 17; AdamW; learning rate and weight decay 0.001; cosine schedule over 8,192 updates with 3% linear warmup; no early stopping; random option-order augmentation with target remapping; train-only normalization. Each arm completed 8,192 updates. Validation selection among joint candidates used minimum macro mean reasoning-type NLL (`min_delta=1e-6`, earlier ties win). Text-only is a control; `video_only` is a shuffled option-index/leakage control, not a semantic video-only decision model.

The five arms were text-only (50,049 trainable parameters), video-only control (116,867), pooled video+text (182,785), LSTM dot fusion (282,369), and LSTM cross-attention (348,417). No pretrained encoder, legacy artifact or checkpoint was modified.

## Selected validation results

| Arm | Selected step | Overall accuracy | Overall NLL | Overall Brier | Macro reasoning accuracy | Macro reasoning NLL | Macro Brier | Macro ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Text-only control | 512 | 55.81% | 0.8748 | 0.5417 | 57.22% | 0.9012 | 0.5414 | 0.0572 |
| Video-only shuffled control | 2,176 | 33.92% | 1.0985 | 0.6666 | 33.76% | 1.0978 | 0.6661 | 0.0144 |
| Pooled video+text | 128 | 57.99% | 0.8389 | 0.5093 | 47.91% | 1.0363 | 0.6229 | 0.0789 |
| LSTM dot | 128 | 59.32% | 0.8149 | 0.4948 | 50.03% | 0.9347 | 0.5673 | 0.0553 |
| LSTM cross-attention | 128 | 59.24% | 0.8163 | 0.4957 | 51.87% | 0.9265 | 0.5624 | 0.0474 |

The joint arms improve sample-weighted accuracy over the text-only control, but all have worse macro reasoning accuracy/NLL. Minority-type performance remains weak. Cross-attention accuracy by type is descriptive 60.76%, explanatory 54.14%, predictive 42.90%, counterfactual 49.66%. Do not describe fusion as an across-the-board improvement.

For the selected cross-attention model, replacing video with a group-deranged video lowered macro reasoning accuracy from 51.87% to 49.45% and worsened macro NLL from 0.9265 to 0.9920. A paired video-cluster bootstrap (2,000 resamples, seed 17017) estimated weighted accuracy delta (deranged minus aligned) -7.21 percentage points, 95% interval [-7.87, -6.60]. Most of this signal came from descriptive questions; explanatory, predictive and counterfactual intervals crossed zero. This supports some aligned-video use on this development split, not robust temporal reasoning generally.

## Learning curve and data-first interpretation

All arms completed the budget; best checkpoints were saved separately from final checkpoints and reloaded for evaluation. Text-only validation macro NLL was 0.901 at step 512, then rose to 1.289 by step 8,192 while rolling train CE continued to fall. Fusion arms selected at step 128; by step 8,192 pooled, LSTM dot and LSTM cross validation macro NLL had risen to approximately 6.47, 5.91 and 7.39 respectively, with training CE near zero. This is strong overfitting on the available training corpus. Rolling train metrics are not a fixed-example generalization gap.

An equal-logit mean ensemble of pooled/dot/cross is retained only as a secondary diagnostic; it does not beat the cross-attention arm on macro validation NLL. It is not selected.

**Data-first conclusion:** More architectural search or longer fitting on this same corpus is not the next justified step. Template overlap, highly uncertain labels in the small audit, severe task-type imbalance, incomplete prior-exposure history, and the non-blind development split limit what model comparisons can establish. Next work should prioritize a rights-cleared, independently grouped dataset with adjudicated labels, adequate explanatory/predictive/counterfactual coverage and a source/template exposure ledger. Keep current results as exploratory evidence; do not promote a checkpoint or claim product quality. Audio, image, sensor, shared-Lens and merged-model gates remain unmet.

## Reproduction artifacts

Output directory: `D:\CodexArtifacts\pretrained-reuse-r2-local\perception-mcqa-path-a-videoprism-20261130-attempt-01`.

It contains effective config, excluded row IDs, training history, per-arm best and final checkpoints, per-example validation predictions and summary. Summary SHA-256: `E8C88645432E3437715C790C45613D3C37DAFDF77381732544693AB3603AE8CF`. Large model/data artifacts are intentionally not added to Git. The repository-side Windows manifest path resolver change and regression test are recorded separately in the source diff.
