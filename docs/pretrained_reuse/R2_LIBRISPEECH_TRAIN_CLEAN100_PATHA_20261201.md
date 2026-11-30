# LibriSpeech train-clean-100 Path A — 2026-12-01

## Result and scope

This is one seed-17 frozen-feature Path A Decision experiment for **four-way
exact transcript matching** on 16 kHz read-audiobook speech. It reuses frozen
Whisper-tiny audio features and frozen MiniLM-L3 candidate-text features, and
trains a 344,321-parameter option scorer. It is not a test of speech
understanding in general, a generative JSON interface, visual/video/sensor
quality, or a multi-output shared-latent architecture.

The official OpenSLR SLR12 page identifies LibriSpeech as a 1,000-hour read
English speech corpus and lists the license as CC BY 4.0; train-clean-100 is
the 6.3 GB, 100-hour training subset. The specific local archive was pinned by
SHA-256 and official MD5 before the run. [OpenSLR SLR12](https://www.openslr.org/12/)

| Validation condition (n=3,467 each) | Accuracy | NLL | Brier | ECE-15 | Mean confidence |
|---|---:|---:|---:|---:|---:|
| Joint audio+text, random distractors | 96.13% | 0.1108 | 0.0596 | 0.0140 | 0.9743 |
| Joint audio+text, hard distractors | 92.21% | 0.2213 | 0.1176 | 0.0306 | 0.9504 |
| Text-only fit, random distractors | 25.56% | 1.3964 | 0.7549 | 0.0388 | 0.2943 |
| Text-only fit, hard distractors | 33.37% | 1.3560 | 0.7350 | 0.0430 | 0.2927 |
| Joint checkpoint, zero audio, random | 26.36% | 6.5815 | 1.2952 | 0.6082 | 0.8716 |
| Joint checkpoint, zero audio, hard | 28.73% | 4.7499 | 1.2244 | 0.5684 | 0.8556 |
| Joint checkpoint, utterance-shuffled audio, random | 49.32% | 3.6075 | 0.8764 | 0.4040 | 0.8972 |
| Joint checkpoint, utterance-shuffled audio, hard | 46.96% | 3.2267 | 0.9036 | 0.4124 | 0.8797 |

The utterance-shuffled audio control cyclically assigns each validation target
the audio feature from another target utterance. It is not speaker-disjoint:
the replacement may come from the same speaker or chapter. It can still choose
the right transcript on some rows, but its very poor NLL/ECE shows severe
miscalibration when the utterance no longer matches the candidate set. Zeroing
audio drops Accuracy near the 25% four-choice chance level and sharply worsens
NLL. This supports audio dependence on this task; it does not prove broad
multimodal reasoning.

Paired bootstrap resampled 50 validation speakers (2,000 replicates, seed 17).
Joint minus text-only Accuracy intervals were +67.5 to +73.8 percentage points
for random distractors and +55.7 to +61.8 points for hard distractors. Joint
minus zero-audio Accuracy intervals were +66.2 to +73.6 and +60.0 to +66.9
points, respectively. These are development-set contrasts after validation
checkpoint selection, not blind estimates.

The random-distractor condition clears 95% on this exact task. The harder
phonetic/lexical/length condition reaches 92.21%, below the 95–98% aspiration.
This does not close the four-modality target: no image, video, or sensor metric
is measured here.

## Data and integrity

- Source: OpenSLR SLR12 `train-clean-100.tar.gz`, 6,387,309,499 bytes;
  SHA-256 `d4ddd1d5a6ab303066f14971d768ee43278a5f2a0aa43dc716b0e64ecbbbf6e2`;
  official MD5 `2a93770f6d5c6c964bc36631d331a522`.
- Revision pin: `3130b726e566ad4eae520d028ef53e5ffd4459b2`, the repository's
  content-derived SHA-1 recipe for the static OpenSLR archive.
- The prepared frozen split contains 13,902 task train utterances from 201
  speakers / 459 chapters and 3,467 validation utterances from 50 speakers /
  126 chapters. Every task utterance is a unique audio asset and unique
  normalized target transcript.
- Split seed 17; speakers, `(speaker, chapter)` pairs, audio assets, and
  normalized target content have zero train/validation overlap. Every target
  and all six distractors resolve to the pinned transcript table and the same
  split. All 17,369 referenced FLAC media files exist in the immutable source
  archive; the runner extracts them by archive member name and ignores the
  prepared JSONL's relocated absolute D-drive paths.
- Each question is evaluated with two fixed option sets: three random
  distractors and three source-grounded phonetic/lexical/length hard
  distractors. Conditions are balanced as separate training examples. No
  repeated sampling or cross-split distractor is used.
- Source preparation reported 28,539 raw transcript rows, 17,706 valid
  phonemized rows, 10,833 CMUdict OOV exclusions, 2 duplicate normalized
  transcripts, and 41 train / 14 validation targets excluded for insufficient
  hard negatives. The experiment used 13,902 / 3,467 complete paired-condition
  examples.
- Dev-clean, test-clean, and the sealed audit were not read by this run. A
  separate historical transfer report used existing dev-clean predictions;
  that exposed benchmark is not used for this fit or checkpoint selection.

Four prepared task files were rehashed against the saved preflight receipt
before training. The full CPU integrity gate and its mutation tests live in
`scripts/pretrained_reuse/librispeech_train_clean100_data.py` and
`tests/test_librispeech_train_clean100_data.py`.

## Model, fit, and reproducibility

- Base features: OpenAI Whisper-tiny (`169d4a4341b33bc18d8881c4b69c2e104e1cc0af`,
  37,760,640 parameters, weights SHA-256
  `7ebd0e69e78190ffe1438491fa05cc1f5c1aa3a4c4db3bc1723adbb551ea2395`) and
  MiniLM-L3 (`4ca70771034acceecb2e72475f72050fcdde4ddc`, 17,389,824
  parameters, weights SHA-256
  `cf1e4e2d420c664973037c3c73125d7a8fc69952495093ef8f50596f8943a433`). Both
  encoders were frozen. Existing bundle readout weights were not loaded.
- Readout: 344,321 trainable parameters; new random initialization, seed 17;
  AdamW, LR `1e-3`, weight decay `1e-4`, cross-entropy plus `0.2 * Brier`,
  40-epoch cap, patience 8, `min_delta=1e-4`.
- Checkpoint selection: lowest mean validation group NLL across random and
  hard conditions with the existing `min_delta`; no temperature fitting or
  post-hoc calibration. Joint selected epoch 11; text-only selected epoch 7.
- Joint ran 19 epochs / 8,265 optimizer updates; text-only ran 15 epochs /
  6,525 updates. Each epoch consumed all 13,902 unique train utterances once
  per condition (27,804 task rows). Best and early-stopping endpoints were
  kept separately in the run/recovery directories.
- The selected joint checkpoint's training CE fell from 0.8447 at epoch 1 to
  0.0023 at epoch 11 and 0.0003 at epoch 19, while validation macro NLL
  reached 0.1660 at epoch 11 and then rose to 0.1848. This is clear overfit
  after the selected point; the last checkpoint was not selected.
- The original GPU run completed fitting and wrote both best checkpoints and
  all three feature caches. Its final report then failed because the speaker
  bootstrap requested `ece` while the shared metric helper returns `ece_15`.
  No model/data/config change was made. A separate same-seed replay trained
  from those frozen feature caches and reproduced both original selected
  checkpoint SHA-256s exactly. The replay restored epoch histories, verified
  checkpoint reload parity, generated per-example predictions, and completed
  the bootstrap/report. Treat that replay only as deterministic artifact
  recovery, not an additional model-selection trial.

### Learning curve

The table reports weighted train CE and validation macro NLL. Train CE is a
rolling in-sample metric, not a fixed-example generalization estimate.

| Arm | Epoch | Train CE | Validation macro NLL | Cumulative updates |
|---|---:|---:|---:|---:|
| Joint | 1 | 0.844718 | 0.472807 | 435 |
| Joint | 2 | 0.297749 | 0.308894 | 870 |
| Joint | 3 | 0.161603 | 0.250760 | 1,305 |
| Joint | 4 | 0.092570 | 0.236381 | 1,740 |
| Joint | 5 | 0.053203 | 0.208641 | 2,175 |
| Joint | 6 | 0.033336 | 0.211489 | 2,610 |
| Joint | 7 | 0.024543 | 0.182818 | 3,045 |
| Joint | 8 | 0.012128 | 0.174685 | 3,480 |
| Joint | 9 | 0.006134 | 0.172783 | 3,915 |
| Joint | 10 | 0.003652 | 0.170127 | 4,350 |
| Joint | **11 selected** | **0.002307** | **0.166033** | **4,785** |
| Joint | 12 | 0.001688 | 0.171894 | 5,220 |
| Joint | 13 | 0.001286 | 0.172900 | 5,655 |
| Joint | 14 | 0.001006 | 0.174195 | 6,090 |
| Joint | 15 | 0.000767 | 0.179565 | 6,525 |
| Joint | 16 | 0.000603 | 0.177285 | 6,960 |
| Joint | 17 | 0.000479 | 0.178433 | 7,395 |
| Joint | 18 | 0.000369 | 0.180798 | 7,830 |
| Joint | 19 stopped | 0.000286 | 0.184844 | 8,265 |
| Text-only | 1 | 1.383867 | 1.378965 | 435 |
| Text-only | 2 | 1.379203 | 1.377353 | 870 |
| Text-only | 3 | 1.377611 | 1.376604 | 1,305 |
| Text-only | 4 | 1.376612 | 1.376633 | 1,740 |
| Text-only | 5 | 1.375646 | 1.377364 | 2,175 |
| Text-only | 6 | 1.375085 | 1.377632 | 2,610 |
| Text-only | **7 selected** | **1.374640** | **1.376223** | **3,045** |
| Text-only | 8 | 1.374022 | 1.376759 | 3,480 |
| Text-only | 9 | 1.373751 | 1.376851 | 3,915 |
| Text-only | 10 | 1.373487 | 1.376376 | 4,350 |
| Text-only | 11 | 1.373248 | 1.376158 | 4,785 |
| Text-only | 12 | 1.373175 | 1.376856 | 5,220 |
| Text-only | 13 | 1.373179 | 1.376159 | 5,655 |
| Text-only | 14 | 1.372660 | 1.378692 | 6,090 |
| Text-only | 15 stopped | 1.372667 | 1.376879 | 6,525 |

## Runtime and artifact locations

- Runtime: Python 3.11.9, PyTorch 2.6.0+cu124, CUDA 12.4, Transformers
  5.6.2, PyAV 18.1.0; Windows; NVIDIA RTX 3080 Laptop, 16 GiB. In the
  pre-run snapshot, 7.9 GiB was free while another job was active. After this
  job started, observed GPU usage fell to 609 MiB, consistent with that other
  job yielding. The matching model-load smoke peaked at 377,683,968 allocated
  bytes. The exact full-run peak allocator counter was not persisted because
  finalization failed; do not cite the smoke peak as the full-run peak.
- The training runner logged 13,902 train utterances in about 263 seconds and
  3,467 validation utterances in about 68 seconds for frozen Whisper
  extraction. The same-seed readout recovery replay took 87.45 seconds. The
  exact wall-time endpoints for the original run were not persisted; artifact
  timestamps bracket the write from 06:54:37 to 07:01:23 JST, plus final
  evaluation/failure. Cloud cost: $0.
- Total model parameters: 55,494,785 (37,760,640 Whisper + 17,389,824 MiniLM
  + 344,321 readout), below the provisional 200M parameter ceiling. The
  existing unquantized runtime bundle is about 227.1 MB; quantization and
  package reduction were not part of this experiment, so the provisional
  200 MB package target is not met.
- Original run: `C:\CodexArtifacts\pretrained-reuse-r2-active\librispeech-train-clean-100-patha-20261201-attempt-01`.
- Deterministic recovery/evaluation: `C:\CodexArtifacts\pretrained-reuse-r2-active\librispeech-train-clean-100-patha-20261201-recovery-attempt-01`.
- The recovery directory contains full per-epoch history, every validation
  ID/target/prediction/probability for joint, text-only, zero-audio, and
  utterance-shuffled interventions, selected weights, and SHA-256s. No model
  weights, media, or feature caches were added to Git.
- The original prediction JSONL's utterance-shuffle arm was mislabeled
  `joint_speaker_shuffled_audio`. Preserve it; use
  `validation-predictions-utterance-shuffled-label-correction.jsonl` for the
  corrected label. The correction renames 6,934 rows only; values/order are
  unchanged and all 27,736 rows pass identity/options/probability integrity.
  The intervention itself cycles by target utterance and may preserve speaker
  or chapter identity.

## Decision and remaining gates

This is strong, data-backed evidence that a small trainable scorer over frozen
pretrained audio/text features can learn a specific transcript-choice task,
and the zero-audio comparison shows the sound matters for these labels. Hard
distractors remain below 95%, and the strong train/validation gap indicates
overfitting. The task is clean audiobook transcription, not open-ended audio
reasoning. This result does not justify an image/video branch, a universal
multi-output world model, a shared-lens merge, or product promotion by itself.

The previously run RoboCasa shared-latent diagnostic already tested a related
LSTM + cross-attention + distinct future/action losses design; it improved
validation action Accuracy directionally but not NLL, its scene interval
included zero, and future predictions failed persistence baselines. See
[`R2_ROBOCASA_SHARED_LATENT_MULTITASK_20261130.md`](R2_ROBOCASA_SHARED_LATENT_MULTITASK_20261130.md).
That result supports improving targets and data coverage before scaling the
multi-output architecture.

R0–R8 remain open. No ternary quantization, Recovery LoRA, sealed-audit access,
or four-modality release evaluation occurred. The next evidence needed is a
rights-cleared, independent-group audio task closer to conversational use and
an admitted both-input-required AV/sensor task with verified target quality.
