# LibriSpeech Multi-Loss Transfer Check (2026-12-09)

## Scope

This is one fixed-checkpoint, inference-only comparison on the 352-item
LibriSpeech train-other-500 development cohort previously evaluated with the
Speech Commands Path A model. It tests whether an auxiliary phoneme CTC loss
helps a small audio/text Decision head on the same transcript-choice task.
No weights were trained, calibrated, selected, or overwritten in this step.
No sealed-audit data was loaded.

The experiment is narrow: four-choice spoken-transcript matching. It does not
test video, image, sensor fusion, action generation, a general world model, or
the proposed human-cognition analogy.

## Architecture under test

Both heads use the same frozen Whisper-tiny audio encoder and frozen
MiniLM-L3 candidate-text encoder. A small learned shared latent projects both
streams; each candidate cross-attends to the audio sequence and a scorer emits
four option logits. The multi-loss checkpoint adds a phoneme CTC head on the
shared audio representation. During its earlier training, option cross-entropy
and phoneme CTC both backpropagated through the shared audio projection. The
CTC loss weight was 0.0033164255, set by the original training-only gradient
ratio procedure.

This is evidence about an auxiliary task loss on one task. It is not evidence
that simply adding parallel Transformers, arbitrary output branches, or a
closed-loop self-feedback path will help. The runtime model has 55,370,669
parameters in total (55,150,464 frozen encoder parameters plus 220,205 learned
head parameters); this is not a product promotion or a quantization result.

## Data and integrity

Training used OpenSLR SLR12 LibriSpeech train-clean-360. Its dataset manifest
SHA-256 is `98c24bb38a9c60f0a16642d28101a2cd91b6dc9f804c0da86330e8f4faf9f59e`;
train and validation JSONL hashes are recorded in the machine manifest. The
frozen dataset has 16,287 train rows and 4,066 validation rows before the
64-token example filter. The completed three-arm run consumed 65,500 example
occurrences across 2,048 updates per arm, with 15,063 unique train examples,
50,437 repeated occurrences, and at most five repeats per example.

The evaluation cohort is OpenSLR SLR12 LibriSpeech train-other-500, CC BY 4.0.
Its fixed example JSONL hash is
`d5e8825b420658d90d00a4ec57b177d4590c6dde9fe36df3c0c7823b47c990f7`. All 352
media files matched their recorded SHA-256 after inference. They contain 352
unique speakers, chapters, and audio assets. Against the exact train and
validation JSONL used for the heads, the audit found zero overlap in speaker
IDs, sample IDs, media hashes, or normalized candidate transcript strings.

This set is still development data: the Speech Commands Path A baseline had
already been evaluated on it. Whisper's pretraining exposure to LibriSpeech
remains UNKNOWN. It must not be called a blind or sealed test.

## Procedure

The candidate checkpoints were fixed before this transfer evaluation from the
existing seed-17 train-clean-360 run:

- Single-task CE arm: `shared_crossattn_ce-best.pt`, selected at step 2,048.
- Multi-loss arm: `shared_crossattn_ctc-best.pt`, selected at step 1,536.
- The earlier run's selector used train-clean-360 validation NLL. No result
  from this 352-item cohort selected or modified a checkpoint.

Both checkpoints were loaded strictly into the same model shape. The two
conditions use identical audio, target index, and four choices per item. All
352 rows were retained. Audio and text were encoded with the exact local
Whisper and MiniLM weights from the prior run; their weight hashes match the
pinned revisions. Predictions, targets, and probabilities were saved per item.

The original train-clean-360 pipeline filtered examples if any option exceeded
64 tokens. This transfer evaluation retained every item and tokenized without
truncation. Thirteen random-condition examples contain an option above 64
tokens (maximum 73); no hard-condition example does. Treat random-condition
numbers as having this small preprocessing mismatch. The primary hard-negative
comparison has no such overlength candidates.

## Results

| Condition / head | Accuracy | NLL | Brier | ECE (15 bins) |
| --- | ---: | ---: | ---: | ---: |
| Random, CE only | 92.90% | 0.2471 | 0.1020 | 0.0442 |
| Random, CE + CTC | 95.45% | 0.1564 | 0.0691 | 0.0272 |
| Hard, CE only | 90.34% | 0.3387 | 0.1543 | 0.0553 |
| Hard, CE + CTC | 94.03% | 0.1915 | 0.0921 | 0.0332 |

On hard negatives, the paired speaker bootstrap used 10,000 replicates and
seed 17. CE+CTC minus CE-only accuracy was +3.70 points (95% percentile CI
+1.14 to +6.53), NLL difference was -0.1474 (CI -0.2459 to -0.0547), and
Brier difference was -0.0622 (CI -0.1012 to -0.0243). ECE improved by 2.20
points as a point estimate; no bootstrap interval was computed for ECE.

For context only, the already-existing Speech Commands Path A checkpoint scored
20.74% random / 21.88% hard accuracy on the same cohort. That model was trained
for a different task and is not a controlled architectural comparison. The
train-clean-360 validation's selected multi-loss checkpoint score is also not
an independent test result and is not repeated here as evidence of general
quality.

## Interpretation and next data gate

The matched comparison supports a useful, limited hypothesis: on this
LibriSpeech transcript-choice task, training the same cross-attention head with
an auxiliary phoneme objective improves transfer to a source-disjoint subset
relative to choice CE alone. This is stronger than an aggregate-only claim
because all four calibrated-choice metrics were recorded and hard-condition
speaker-paired uncertainty was estimated.

Data remains the priority. This result depends on a task-matched dataset with
paired speech, transcripts, controlled hard negatives, source-grouped splits,
and a consistent label contract. It does not show that the same loss or
architecture transfers to image/video/sensor decisions. The next gate is to
replicate this pattern on a new, independently sourced task with verified
labels and source groups, then test whether any audio/video joint task truly
requires both inputs. Do not add LSTM/xLSTM, extra branches, or a larger fusion
stack until a suitable dataset makes that question testable.

## Reproducibility and artifacts

- Training source commit: `66092569554b3b045e2e3afd0446e5e4e2c33cd7`.
- Original training config hash: `f123995f2df744f995a417d4b9d4f005f5b6fba5cc3f1e86e17fac857c1107c1`.
- Original run report hash: recorded in the machine manifest.
- Evaluation runner: [`evaluate_librispeech_other500_multitask.py`](../../scripts/pretrained_reuse/evaluate_librispeech_other500_multitask.py); exact hash recorded in the manifest.
- Hardware: NVIDIA GeForce RTX 3080 Laptop GPU, 16 GiB; inference peak allocated VRAM 259,868,672 bytes; no cloud cost.
- Environment: Python 3.11.9, PyTorch 2.6.0+cu124, Transformers 5.6.2, PyAV 18.1.0, NumPy 2.4.6.
- Output: `C:/CodexArtifacts/librispeech-other500-multitask-heads-eval-20261209-attempt-02/`.
- The failed attempt-01 stopped at strict checkpoint-shape validation before inference. Its output directory was retained; attempt-02 is the only successful inference run.
- Existing v1/v2 teacher and QAT artifacts were not read or modified; no ternary conversion or recovery training was performed.

The machine-readable report records checkpoint hashes, dataset and config
hashes, data-overlap checks, per-item outputs, metrics, and bootstrap results.
