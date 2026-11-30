# FLEURS Path A on LibriSpeech dev-clean — 2026-12-01

## Scope

This was an inference-only cross-corpus check of existing FLEURS-trained frozen-feature
readouts on the pinned LibriSpeech dev-clean four-choice transcript-matching task. The
task and dev-clean data were already exposed by earlier repository work, including a
different model's transfer report. This is not a blind audit, an ASR benchmark, or a
general audio-understanding score. No checkpoint was fitted, calibrated, selected, or
updated using these results; no sealed audit or LibriSpeech test data was opened.

The source pool check found all 1,476 English FLEURS train sentence IDs already allocated
to the prior fit/dev candidate pools or the OOV extension fit/dev candidate pools. No
untouched train groups remain for another internal split. See the source-exhaustion note
in [the OOV Path A report](R2_FLEURS_TRANSCRIPT_OOV_PATHA_RESULTS_20261201.md).

## Frozen inputs and execution

- LibriSpeech SLR12 dev-clean, CC BY 4.0, evaluation-only: 1,938 unique clips, 40
  speakers, and 97 chapters. The existing task has random and phoneme/lexical/length hard
  distractor conditions, with one correct choice among four.
- Source examples SHA-256:
  `1f17d86a15faecc3ba3e13cd406dfd0119ef17850d1a7206956a70f4eb801923`.
- Dev-clean archive SHA-256:
  `76f87d090650617fca0cac8f88b9416e0ebf80350acb97b343a85fa903728ab3`.
- The same pinned Whisper-tiny and MiniLM-L3 frozen encoders were used for both FLEURS
  checkpoints. The old readout is SHA-256
  `34670a31b5a204636b97b367b8c0c6fc5c4358925a5a34af6eeb24717853375f`; the OOV-expanded
  selected readout is `fddc4d8a5c1e95e8061d20ce410926758d64ae3d2636785e19cdb8db7cdc87d4`;
  the new text-only readout is
  `b82fc58b1294ca64a792e2047b5215d01c6765e46e04800f885209d18dd83bdc`.
- Four inference arms: expanded joint, expanded joint with audio zeroed, expanded
  text-only, and prior joint reference. Checkpoint weights stayed read-only.
- Runtime: RTX 3080 Laptop 16 GB, Python 3.11.9, PyTorch 2.6.0+cu124, Transformers
  5.6.2, PyAV 18.1.0, CUDA 12.4. Whisper encoded 1,938 chunks in 41.81 s; end-to-end
  runtime was 64.49 s. PyTorch allocated peak VRAM was 377,683,968 bytes; cloud cost was
  $0. This allocator peak excludes GPU memory used by other processes.
- A separate eight-example CPU smoke passed before the full run. Its metrics were not
  used below.

## Results

All rows use the same 1,938 utterance IDs and option sets. Probabilities are uncalibrated
softmax outputs. Four-way chance Accuracy is 25%.

| Readout | Distractors | Accuracy | NLL | Brier | ECE-15 | Mean confidence |
|---|---|---:|---:|---:|---:|---:|
| Expanded joint | Random | 46.75% | 1.6301 | 0.7640 | 0.2764 | 0.7439 |
| Expanded joint | Hard | 44.12% | 1.7098 | 0.7981 | 0.2749 | 0.7160 |
| Prior joint | Random | 46.18% | 1.7267 | 0.7923 | 0.2908 | 0.7525 |
| Prior joint | Hard | 39.01% | 1.9809 | 0.8877 | 0.3417 | 0.7317 |
| Expanded joint, zero audio | Random | 26.32% | 2.3255 | 1.0289 | 0.4044 | 0.6650 |
| Expanded joint, zero audio | Hard | 27.71% | 2.0296 | 0.9715 | 0.3541 | 0.6312 |
| Expanded text-only | Random | 24.97% | 1.3865 | 0.7501 | 0.0059 | 0.2557 |
| Expanded text-only | Hard | 24.56% | 1.3861 | 0.7499 | 0.0099 | 0.2555 |

Paired speaker bootstrap (40 target-speaker clusters, 2,000 replicates, seed 17) compared
the expanded joint readout with the prior joint reference. On hard distractors, Accuracy
improved by 5.11 percentage points (95% percentile interval +2.43 to +7.58), NLL fell by
0.271 (interval -0.375 to -0.171), and Brier fell by 0.090 (-0.126 to -0.053). On random
distractors, Accuracy changed by +0.57 points (-2.51 to +3.59) and its interval includes
zero. Distractor texts are reused across utterances, so speaker resampling does not remove
all dependence; these intervals are approximate.

For the expanded joint readout, hard-minus-random Accuracy was -2.63 points (95% interval
-5.23 to +0.11) and NLL was +0.080 (-0.009 to +0.164). Both intervals include zero. The
data therefore does not establish a reliable hard-negative penalty for this checkpoint,
although the point estimates are lower on hard distractors.

Zeroing audio reduced Accuracy to 26–28%, near four-choice chance. That supports audio
dependence for this specific transcript-matching task. The expanded text-only model was
also near chance. However, the expanded joint readout remains far below the 95–98%
aspiration and its ECE is high. The results do not justify a general-purpose multimodal
quality claim.

## Interpretation and next data gate

The expanded FLEURS fit transfers better than the prior fit on this exposed hard-negative
cohort, while random-condition Accuracy is statistically unresolved. This is compatible
with a data-coverage benefit but cannot establish it causally: the two checkpoints used
different validation cohorts, and this public benchmark is not blind. The zero-audio
control confirms the model is using audio, but the confidence errors remain substantial.

Do not tune this task or select a checkpoint using these LibriSpeech numbers. FLEURS
English train groups are exhausted for a fresh split. The next quality experiment needs a
new rights-cleared audio source with enough independent speaker/source groups and a
pre-frozen hard-negative task, or human-reviewed examples for a different practical
Decision task. Keep the separate 95–98% objective intact.

## Artifacts

- Evaluation code:
  `scripts/pretrained_reuse/evaluate_fleurs_patha_librispeech_transfer.py`.
- Saved-prediction paired analysis:
  `scripts/pretrained_reuse/analyze_librispeech_transfer_predictions.py`.
- CPU tests: `tests/test_fleurs_patha_librispeech_transfer.py`.
- Local evaluation report and predictions are outside Git at
  `C:\CodexArtifacts\pretrained-reuse-r2-active\fleurs-patha-librispeech-transfer-20261201-attempt-01`;
  they were not overwritten. Their hashes and summary metrics are recorded in
  `manifests/pretrained_reuse/fleurs-patha-librispeech-transfer-20261201.json`.
- No large weights, media, or predictions were added to Git.
