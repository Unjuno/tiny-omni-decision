# LibriSpeech train-other-500 Hard-Negative Evaluation (2026-12-09)

## Scope

This is a frozen, post-hoc development diagnostic of the existing Speech
Commands Audio+Text Path A checkpoint. It asks whether transcript-choice
accuracy changes when three random distractors are replaced by three
phoneme-, vocabulary-, and length-matched distractors. No model, readout,
training data, calibration, checkpoint selection, or sealed audit was changed
or loaded. The previous dev-clean result remains intact and is retained below
as a separate legacy reference.

The diagnostic is not general ASR, multimodal decision quality, or a product
quality claim. Whisper's pretraining exposure to LibriSpeech is **UNKNOWN**;
these examples must not be described as unseen by the audio encoder.

## Frozen data and provenance

The source is OpenSLR SLR12 LibriSpeech train-other-500, declared CC BY 4.0.
The complete official archive was downloaded to the local artifact store,
checked against official MD5 `d1a0fd59409feb2c614ce4d30c387708`, and retained.
Its SHA-256 is
`ddb22f27f96ec163645d53215559df6aa36515f26e01dd70798188350adcb6d2`.
The eight-range download took 1,634.156 seconds; it used no paid compute.
Only the selected 352 target clips and 359 chapter transcripts were extracted
to the evaluation data directory; no full corpus copy was added to Git.

The 352 targets use 352 unique speakers, chapters, and audio hashes, totaling
0.608656 hours. All 18,396 selected official transcript rows match the pinned
metadata mirror after normalization. Every question has four unique choices,
the correct answer remains at the same position in both conditions, and hard
distractor transcript IDs are globally unique. Random distractors exclude all
targets and hard distractors and are also globally unique. Seed 17 fixes the
choice selection.

The frozen query file hash is
`c54ac4e89fb69d89860b418437b031da4109a204840ba9206ab93d63ea636abd`; the
evaluation examples hash is
`d5e8825b420658d90d00a4ec57b177d4590c6dde9fe36df3c0c7823b47c990f7`.
The materialization manifest hash is
`a7a3702e6120a5d46a0bef0b723add1c8ebfc63a26aca364fb626d0a482ece15`.
The machine-readable summary and prediction hashes are in the
[manifest](../../manifests/pretrained_reuse/librispeech-other500-audio-hard-negative-eval-20261209.json).

## Fixed model and procedure

The exact existing Path A bundle was verified against the prior training run:
55,494,785 parameters, frozen audio and text revisions, and readout SHA-256
`4efa7939a686ad97b38f9eec0b8171e6e62d125ba4eb373e5d83e33ac4df42c7`. The
runner checks all three weight hashes/revisions before inference. The same
audio is encoded once and both four-choice conditions are scored by the same
model instance. No adapter, training, calibration, or checkpoint selection is
performed. The paired-speaker bootstrap samples 352 speakers with replacement
for 10,000 replicates (seed 17).

Inference ran on the local RTX 3080 Laptop GPU on 2026-12-09. Model load took
0.73 seconds, paired inference took 14.10 seconds, peak allocated VRAM was
251,823,104 bytes, and compute cost was $0. Python 3.11.9, PyTorch 2.6.0+cu124,
Transformers 5.6.2, NumPy 2.4.6, and PyAV 18.1.0 were used. The old dev-clean
evaluation used Transformers 5.19.0; exact scores across those separate runs
are therefore not treated as a controlled cross-corpus comparison.

## Results

| Condition | n | Accuracy | NLL | Brier | ECE (15 bins) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random distractors | 352 | 0.2074 | 2.9419 | 1.1440 | 0.4706 |
| Hard distractors | 352 | 0.2188 | 2.7611 | 1.1288 | 0.4955 |

Four-choice chance accuracy is 0.25. Both conditions score below chance on
this cohort, and calibration is poor. Hard minus random paired-bootstrap mean
differences (95% percentile intervals) are:

| Metric | Difference | 95% interval |
| --- | ---: | ---: |
| Accuracy | +0.0115 | [-0.0341, +0.0568] |
| NLL | -0.1819 | [-0.3794, +0.0227] |
| Brier | -0.0155 | [-0.0721, +0.0420] |
| ECE | +0.0249 | [-0.0250, +0.0752] |

Every interval includes zero; the result does not establish that hard negatives
are harder for this model. Paired outcomes were both correct 41, random-only
correct 32, hard-only correct 36, and both wrong 243; the predicted option
index matched across conditions on 121 items.

The hard choices were measurably closer in the intended surface features:
mean phoneme similarity 0.4171 vs 0.2151, vocabulary Jaccard 0.0959 vs
0.0502, word-count difference 0.653 vs 19.12, and character-length ratio
0.8864 vs 0.4701 (hard vs random). However, 13 random-condition distractor
strings exceed the runtime's 64-token limit and are truncated; none of the hard
choices do. All 352 examples remain in the reported scores. This small,
condition-specific truncation is a limitation and can make the random
condition artificially harder; it was discovered post hoc with the exact local
tokenizer, with no inference rerun.

The previously completed dev-clean evaluation is preserved at
`C:/CodexArtifacts/pretrained-reuse-r2/librispeech-audio-hard-negatives-v0/`.
It reported random Accuracy/NLL/Brier/ECE `0.2652/2.6085/1.0880/0.4487` and
hard `0.2637/2.5361/1.0841/0.4425` across 1,938 items. It is a separate source
cohort and older Transformers environment, so it is a reference record rather
than a direct paired comparison to train-other-500.

## Reproduction

Preparation command (all sources are local, previously pinned files):

```powershell
$env:PYTHONPATH = "src;."
python scripts/pretrained_reuse/prepare_librispeech_other500_audio_eval.py `
  --archive C:/CodexArtifacts/librispeech-train-other-500-official-20261209-attempt-01/train-other-500.tar.gz `
  --receipt C:/CodexArtifacts/librispeech-train-other-500-official-20261209-attempt-01/download-receipt.json `
  --metadata D:/CodexArtifacts/librispeech-other500-metadata-20261209-attempt-01/metadata-train-other-500.parquet `
  --selected-groups D:/CodexArtifacts/librispeech-other500-group-support-20261209-attempt-02/selected-candidate-rows.json `
  --queries D:/CodexArtifacts/librispeech-other500-choice-support-20261209-attempt-01/choice-query-ids.json `
  --cmudict D:/CodexArtifacts/librispeech-other500-metadata-20261209-attempt-01/cmudict.dict `
  --cmudict-license D:/CodexArtifacts/librispeech-other500-metadata-20261209-attempt-01/cmudict.LICENSE `
  --output-dir C:/CodexArtifacts/librispeech-other500-audio-hardneg-20261209-attempt-01
```

Evaluation command:

```powershell
python scripts/pretrained_reuse/evaluate_librispeech_other500_audio_hard_negatives.py `
  --dataset-dir C:/CodexArtifacts/librispeech-other500-audio-hardneg-20261209-attempt-01 `
  --bundle C:/CodexArtifacts/pretrained-reuse-r2/path-a-audio-multiquery-runtime-bundle-v2 `
  --baseline-run-report C:/CodexArtifacts/pretrained-reuse-r2/audio-multiquery-v0/run-report.json `
  --legacy-reference-report C:/CodexArtifacts/pretrained-reuse-r2/librispeech-audio-hard-negatives-v0/report.json `
  --output-dir C:/CodexArtifacts/librispeech-other500-audio-hardneg-eval-20261209-attempt-01 `
  --device cuda --seed 17 --bootstrap-replicates 10000
```

The result directory contains both per-example prediction JSONL files and
`report.json`; their hashes are recorded in the manifest. The executed runner
was uncommitted at execution time; its exact SHA-256 is recorded there.

## Interpretation

This result does not support claiming that a random-distractor evaluation is
easy or that this model performs well on speech understanding. On this harder,
speaker-disjoint train-other-500 cohort, the unchanged Speech Commands readout
is near or below chance regardless of distractor construction. The paired
comparison is uncertain, with a length-truncation imbalance. A broader speech
decision claim would require a task-matched readout and additional source-
disjoint validation, while keeping this diagnostic and the old dev-clean record
immutable. No sealed-audit result was inspected.
