# LibriSpeech audio-alignment sensitivity — 2026-12-03

## Question and method

Does the selected fixed-feature Path A readout depend on the audio embedding
belonging to the transcript-choice question? The run re-evaluated the selected
344,321-parameter scorer on the already-exposed 3,467-row exact-word-count
validation condition. It then replaced each row's audio feature with the audio
feature of a different validation utterance using a fixed seed-17 random
permutation, keeping the question, four text choices, and target unchanged.
The assignment was a derangement, so no row retained its own audio embedding.
No training, calibration, checkpoint selection, or sealed-audit access occurred.

## Results

| Input condition | Accuracy | NLL | Brier | ECE-15 | Mean confidence |
|---|---:|---:|---:|---:|---:|
| Aligned audio | 87.54% | 0.3797 | 0.1952 | 0.0477 | 0.9138 |
| Permuted audio | 23.42% | 5.0442 | 1.3125 | 0.6107 | 0.8449 |

Aligned audio exceeds the single permuted-audio control by 64.12 percentage
points. A 2,000-replicate speaker-cluster bootstrap (50 speakers, seed 1701)
gives a 95% percentile interval of 62.18 to 65.85 percentage points. This
supports the narrow finding that the selected readout depends on aligned audio
features on this task. It does not show that the task is representative of
natural conversation, other audio domains, or multimodal reasoning generally.

The permuted condition is an out-of-distribution intervention and its poor
calibration is expected; its NLL/ECE must not be read as a natural deployment
metric. Repeated distractor-transcript donor reuse is not represented in the
speaker-cluster interval. The validation set was used for early stopping and
checkpoint selection, so these remain development diagnostics rather than blind
quality estimates.

## Reproduction and artifacts

```powershell
python -m scripts.pretrained_reuse.audit_librispeech_audio_alignment `
  --exact-validation D:/CodexArtifacts/pretrained-reuse-r2-local/librispeech-exact-length-candidates-20261203-attempt-02/validation.jsonl `
  --checkpoint D:/CodexArtifacts/pretrained-reuse-r2-local/librispeech-exact-length-patha-20261203-attempt-01/exact-length-joint-best.pt `
  --audio-cache C:/CodexArtifacts/pretrained-reuse-r2-active/librispeech-train-clean-100-patha-20261201-attempt-01/validation-audio-features.npz `
  --text-cache C:/CodexArtifacts/pretrained-reuse-r2-active/librispeech-train-clean-100-patha-20261201-attempt-01/text-features.npz `
  --output D:/CodexArtifacts/pretrained-reuse-r2-local/librispeech-exact-length-audio-alignment-20261203-attempt-01
```

The JSON report SHA-256 is `FE3CD143A4F5C537EA7352B6236743EFB250030945A932F44958B63D8F31FD51`; predictions SHA-256 is `15BFB5AE8E6998EBBCA1A45CA1B200CAF16E1CBED58C41846CC3A7B74D90C0C9`. The audit source SHA-256 is `669025CE5E4141500545E83261233013AAD23F0D146BB62E8AC4A7BA9957486A`. Tests cover deterministic speaker-cluster bootstrap behavior. Predictions are at
`D:\CodexArtifacts\pretrained-reuse-r2-local\librispeech-exact-length-audio-alignment-20261203-attempt-01\predictions.jsonl`.
The output directory is separate; no existing checkpoint/cache was modified.
