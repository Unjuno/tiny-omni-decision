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
points. A 2,000-replicate bootstrap by exact-condition donor-connected component
(48 components, seed 1701) gives a 95% percentile interval of 62.40 to 65.80
percentage points. The components are structural groups, not proof of
statistical independence. This supports the narrow finding that the selected
readout depends on aligned audio features on this task. It does not show that the task is representative of
natural conversation, other audio domains, or multimodal reasoning generally.

The permuted condition is an out-of-distribution intervention and its poor
calibration is expected; its NLL/ECE must not be read as a natural deployment
metric. The component bootstrap treats these connected groups as its resampling
unit; dependencies not captured by the graph remain unmodeled. The validation
set was used for early stopping and checkpoint selection, so these remain
development diagnostics rather than blind quality estimates.

## Reproduction and artifacts

```powershell
python -m scripts.pretrained_reuse.audit_librispeech_audio_alignment `
  --exact-validation D:/CodexArtifacts/pretrained-reuse-r2-local/librispeech-exact-length-candidates-20261203-attempt-02/validation.jsonl `
  --checkpoint D:/CodexArtifacts/pretrained-reuse-r2-local/librispeech-exact-length-patha-20261203-attempt-01/exact-length-joint-best.pt `
  --audio-cache C:/CodexArtifacts/pretrained-reuse-r2-active/librispeech-train-clean-100-patha-20261201-attempt-01/validation-audio-features.npz `
  --text-cache C:/CodexArtifacts/pretrained-reuse-r2-active/librispeech-train-clean-100-patha-20261201-attempt-01/text-features.npz `
  --output D:/CodexArtifacts/pretrained-reuse-r2-local/librispeech-exact-length-audio-alignment-20261203-attempt-03
```

The JSON report SHA-256 is `6B2853C727867F7C31B4B4AC39407E97EF2FA01FBB047E688CEE8D3CA326AF17`; predictions SHA-256 is `15BFB5AE8E6998EBBCA1A45CA1B200CAF16E1CBED58C41846CC3A7B74D90C0C9`. The audit source SHA-256 is `18E00B988708C27BB92E07A801DD0EC0EA0C99935EC56DE43C4D9968E5606968`. Tests cover deterministic donor-component bootstrap and graph connectivity. Predictions are at
`D:\CodexArtifacts\pretrained-reuse-r2-local\librispeech-exact-length-audio-alignment-20261203-attempt-03\predictions.jsonl`.
The output directory is separate; no existing checkpoint/cache was modified.
