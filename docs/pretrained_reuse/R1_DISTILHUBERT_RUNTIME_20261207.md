# DistilHuBERT pinned runtime audit — 2026-12-07

## Result

`ntu-spml/distilhubert` passed an actual CPU load and one-second finite forward
on the local Python 3.11.9 / PyTorch 2.6.0+cu124 / Transformers 5.6.2 /
Safetensors 0.8.0 environment. The pinned Apache-2.0 Hub card says it was
pretrained on LibriSpeech ASR; this audit used a synthetic zero waveform and
no CREMA-D or other task data. This is runtime evidence only, not emotion
quality evidence.

The pinned repository revision is
`fa87d96265d6b7af66e112faff6ff44df419cec9`. Its actual safetensors file is
93,973,272 bytes with SHA-256
`77ad8f985c97750d8d27d6950c917800d80732a141370bf316058bded71a6cbe`, matching
the pinned Hub LFS metadata. Strict `AutoModel` loading produced 23,491,968
parameters, a 2-layer / 768-hidden Hubert encoder. With all parameters frozen,
the 16 kHz one-second smoke returned finite `[1,49,768]` features in 0.099 s
on CPU. No GPU, training, or CREMA-D media was used.

The prior pinned VideoPrism-B encoder is 114,365,184 parameters. Their encoder
sum is 137,857,152 parameters, leaving 62.14M for any lenses/fusion/readout
under the provisional 200M cap. That arithmetic does not include the actual
fusion head, package-size limit, or a measured feature-extraction workload.

Weights are cached at
`D:\CodexArtifacts\pretrained-reuse\hf-cache\models--ntu-spml--distilhubert\snapshots\fa87d96265d6b7af66e112faff6ff44df419cec9`;
they are not committed. The cache is on D: because C: was below the 2 GiB
reserve. Windows reported that symlinks were unavailable, so Hub cache storage
may use extra copies. This cache is a reusable model artifact and was left in
place.

## Reproduction

```powershell
python scripts/audit_distilhubert_runtime.py `
  --cache-dir D:\CodexArtifacts\pretrained-reuse\hf-cache `
  --output manifests/pretrained_reuse/distilhubert-runtime-audit-20261207.json
```

The JSON receipt records the exact revision, file SHA-256, runtime versions,
parameter count, output shape, and CPU-only/no-data flags. The implementation
is in `scripts/audit_distilhubert_runtime.py`.

## Task fit and remaining checks

This small SSL speech encoder is a better size match for a VideoPrism-based
audio/video probe than a 95M-parameter base speech encoder. LibriSpeech is
read-speech pretraining; it does not establish robust emotion-prosody
representation. Keep the candidate only for a frozen-feature comparison with
audio-only and matched audiovisual controls. Before any fit, resolve CREMA-D's
`N`/“Neutral” source-label naming, keep the target as perceived emotion rather
than actor-intended `NEU`, finish source-rights review, and verify the media
subset and split. No emotion performance is claimed.

## Sources

- [Pinned DistilHuBERT model card](https://huggingface.co/ntu-spml/distilhubert/tree/fa87d96265d6b7af66e112faff6ff44df419cec9)
- [DistilHuBERT paper](https://arxiv.org/abs/2110.01900)
- [Pinned safetensors checkpoint metadata](https://huggingface.co/ntu-spml/distilhubert/blob/fa87d96265d6b7af66e112faff6ff44df419cec9/model.safetensors)
