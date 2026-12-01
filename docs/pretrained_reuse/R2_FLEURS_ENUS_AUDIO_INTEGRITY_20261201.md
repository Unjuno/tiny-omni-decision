# FLEURS English audio archive integrity — 2026-12-01

## Result

The pinned English train and dev audio archives passed file-to-metadata and
waveform-format checks. This admits the media to a **candidate development
pipeline**; it is not a model-quality result.

| Split | TSV rows | WAV files matched | Audio time | PCM frames | Integrity findings |
| --- | ---: | ---: | ---: | ---: | --- |
| Train | 2,602 | 2,602 | 7.49 h | 431,470,400 | 0 missing/extra, 0 count mismatch, 0 nonfinite, 0 silent, 0 exact duplicate payloads |
| Dev | 394 | 394 | 1.05 h | 60,242,880 | 0 missing/extra, 0 count mismatch, 0 nonfinite, 0 silent, 0 exact duplicate payloads |

All 2,996 WAV headers specify mono IEEE float32 (WAVE format tag 3) at
16,000 Hz. Every WAV frame count equals its pinned TSV `num_samples` value.
Train PCM ranges from -1.0 to 1.0; 4,943 of 431,470,400 values are exactly at
full scale, with none outside that range. Dev ranges from -0.9921 to 0.9913,
with no full-scale values. These checks detect obvious corruption and exact
duplicates; they do not assess speech intelligibility, transcript correctness,
speaker separation, or task difficulty.

## Source and integrity receipts

- Dataset `google/fleurs`, revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`, config `en_us`.
- FLEURS card and FLORES-101 upstream paper state CC BY 4.0; attribution is required.
- Train archive: 1,380,572,241 bytes, SHA-256 `5f4491948c2bd29ac00f4b8afae2378f0a1dcdde4041b5cd284a80dff01fa9f5`.
- Dev archive: 171,250,900 bytes, SHA-256 `2658fda72f199e12676ecac9415094667a4e14e149b146e568ea00b2a2f0954c`.
- Train metadata SHA-256: `3ccfc83672cc03a835143e325abb38b4163e3a21725bc1a7d1165bc309b95852`.
- Dev metadata SHA-256: `9d57ee7e91e9d4c92edb39f6bbea668ef8dc2a3ff96eb510d5580b2ad05d17ec`.
- Train machine result: `manifests/pretrained_reuse/fleurs-enus-audio-train-integrity-20261201.json` (SHA-256 `7053b3a191be357a0cb34f33721c78e00ea41988bb798791eeed2494d650d89c`).
- Dev machine result: `manifests/pretrained_reuse/fleurs-enus-audio-dev-integrity-20261201.json` (SHA-256 `4ef8a9a702ffd539e247157e58f84df42cc072151b9900b24dda95f6525fce50`).
- Local attempt: `C:\CodexArtifacts\pretrained-reuse-r2-active\fleurs-enus-patha-audio-20261201-attempt-01`.

The attempt downloaded only `train.tar.gz` and `dev.tar.gz`. It did not
download or inspect `test.tar.gz`. The train and dev archives took 73.5
seconds to fetch. Their downloaded SHA-256 digests equal the Hub LFS OIDs.
The source data and model weights remain outside Git.

## Decoder finding

Python's standard `wave` reader rejected the dataset's IEEE float format tag
3. This was a reader limitation, not a corpus failure. A bounded RIFF parser
was added that reads format/data headers without extracting files; the
optional waveform check decodes only float32 sample payloads in memory. The
focused tests include the float32 WAV form and fail-closed checks for wrong
sample rates and sample counts.

For a future Whisper feature run, do not rely on default 30-second
truncation. The metadata audit found six train recordings and one dev
recording above 30 seconds, including two train groups and one dev group with
no shorter recording. Preserve the full audio with a deterministic chunking
policy and record window/sample boundaries.

The aggregate was produced with the repository audit script (from the
repository root):

```powershell
python -m scripts.pretrained_reuse.audit_fleurs_audio_archive_headers `
  --split train `
  --metadata-tsv C:\CodexArtifacts\pretrained-reuse-r2-active\fleurs-enus-data-quality-20261201-attempt-01\train.tsv `
  --archive C:\CodexArtifacts\pretrained-reuse-r2-active\fleurs-enus-patha-audio-20261201-attempt-01\train.tar.gz `
  --output C:\CodexArtifacts\pretrained-reuse-r2-active\fleurs-enus-patha-audio-20261201-attempt-01\train-waveform-audit.json `
  --decode-waveforms
```

The dev command uses the corresponding `dev` files and output name.

## Resource and evaluation boundary

This pass used local CPU for SHA-256, archive metadata, and float32 sample
checks. No model, GPU, feature extraction, training, or inference was run. The
RTX 3080 was occupied by an unrelated live Orbitune process and was not
interrupted. Test media and labels remain untouched. The official FLEURS dev
split is public development data, not a blind audit.

## References

- [Pinned FLEURS card and data files](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd) — split design, sample rate, source text, and CC BY 4.0 statement.
- [Pinned FLEURS Parquet conversion commit](https://huggingface.co/datasets/google/fleurs/commit/70bb2e84b976b7e960aa89f1c648e09c59f894dd) — source TSV column mapping.
- [FLORES-101 primary paper](https://transacl.org/index.php/tacl/article/view/3377) — CC BY 4.0 statement for the upstream text source.
