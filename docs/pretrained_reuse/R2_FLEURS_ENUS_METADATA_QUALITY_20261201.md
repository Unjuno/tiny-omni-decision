# FLEURS English data quality and split audit — 2026-12-01

## Decision

FLEURS `en_us` is a **rights-supported, audio-only development candidate** for a
spoken-transcript supplied-option task. This metadata audit does not admit it
for model fitting yet and does not establish any quality score. It is read
speech only, its official dev split is exposed development data, and the TSV
does not expose speaker identity. It cannot by itself support claims about
audio in general, cross-modal fusion, or a world representation.

The source license evidence is consistent: the pinned FLEURS card declares
CC BY 4.0, and the primary FLORES-101 paper also says CC BY 4.0. FLEURS states
that its sentences come from the public FLoRes dev and devtest sets. Preserve
both dataset citations and attribution if this candidate is used. This records
the publishers' license statements; it is not legal advice.

## Pinned material and boundaries

- Dataset: `google/fleurs`
- Revision: `70bb2e84b976b7e960aa89f1c648e09c59f894dd`
- Config: `en_us`
- Read: `data/en_us/train.tsv` and `data/en_us/dev.tsv` only
- Not downloaded or read: all audio archives and `data/en_us/test.tsv`
- TSV SHA-256: train `3ccfc83672cc03a835143e325abb38b4163e3a21725bc1a7d1165bc309b95852`; dev `9d57ee7e91e9d4c92edb39f6bbea668ef8dc2a3ff96eb510d5580b2ad05d17ec`
- Source receipt SHA-256: `7673024a86c26d71203726708115e6ea8fc853a6727b714910d46465a2b12bf1`
- Aggregate audit SHA-256: `d4f2aa66b2aa50a6ee4c988d1f620a6e9320982c11a56fefc28a1c49f92ee3a9`
- Aggregate receipt: `manifests/pretrained_reuse/fleurs-enus-metadata-quality-20261201.json`
- Local aggregate output: `C:\CodexArtifacts\pretrained-reuse-r2-active\fleurs-enus-data-quality-20261201-attempt-03\aggregate.json`

The TSV is headerless. Its exact seven-column order was checked against the
dataset loader removed in the pinned Parquet conversion commit: sentence ID,
audio filename, raw transcription, normalized transcription, graphemes,
sample count, and gender. The official schema identifies 16 kHz audio. The
audit uses the sentence ID as the conservative source group because multiple
recordings share that ID. No speaker ID is present in these TSVs, so the
publisher's speaker-disjoint split claim cannot be independently checked here.

## Measured metadata quality

| Split | Audio rows | Sentence groups | Recordings/group | Unique transcripts | Duration |
| --- | ---: | ---: | --- | ---: | ---: |
| Train | 2,602 | 1,476 | 396×1, 1,034×2, 46×3 | 1,476 | 7.49 h |
| Dev | 394 | 150 | 5×1, 46×2, 99×3 | 150 | 1.05 h |

- Zero train/dev overlap by sentence ID, filename, or normalized transcript.
- Zero per-sentence conflicts across normalized transcription, raw
  transcription, or grapheme fields in either split.
- No duplicate audio filename, blank required field, or nonpositive sample
  count.
- The train IDs span 1–1,509 but contain 1,476 groups (33 gaps). The dev IDs
  cover 1,510–1,659 with no gaps. The card describes a 1,509/150/350 sentence
  train/dev/test design; the reason for the 33 absent English train IDs is
  **unknown** from the pinned TSV and is not inferred.
- Six train recordings and one dev recording exceed 30 seconds; maxima are
  42.36s and 31.74s. Those long recordings cover six train groups; two train
  groups have no shorter alternative. The dev long recording is the only
  recording for its group. A future Whisper-based evaluation must use a
  defined long-audio strategy or explicitly report a predeclared exclusion;
  silent truncation would lose source content.
- Speaker identities cannot be joined across records from the TSV. The
  publisher's statement that train speakers differ from dev/test speakers is
  retained as a source claim, not independently verified evidence.

One earlier scratch summary reported 2,518 train rows and four transcript
conflicts. It did not reproduce from the pinned files. The strict seven-column
parser now verifies the pinned file hashes and counts all rows; those earlier
figures are superseded and were not used to select a model or candidate set.

## Data-quality implications for the next stage

The data supports a small English read-speech experiment with 1,476 training
sentence groups and 150 development groups. All readings of a sentence must
remain together in any resampling or split. Confidence intervals should
bootstrap sentence groups, not the 394 correlated dev recordings. The dev
split is already public and must be called development, never blind or sealed.

Before extracting features or fitting a Decision readout, freeze the exact
four-option task and negative-generation protocol. Candidate controls should
include random negatives, length-matched lexical negatives, a no-audio/text-only
baseline, and an audio permutation or removal control. Phoneme-similar
negatives are not yet available: this host has no pinned pronunciation lexicon
or phonemizer, so character similarity must not be labeled phonetic similarity.
The answer transcript is sourced from public FLORES text; exact overlap with
pretraining corpora of any chosen checkpoint is **unknown**, making audio
dependence controls essential.

This task can evaluate the audio/text branch only. A separate synchronized
source with an independently defined decision target is still needed to test
audio-video complementarity or shared-latent multi-task claims.

## Reproduction and resource use

Source worktree commit: `85b25224c725ee03eb7e148bde9e51a9ab58b000`.

```powershell
python scripts/pretrained_reuse/audit_fleurs_en_us_metadata.py `
  --train-tsv C:\CodexArtifacts\pretrained-reuse-r2-active\fleurs-enus-data-quality-20261201-attempt-01\train.tsv `
  --dev-tsv C:\CodexArtifacts\pretrained-reuse-r2-active\fleurs-enus-data-quality-20261201-attempt-01\dev.tsv `
  --receipt C:\CodexArtifacts\pretrained-reuse-r2-active\fleurs-enus-data-quality-20261201-attempt-01\source-receipt.json `
  --output C:\CodexArtifacts\pretrained-reuse-r2-active\fleurs-enus-data-quality-20261201-attempt-03\aggregate.json
```

The audit and focused tests used the local Python CPU environment. No model,
audio, video, or GPU was used. During this audit the RTX 3080 showed an
unrelated live Orbitune process (PID 4540, about 8.1 GiB reported in use); it
was left untouched. The source TSVs total about 1.55 MiB (1.63 MB) and remain
outside Git. Cloud cost: $0.

Focused verification: `3 passed`; Ruff check passed. No training,
feature extraction, inference, option-set freeze, test access, or model
selection occurred.

## Primary source references

- [Pinned FLEURS card and data files](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd) — CC BY 4.0, FLoRes sentence source, split and speaker statements, and 16 kHz schema.
- [Pinned Parquet-conversion commit](https://huggingface.co/datasets/google/fleurs/commit/70bb2e84b976b7e960aa89f1c648e09c59f894dd) — exact previous TSV parser column mapping.
- [FLORES-101 primary paper](https://transacl.org/index.php/tacl/article/view/3377) — explicitly distributed under CC BY 4.0.
- [FLEURS paper](https://arxiv.org/abs/2205.12446) — speech dataset design and tasks.
