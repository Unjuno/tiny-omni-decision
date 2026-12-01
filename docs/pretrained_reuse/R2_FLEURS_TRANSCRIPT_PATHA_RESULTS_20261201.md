# FLEURS transcript-choice Path A results — 2026-12-01

## Result and scope

This is one task-specific, seed-17 frozen-feature Decision fit on the corrected
FLEURS English four-choice transcript task. Whisper-tiny and MiniLM-L3 were
frozen; only a 344,321-parameter candidate scorer was trained. It is a useful
audio-dependence diagnostic, not broad audio understanding, multimodal
multi-head learning, an independent blind evaluation, or a product Teacher.
The four-modality 95–98% objective remains unmet.

The data correction matters. Attempt-04 used train-only distractors, making a
dev target the only unseen transcript in each question. Attempts 05 and 06
removed that leakage or tightened length controls but still had a strong
metadata shortcut or too few dev groups. Attempt-07 reserves 210 train-source
transcripts exclusively as dev negative options, never exposes them to fitting,
and matches every option on normalized word count with character-length ratio
at least 0.85. The fit and every dev option have zero normalized transcript
overlap. The task has 767 fit groups / 1,343 recordings and 68 dev groups / 182
recordings. Dev metadata heuristics score 18.4–29.4% around 25% chance. These 68
groups are still a small, exposed validation set; do not treat the results as a
stable quality estimate or tune repeatedly against them.

## Reproduction and provenance

- Source commit at launch: `6c0521dcf0d6f32b2fd3f8b4c7b1ae9d422a33bd` on
  `codex/r2-data-quality-priority-20261130`. The working tree contained the
  implementation under test. Post-run edits only added exposure/package
  accounting and corrected a stale `119` to `68` group limit; feature
  extraction, optimization, selection and predictions did not change.
- Current fitter SHA-256 (including those report-only edits):
  `9f29a8b5f276c931ad6bce100d7da3a1e37a587aa7888124c95aef22c2efdf48`.
- Frozen task manifest: external attempt-07, file SHA-256
  `9c1d215a6ea8c72dd34ed37340a209da430e5037fd911ba39f3c4551539ad68e`,
  canonical payload SHA-256
  `f25659f37b2b1d8c79011a15cf1c5b7f201a1abaefa6f71a377617e1674ce1b0`.
- Effective config SHA-256:
  `c09236a1992f6cd1714d3ad9ab7a3ed7bba28cb8eadbccf41c22a1c4c2fe4154`.
- FLEURS revision: `70bb2e84b976b7e960aa89f1c648e09c59f894dd`; train/dev
  archive SHA-256 values are in the machine report. The test split and sealed
  audit were not read or downloaded.
- Whisper-tiny revision `169d4a4341b33bc18d8881c4b69c2e104e1cc0af`,
  37,760,640 parameters, weight SHA-256
  `7ebd0e69e78190ffe1438491fa05cc1f5c1aa3a4c4db3bc1723adbb551ea2395`.
- MiniLM-L3 revision `4ca70771034acceecb2e72475f72050fcdde4ddc`,
  17,389,824 parameters, weight SHA-256
  `cf1e4e2d420c664973037c3c73125d7a8fc69952495093ef8f50596f8943a433`.
- Command:

```powershell
$env:PYTHONPATH = ".;src"
python scripts/pretrained_reuse/fit_fleurs_transcript_patha.py `
  --manifest C:\CodexArtifacts\pretrained-reuse-r2-active\fleurs-transcript-choice-preflight-20261201-attempt-07\manifest.json `
  --train-archive C:\CodexArtifacts\pretrained-reuse-r2-active\fleurs-enus-patha-audio-20261201-attempt-01\train.tar.gz `
  --dev-archive C:\CodexArtifacts\pretrained-reuse-r2-active\fleurs-enus-patha-audio-20261201-attempt-01\dev.tar.gz `
  --model-dir C:\CodexArtifacts\pretrained-reuse-r2\path-a-audio-multiquery-runtime-bundle-v2\models `
  --output-dir C:\CodexArtifacts\pretrained-reuse-r2-active\fleurs-transcript-patha-v0-attempt-01 `
  --device cuda
```

Run started `2026-11-30T19:44:01Z` and completed about 51.1 seconds later.
It used the local RTX 3080 Laptop GPU, Python 3.11.9, PyTorch 2.6.0+cu124,
CUDA 12.4, Transformers 5.6.2, safetensors 0.8.0, float32 weights and the
SDPA attention backend. Peak process VRAM allocation was 377,683,968 bytes;
cloud cost was $0. Feature extraction took 25.4 seconds for 1,343 train
recordings (1,345 chunks; full audio duration 13,142.14 s) and 3.47 seconds
for 182 dev recordings (182 chunks; 1,578.42 s). Every audio chunk was pooled;
long recordings were not truncated. Existing model weights and earlier runs
were read-only.

## Data and fitting accounting

Each arm saw 1,343 unique train recordings / 767 sentence groups per epoch.
The random and hard option sets create 2,686 condition rows per epoch; each
recording appears once in each condition per epoch. Joint training completed
27 epochs / 1,134 optimizer updates (72,522 condition-row exposures); its
selected epoch 19 checkpoint corresponds to 798 updates and 51,034 row
exposures. Text-only completed 15 epochs / 630 updates (40,290 exposures); its
selected epoch 7 checkpoint corresponds to 294 updates and 18,802 exposures.
Checkpoint selection used minimum mean validation sentence-group NLL across
both option conditions, with patience 8 and `min_delta=1e-4`. Both saved
checkpoints reloaded with matching validation logits.

### Learning curve

The validation column is mean sentence-group NLL over random and hard
conditions. Train CE/Brier are rolling fit-set measurements, not a fixed
generalization gap.

| Arm | Epoch | Train CE | Train Brier | Dev macro group NLL |
|---|---:|---:|---:|---:|
| Joint | 1 | 1.3880 | 0.7508 | 1.3831 |
| Joint | 5 | 1.1032 | 0.5980 | 1.2980 |
| Joint | 10 | 0.2762 | 0.1168 | 0.9609 |
| Joint | 15 | 0.0542 | 0.0085 | 0.9388 |
| Joint | **19 selected** | 0.0240 | 0.0017 | **0.9092** |
| Joint | 23 | 0.0134 | 0.0006 | 0.9248 |
| Joint | 27 stopped | 0.0085 | 0.0002 | 0.9184 |
| Text-only | 1 | 1.3893 | 0.7515 | 1.3875 |
| Text-only | 5 | 1.3752 | 0.7444 | 1.3628 |
| Text-only | **7 selected** | 1.3684 | 0.7407 | **1.3557** |
| Text-only | 10 | 1.3610 | 0.7367 | 1.3650 |
| Text-only | 15 stopped | 1.3542 | 0.7329 | 1.3605 |

Both arms stopped after validation patience expired. The joint train loss kept
falling while dev NLL stopped improving after epoch 19: overfitting is
present. Text-only stayed near four-choice chance on both fit and dev.

## Selected-checkpoint validation metrics

All values are sentence-group level (`n=68` per condition), with recordings
within each sentence averaged before scoring.

| Arm | Options | Accuracy | NLL | Brier | ECE-15 | Mean confidence |
|---|---|---:|---:|---:|---:|---:|
| Joint | Random length-matched | 66.18% | 0.8268 | 0.4625 | 0.1505 | 0.6816 |
| Text-only | Random length-matched | 35.29% | 1.3604 | 0.7370 | 0.1031 | 0.2980 |
| Joint | Phoneme/lexical hard | 61.76% | 0.9916 | 0.5265 | 0.1338 | 0.7111 |
| Text-only | Phoneme/lexical hard | 30.88% | 1.3511 | 0.7318 | 0.0519 | 0.3031 |

Joint minus text-only paired target-group bootstrap (2,000 replicates, seed
17) was positive for accuracy and lower for NLL/Brier on both conditions.
For hard options, the 95% percentile intervals were accuracy `+14.7 to +47.1`
percentage points, NLL `-0.628 to -0.049`, and Brier `-0.331 to -0.079`. For
random length-matched options: accuracy `+16.2 to +45.6` points, NLL `-0.719
to -0.345`, Brier `-0.381 to -0.167`. These intervals condition on the
selected checkpoint and the same exposed dev set; repeated distractor
transcripts are not represented as clusters, so intervals may be too narrow.

## Does the joint readout use audio?

The selected joint checkpoint was evaluated unchanged with the proper audio,
zero audio features, and a deterministic cyclic swap to audio from a different
sentence group. Accuracy / NLL / Brier / ECE-15:

| Audio input | Random length-matched | Phoneme/lexical hard |
|---|---|---|
| Correct audio | 66.18% / 0.8268 / 0.4625 / 0.1505 | 61.76% / 0.9916 / 0.5265 / 0.1338 |
| Zeroed | 30.88% / 2.1175 / 0.9487 / 0.3627 | 36.76% / 1.8862 / 0.9031 / 0.3143 |
| Other sentence audio | 22.06% / 2.8084 / 1.1711 / 0.5137 | 26.47% / 2.5356 / 1.0173 / 0.3886 |

The audio interventions degrade all reported metrics; the paired intervals for
correct audio minus zero/shuffled audio exclude zero on this same dev set. This
supports real audio dependence for this constructed transcript task. It does
not establish general audio understanding or OOD robustness. Since this is the
selection dev set, treat the intervention as a diagnostic, not an independent
test.

## Capacity and remaining gates

The model totals 55,494,785 resident parameters (37.76M Whisper + 17.39M
MiniLM + 0.344M readout), of which 344,321 were trainable. The two frozen
float32 weight files plus joint checkpoint total 222,010,464 bytes before
tokenizer, config, code or runtime; this exceeds the provisional 200 MB package
target. The encoder weights are shared pretrained representations, not a
merged single backbone. No quantization or multi-output/cross-attention branch
was added.

This result supports continuing task-specific audio/text data work, but does
not justify expanding architecture capacity yet. Hard options lower accuracy
and worsen NLL/Brier; calibration remains weak, and joint train/dev divergence
shows overfitting. Next evidence should come from a larger independent group
set or a separately defined, non-exposed test cohort, plus data with
human-verified audio decisions beyond transcript matching. Do not reuse these
68 exposed dev groups as a blind final evaluation.

## Artifact files

External output directory:
`C:\CodexArtifacts\pretrained-reuse-r2-active\fleurs-transcript-patha-v0-attempt-01`.

- `run-report.json` SHA-256
  `bfab4bac54977c13594753f72e471ef17a87edea943cc22ad9db1fc4eb00604c`.
- `training-history.json` SHA-256
  `b32c3fc60d80bfae587146a379d4eec9e519bdfe4bc02703451eb1a5e4632e50`.
- `predictions.jsonl` SHA-256
  `0abe1680eab282a7f39b642cb2e60f8371a118c4d41f466ac15b85df5d7184a5`.
- Joint checkpoint SHA-256
  `34670a31b5a204636b97b367b8c0c6fc5c4358925a5a34af6eeb24717853375f`.
- Text-only checkpoint SHA-256
  `52e62a30a068879fb1f8a7722dd3ff18f8369af0d81615220e510bfed13c4acd`.
- Audio/text frozen feature caches and effective config are hashed in
  `run-report.json`.

No media, model weights, or checkpoint binaries were added to Git. The prior
attempt-04/05/06 manifests and all legacy runs remain preserved and untouched.
