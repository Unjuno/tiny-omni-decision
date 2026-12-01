# FLEURS English transcript-choice data preflight — 2026-12-01

## Disposition

**The attempt-04 manifest described below is retained as an audit record, but it
must not be used for model fitting.** A follow-up data-integrity review found
that every dev negative transcript came from the fitting train candidate pool,
while every dev positive transcript was unseen. A text model could therefore
use transcript novelty as a label shortcut. Attempt-05 removed that shortcut
but still left a 40.3% median-word-count heuristic on the hard dev choices.
Attempt-06 controlled option length more tightly but retained only 19 dev
groups, too few for a useful validation selector.

The corrected fit candidate is attempt-07. It reserves 20% of phonemizable
train transcript groups exclusively as dev negative text; those groups are
absent from all fit targets and options. Dev positives and negatives are all
unseen during fitting. All four choices have the same word count and every
distractor has character-length ratio >=0.85 to the target. This leaves 767
train groups / 1,343 recordings and 68 dev groups / 182 recordings. The simple
metadata-only rules score 25.0% on median/word-count cues and 18.4–29.4% on
character-length cues, around four-choice chance (25%). The 68-group dev set
is still small and exposed; its checkpoint-selection metrics are exploratory,
not a blind audit or a stable quality estimate. Do not tune the task further
against these dev results.

Attempt-07 exact hashes, group accounting, option balance and measured
metadata-only baselines are captured in
[`fleurs-transcript-choice-data-preflight-20261201-v2.json`](../../manifests/pretrained_reuse/fleurs-transcript-choice-data-preflight-20261201-v2.json).
Only that corrected manifest may be passed to the Path A fit script.

The pinned FLEURS English train/dev material can support a small audio-plus-text
four-choice transcript-matching Path A development experiment. This is a
single-task probe, not evidence for multimodal multi-head learning, general
speech understanding, or a blind audit. The official FLEURS test split and all
sealed-audit material remained untouched.

The historical attempt-04 task had two material limitations before training:

- CMUdict covers only 1,063 / 1,476 train sentence groups and 120 / 150 dev
  groups. The phoneme-matched policy leaves 1,051 train groups and 119 dev
  groups after requiring three hard distractors.
- On the 119 development groups, the simple rule “choose the option whose word
  count is closest to the four-option median” gets an expected 37.5% on the
  hard set (four-choice chance is 25%). This indicates residual text-only
  structure. Future model results must include an audio-removed/text-only
  control and group-level uncertainty; a high joint score alone would not show
  that the model used audio.

No model, GPU, feature extraction, training, checkpoint selection, or test
payload was used in this preflight. The development examples were read to
construct and inspect the frozen task, so they are exposed development data,
not a blind audit.

## Historical attempt-04 construction (superseded; do not fit)

- Dataset: `google/fleurs`, `en_us`, revision
  `70bb2e84b976b7e960aa89f1c648e09c59f894dd`.
- Train TSV SHA-256:
  `3ccfc83672cc03a835143e325abb38b4163e3a21725bc1a7d1165bc309b95852`.
- Dev TSV SHA-256:
  `9d57ee7e91e9d4c92edb39f6bbea668ef8dc2a3ff96eb510d5580b2ad05d17ec`.
- Train and dev waveform receipts are hash-bound in the machine manifest. They
  verify all audio rows against the pinned archive, zero missing/extra WAVs,
  zero silent/non-finite clips, and the previously audited float32 PCM format.
- CMUdict revision:
  `cmusphinx/cmudict@74790861f652b15e4ac49015a90074ad62a27690`; dictionary
  SHA-256 `81917843c7f44ce2b094ac63873c2c7a4cf802040792c455ba3ca406891c3d22`;
  license-file SHA-256
  `bd4ce8e44170a5f9f481310ca85c51de3c4f851a65e679b40e603b143bd3542a`.
- FLEURS and upstream FLoRes-101 license/attribution evidence and limitations
  are recorded in the [metadata quality audit](R2_FLEURS_ENUS_METADATA_QUALITY_20261201.md).

Each query asks, “Which exact transcript matches the spoken audio?” and has
four unique options. Train and dev targets are grouped by FLEURS sentence ID;
all recordings of a sentence remain together and receive the same option set
and target position. All distractor texts come from train sentence groups in
both conditions. Hard distractors must be from a different sentence, differ by
at most one word, share at least one word, have character-length ratio >=0.65,
and be fully covered by the pinned CMU pronunciation dictionary. The three
hard candidates are ranked by phoneme sequence similarity, vocabulary
Jaccard, and length. Random distractors are seeded, sampled outside that hard
set, and drawn from the same train-only candidate pool. The correct option
position is shared across conditions and balanced by sentence group.

The source split has zero train/dev overlap by sentence ID, normalized text, or
filename. Speaker identity is absent from the TSV; the publisher's
speaker-disjoint claim cannot be independently checked. Do not claim
speaker-disjoint generalization based on this preflight.

## Measured data support

| Split | Source sentence groups | CMUdict-covered groups | Eligible groups | Eligible recordings |
|---|---:|---:|---:|---:|
| Train | 1,476 | 1,063 | 1,051 | 1,845 |
| Dev | 150 | 120 | 119 | 313 |

Exclusions: 413 train and 30 dev groups have at least one word absent from
CMUdict; 12 additional train and one additional dev group lack three eligible
phoneme/lexical/length hard negatives. The existing source audit reports six
train and one dev clips longer than 30 seconds. Among retained task examples,
three train clips exceed 30 seconds and no dev clips do; two train sentence
groups have only over-30-second clips. Any later Whisper feature run must
process full-duration audio through deterministic chunks and aggregate every
chunk; silent 30-second truncation is disallowed.

The realized distractor separation confirms that the policy changes task
difficulty:

| Mean distractor property | Random | Phoneme/lexical/length hard |
|---|---:|---:|
| Phoneme sequence similarity | 0.2431 | 0.3710 |
| Phoneme bigram Dice | 0.2949 | 0.3468 |
| Vocabulary Jaccard | 0.0497 | 0.0776 |
| Word-count difference | 7.03 | 0.68 |
| Character-length ratio | 0.7239 | 0.8992 |

These averages weight each sentence group once, not each repeated audio
recording.

On the 119 dev sentence groups, the target position counts are 30/30/30/29.
Length-only expected accuracy was:

| Dev heuristic | Random | Hard |
|---|---:|---:|
| Longest word count | 27.2% | 12.7% |
| Shortest word count | 25.5% | 14.9% |
| Longest character length | 25.6% | 23.5% |
| Shortest character length | 26.1% | 16.8% |
| Closest to median word count | 19.5% | 37.5% |

Heuristic ties receive fractional credit across tied options. These are
metadata-only diagnostics, not model scores. The hard set reduces some
length shortcuts but creates a median-length shortcut; an audio-removed
pretrained text model is therefore a required control. These exposed dev
diagnostics must not be used for repeated task redesign or model tuning.

## Reproduction and artifacts

- Builder:
  `scripts/pretrained_reuse/build_fleurs_transcript_choice_manifest.py`,
  SHA-256 `cadeb86d28bc631035f55c7add45c66ff498cc1adae36f56615213aa32492d3e`.
- Focused tests:
  `tests/test_build_fleurs_transcript_choice_manifest.py`, SHA-256
  `dc435df09981f316bf4070f1a9cee5963d44bfa13a3c9935d09ca142fded24a6`.
- Manifest: external at
  `C:\CodexArtifacts\pretrained-reuse-r2-active\fleurs-transcript-choice-preflight-20261201-attempt-04\manifest.json`;
  file SHA-256 `941b15822d2cef027a85d36ea89232a4c6fd51b3afb290c59048f3638fc34105`;
  canonical payload SHA-256
  `543355c31a8b85b75002eae7129ebb5c2a1919206843f9eee754766a023d8c4e`.
- Seed: 17. All options, IDs, split and distractor metadata are stored in the
  external manifest; raw transcripts and media are not committed to Git.
- Focused tests: 3 passed. Ruff: passed.
- CPU preflight time: approximately 70 seconds. No GPU or cloud compute.

Reproduction command (PowerShell):

```powershell
$env:PYTHONPATH = ".;src"
python scripts/pretrained_reuse/build_fleurs_transcript_choice_manifest.py `
  --train-tsv C:\CodexArtifacts\pretrained-reuse-r2-active\fleurs-enus-data-quality-20261201-attempt-01\train.tsv `
  --dev-tsv C:\CodexArtifacts\pretrained-reuse-r2-active\fleurs-enus-data-quality-20261201-attempt-01\dev.tsv `
  --cmudict C:\CodexArtifacts\pretrained-reuse-r2\librispeech-dev-clean-hardneg-v0\cmudict.dict `
  --cmudict-license C:\CodexArtifacts\pretrained-reuse-r2\librispeech-dev-clean-hardneg-v0\cmudict-LICENSE `
  --source-receipt C:\CodexArtifacts\pretrained-reuse-r2-active\fleurs-enus-data-quality-20261201-attempt-01\source-receipt.json `
  --train-audio-receipt C:\CodexArtifacts\pretrained-reuse-r2-active\fleurs-enus-patha-audio-20261201-attempt-01\train-waveform-audit.json `
  --dev-audio-receipt C:\CodexArtifacts\pretrained-reuse-r2-active\fleurs-enus-patha-audio-20261201-attempt-01\dev-waveform-audit.json `
  --output C:\CodexArtifacts\pretrained-reuse-r2-active\fleurs-transcript-choice-preflight-20261201-attempt-04\manifest.json `
  --seed 17
```

## Next gate

Before fitting a Decision readout, freeze one implementation and report it
against the train-only label signal and metadata baselines. Evaluation must
compare random and hard options, include an audio-removed/text-only control and
audio permutations, score by sentence group as well as by recording, preserve
the fixed target order, and report Accuracy/NLL/Brier/ECE with sentence-group
bootstrap intervals. This task can assess only the audio/text branch. It does
not justify the user's separate shared-latent output-branch proposal; that
proposal requires a rights-cleared synchronized dataset with independent,
valid labels for its multiple outputs.
