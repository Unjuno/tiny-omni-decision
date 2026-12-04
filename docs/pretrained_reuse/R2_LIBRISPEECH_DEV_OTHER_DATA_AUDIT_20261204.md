# LibriSpeech dev-other data audit (2026-12-04)

## Purpose and status

This is a data-quality follow-up for audio transcript decisions. It does not
claim general audio reasoning quality, model performance, or a blind result.
The set is public development material. No model inference, fitting, checkpoint
selection, official test archive, or sealed audit was used in this audit.

## Pinned source and construction

- Source: OpenSLR SLR12 `dev-other`, CC-BY-4.0.
- URL: <https://www.openslr.org/resources/12/dev-other.tar.gz>
- Official checksum manifest SHA-256:
  `efe6522682d078fdcfd3c2b3d418a53a89683b342dd5147a769a41a7e021fe3f`.
- Content-derived source revision:
  `96519bc4ce8e8a57f84fd03b8833553f51e76dfc`.
- Archive MD5 (publisher): `c8d0bcc9cca99d4f8b62fcc847357931`.
- Archive SHA-256: `12661c48e8c3fe1de2c1caa4c3e135193bfb1811584f11f569dd12645aa84365`.
- Final JSONL SHA-256:
  `4e2f2d130adac15a8bc8438f9841582b058aae531d1597d5958ed2d9fd667d20`.
- Artifact directory: `D:\CodexArtifacts\librispeech-dev-other-candidate-20261204-attempt-01`.

## Data-integrity findings

The initial candidate had 2,864 utterances (33 speakers, 91 chapters, 2,864
audio assets, 2,862 normalized transcripts). Comparison with the previously
exposed `dev-clean` set found one exact normalized transcript shared by two
`dev-other` utterances. There were no shared speakers, utterance IDs, or audio
hashes. Both utterances were removed, and the repeated transcript was excluded
from the distractor pool before regenerating choices.

The resulting 2,862-row corpus has 33 speakers, 91 chapters, 2,862 distinct
audio assets, and 2,861 normalized transcripts. The final audit reports zero
speaker, utterance-ID, audio-SHA256, or normalized-content overlap with both
the prior `dev-clean` evaluation and the existing `train-clean-100` corpus.
All media files were present, SHA-256 checked, and verified as 16 kHz mono;
four-option/one-target invariants passed. Details and the exclusion proof are
in the artifact directory's `split-source-overlap-audit.json` and
`integrity-review-content-disjoint-v1.json`.

## What this says about the data

The audit materially improves exposure separation, but it does not make this a
strong general-purpose audio benchmark. LibriSpeech is read English audiobook
speech; transcript selection can be solved with speech recognition and does
not test sound-event understanding, natural dialogue, or audio-video fusion.
The paired hard-negative and frozen-model diagnostic below is complete, with
important limits. Do not tune on this public set or promote its result to a
general audio claim.

## Paired hard-negative coverage and frozen-model diagnostic

Pinned CMUdict revision
`cmusphinx/cmudict@74790861f652b15e4ac49015a90074ad62a27690` was verified by
SHA-256 (`81917843c7f44ce2b094ac63873c2c7a4cf802040792c455ba3ca406891c3d22`);
its license file hash is
`bd4ce8e44170a5f9f481310ca85c51de3c4f851a65e679b40e603b143bd3542a`.
Of 2,862 examples, 2,163 were fully covered by CMUdict. A complete set of three
different-speaker, different-chapter phonetic/lexical/length distractors was
available for 2,114 examples (73.9% of all rows). Of the remaining phonemized
examples, 26 had no qualifying distractor, 13 had one, and 10 had two. The 699
CMUdict-OOV rows were not approximated or counted as phonetic matches.

The paired random and hard sets have identical 2,114 sample IDs, targets, audio
identities, order, and target-option positions. A fixed Speech Commands Path A
checkpoint was evaluated once on each condition, with no training or
calibration. It is an out-of-domain control for read-speech transcript
matching, not a model expected to excel on this task:

| Condition (4 choices; n=2,114) | Accuracy | NLL | Brier | ECE-15 | Mean confidence |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random distractors | 27.29% | 2.5348 | 1.0598 | 0.4329 | 0.7058 |
| Phonetic/lexical/length hard negatives | 23.79% | 2.5614 | 1.1049 | 0.4716 | 0.7089 |

Four-choice chance accuracy is 25%. The model is near chance on both conditions
and poorly calibrated; this comparison measures neither the attainable quality
of a task-matched audio model nor a universal effect of hard negatives. On this
specific weak model, the hard set reduced Accuracy by 3.5 percentage points. A
speaker-cluster paired bootstrap (2,000 replicates, seed 17; 33 speaker groups)
put the Accuracy difference at -5.62 to -1.54 points, Brier difference at
+0.022 to +0.070, and ECE difference at +0.016 to +0.061 (hard minus random).
NLL difference was +0.027, with interval -0.039 to +0.092. The small number of
speakers makes these intervals low-power and they are conditional on an exposed
development set.

Frozen model: Speech Commands Path A bundle, 55,494,785 resident parameters,
readout SHA-256
`4efa7939a686ad97b38f9eec0b8171e6e62d125ba4eb373e5d83e33ac4df42c7`.
RTX 3080 Laptop GPU inference took 187.0 seconds after 0.92-second model load;
peak allocation was 380,225,024 bytes. The prediction and run reports are at
`D:\CodexArtifacts\librispeech-dev-other-candidate-20261204-attempt-03-eval`;
`report.json` SHA-256 is
`7431090741258f7fb4bd1ab212f0c08afbbf8e76504ecb46ccb46d1777b6be59`.

For a task-matched comparison, the already-selected frozen Path A joint
checkpoint trained on LibriSpeech train-clean-100 was also applied once to the
same 2,114 paired dev-other examples. The checkpoint remained untouched; its
selected weights were verified against the recovery receipt at SHA-256
`e09a40be94710b58e300508664b1b6ba0dc1088d29703221ba4be587be1cbfa6` (selected
epoch 11). No dev-other training, calibration, checkpoint selection, or
test/audit access occurred.

| Condition (same 4 choices; n=2,114) | Accuracy | NLL | Brier | ECE-15 | Mean confidence |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random distractors | 89.92% | 0.3867 | 0.1591 | 0.0598 | 0.9580 |
| Phonetic/lexical/length hard negatives | 79.61% | 0.7651 | 0.3239 | 0.1250 | 0.9203 |

Hard minus random differences from a speaker-cluster paired bootstrap (2,000
replicates, seed 17; 33 speaker groups) were: Accuracy -10.30 points (95% CI
-12.71 to -8.03), NLL +0.378 (CI +0.253 to +0.503), Brier +0.165 (CI +0.126 to
+0.205), and ECE +0.065 (CI +0.044 to +0.087). The intervals are low-power
because only 33 speakers are represented, and the source is an exposed
development set.

This is direct evidence that random distractors make this exact transcript
choice task materially easier for the task-adapted model. The model still falls
short of 95% on dev-other hard negatives; do not infer that the data alone is
the only cause. The held-out source is `dev-other` rather than the `dev-clean`
validation used for checkpoint selection, and the result may reflect acoustic,
lexical, and reading-style shift. The exact model/runtime package is about
55.5M resident parameters; this is a task-specific result, not the intended
four-modality model's final quality.

The Path A runtime has a 64-token MiniLM option limit. The evaluation retained
all 2,114 examples and explicitly applied that same runtime truncation. 42 of
2,780 unique question/option strings exceeded the limit; 70 paired rows
contained at least one such choice, and no target transcript exceeded it. This
is recorded as a runtime limitation rather than removing long questions.
Features followed the existing Path A duration-weighted 30-second Whisper
pooling. Extraction took 30.39 seconds; total evaluation took 39.19 seconds;
peak VRAM allocation was 377,683,968 bytes.

The full task-adapted predictions and report are preserved at
`D:\CodexArtifacts\librispeech-dev-other-candidate-20261204-attempt-05-taskadapted-eval`;
`report.json` SHA-256 is
`517de139e2107ffde1fe2edfada87e707a5b8d8078fbb2d3319e02229a8018ab`. The
separate Speech Commands diagnostic above must not be substituted for this
task-matched result.

The data passed an integrity gate but remains a narrow read-speech task with
CMUdict OOV exclusions and limited speaker diversity. Do not use this exposed
dev-other set to select or retune the evaluated model.

## Reproduction and code validation

The builders accept explicit artifact paths so the corpus and media stay on D:;
they do not need to write into the full C: workspace. Focused CPU tests passed:
12 tests. The full suite completed with 3,243 passed and 11 skipped; 7 tests
initially failed because they wrote through Windows' default `C:\\Users\\junny\\AppData\\Local\\Temp` while C: was full. Those same 7 tests passed when
`TEMP`/`TMP` were redirected to D:. Ruff and evaluation-catalog validation
passed. No dependencies were installed or upgraded.

Environment: Python 3.11.9, PyTorch 2.6.0+cu124, CUDA 12.4, Transformers
5.6.2, PyAV 18.1.0, NVIDIA GeForce RTX 3080 Laptop GPU (16 GiB). Both inference
diagnostics were local and cost $0. The task-adapted evaluation used 377,683,968
bytes peak allocated VRAM.

The candidate is not yet admitted to an active model-evaluation catalog. This
fixed-model comparison is a diagnostic only; it does not select a checkpoint
or establish product performance.
