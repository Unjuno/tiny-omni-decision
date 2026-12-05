# R2 LibriSpeech option-length shortcut audit — 2026-12-05

## Scope

This is a one-time, CPU-only data diagnostic on the already exposed
LibriSpeech `dev-other` transcript-choice development cohort. It tests simple
text-length-only rules on the frozen random and phonetic-hard-negative choice
sets. It does not load a model, evaluate a model, train, calibrate, select a
checkpoint, or access publisher test/sealed-audit data.

The audit preserves the existing corpus and prediction artifacts. It does not
remove examples or modify the benchmark. Full input and output hashes are in
[`librispeech-option-length-audit-20261205.json`](../../manifests/pretrained_reuse/librispeech-option-length-audit-20261205.json).

## Results

There are 2,114 paired questions, from 91 chapters and 33 speakers. The audit
reverified identical IDs and targets and identical target positions across
conditions; candidate order differs between the random and hard-negative sets.
Target positions are reasonably balanced (547, 525, 521, 521).

| Text-only rule | Random distractors | Phonetic hard negatives | Four-choice chance |
|---|---:|---:|---:|
| Choose fewest words | 27.00% | 14.72% | 25% |
| Choose most words | 22.17% | 15.40% | 25% |
| Choose word count closest to the four-option median | 25.50% | 31.79% | 25% |
| Choose non-space character count closest to its median | 24.71% | 27.76% | 25% |

The hard-negative construction removes the strong shortest/longest cues, but
the target transcript is still the median-length option more often than
expected: a deterministic median-word-count heuristic reaches 31.79%. This is
a modest label-correlated text shortcut. It does not explain the much higher
accuracy of the task-adapted audio model by itself, and it does not establish
whether that model uses audio; a matched text-only control is still needed.

An adjacent frozen **exact-word-count** candidate set provides a useful data
construction control. It contains 13,902 train rows (13,877 exact-word-count,
25 explicitly flagged legacy fallbacks) and 3,467 validation rows (3,444 exact,
23 fallbacks). On that set, target-position and simple word-count rules stay
near four-choice chance (25.00% for median word count); median non-space
character length reaches 27.91%. The source audit reports zero cross-split
sample-ID, audio-asset, speaker, chapter, normalized target-text, all-option
text, or exact donor-ID overlap. The design therefore removes the exact
word-count shortcut and passes these recorded split checks.

There is a separate effective-support concern: the frozen donor graph has 52
connected components in train and 48 in validation, while 3,465/3,467
validation rows reuse at least one distractor donor and the most reused donor
appears 28 times. The largest validation component has 156 rows. These graph
components are a conservative dependence proxy, not a proof that there are
exactly 48 independent statistical units; they do show that row count alone
overstates the evidence available for uncertainty estimates. A future
selection cohort should cap or structurally group donor reuse before fitting,
and compute uncertainty at the frozen donor-component level as well as the
speaker level.

The adjacent Path A fit selected on this same exposed validation set reports
87.54% Accuracy / 0.3797 NLL on the exact-word-count condition. This is
selection-exposed development evidence only. It does not validate the
independence of the donor graph, establish audio necessity, or qualify as
general audio quality.

## Existing fixed-model context

The saved model-evaluation reports on these same exposed IDs show why the
hard-negative condition matters:

- The existing 55,494,785-parameter Path A audio bundle scored 27.29% accuracy
  / 2.5348 NLL on random distractors and 23.79% / 2.5614 on hard distractors.
- A separately selected train-clean-100 task-adapted checkpoint scored 89.92%
  / 0.3867 on random distractors and 79.61% / 0.7651 on hard distractors.
  Both conditions use the same 2,114 IDs, targets, audio, and target positions.

These are already exposed development results, not a blind benchmark. The two
model reports are not a controlled architecture comparison. For the
task-adapted checkpoint, a speaker-paired bootstrap over 33 speakers reports a
hard-minus-random Accuracy difference of -10.30 pp (95% percentile interval
-12.71 to -8.03 pp), NLL difference +0.378 (interval +0.253 to +0.503), and
Brier difference +0.165 (interval +0.126 to +0.205). Treat these as
task-specific development diagnostics only.

## Data provenance and limits

- Source record revision in the frozen examples: `openslr/LibriSpeech` at
  `96519bc4ce8e8a57f84fd03b8833553f51e76dfc`.
- The existing candidate-generation report records 2,862 source rows, 699
  OOV exclusions, 2,163 phonemized rows, 49 incomplete hard-negative rows,
  and 2,114 complete paired rows. Its CMUdict revision and hashes are frozen
  in the referenced local artifacts.
- Hard-negative and random-choice JSONL SHA-256 values are recorded in the
  manifest. Neither corpus file is included in Git.
- No confidence interval was computed for the exploratory length-only rules;
  they were not used to choose or alter the task or model.
- Exact-word-count generation, leakage, heuristic, and donor-connectivity
  receipts are included in the machine-readable manifest. No media or model
  was loaded for those audits.
- `dev-other` is exposed and must not be retuned or relabeled as a new blind
  set. Future data should freeze negative-generation and length-matching rules
  on train-only material, then use a fresh independently grouped validation
  cohort. Keep the difficult cases and report the text-only control alongside
  the audio and joint systems.

## Reproduction

The standard-library-only script consumes the two exact JSONL inputs, checks
unique IDs/choices and target validity, verifies paired IDs/targets/target
positions, and allocates tied heuristic choices fractionally. It refuses to
overwrite an existing output.

```powershell
python scripts/audit_librispeech_option_length_shortcuts.py `
  --random-jsonl D:\CodexArtifacts\librispeech-dev-other-candidate-20261204-attempt-02-hard-negative\random-paired.jsonl `
  --hard-jsonl D:\CodexArtifacts\librispeech-dev-other-candidate-20261204-attempt-02-hard-negative\hard-negative.jsonl `
  --output D:\CodexArtifacts\librispeech-dev-other-candidate-20261204-attempt-07-length-audit\length-audit.json
```

The audit output SHA-256 is `ce815ed3bbe2fdcbc9b09c96e8d71d69a805d34b6b04208b54edf6e041736203`.
Two focused CPU tests pass, and Ruff passes for the audit script and tests.
