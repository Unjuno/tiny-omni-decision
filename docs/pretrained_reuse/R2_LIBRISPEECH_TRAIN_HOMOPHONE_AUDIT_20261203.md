# LibriSpeech TRAIN homophone audit — 2026-12-03

## Scope

This is a CPU-only, train-only data diagnostic for the frozen LibriSpeech
train-clean-100 four-choice transcript task. It checks whether any **non-target
choice** has the same complete phone sequence as the target under any
combination of pronunciations in the pinned CMU Pronouncing Dictionary. It
does not load audio, model weights, predictions, validation data, test data, or
sealed audit data, and it does not fit or select a model.

The immutable inputs were:

| Input | Pin |
|---|---|
| Frozen TRAIN examples | 13,902 rows; SHA-256 `a4d171d36237b44972361ccb0985889a98ddab47731173ddf2aca7ee3559e78c` |
| CMUdict | `cmusphinx/cmudict@74790861f652b15e4ac49015a90074ad62a27690`; SHA-256 `81917843c7f44ce2b094ac63873c2c7a4cf802040792c455ba3ca406891c3d22` |
| CMUdict license file | SHA-256 `bd4ce8e44170a5f9f481310ca85c51de3c4f851a65e679b40e603b143bd3542a` |

The audit preserves every numbered alternate pronunciation, strips stress
digits, and intersects pronunciation automata to compare full phone sequences
without expanding every sentence into a combinatorial list. It validates the
four-choice structure and target index and explicitly excludes the correct
option from distractor matching.

## Result

| Condition | Utterances checked | OOV targets/options | Utterances with exact homophone distractor | Exact distractor pairs | Speakers affected |
|---|---:|---:|---:|---:|---:|
| Random distractors | 13,902 | 0 / 0 | 0 | 0 | 0 / 201 |
| Hard distractors | 13,902 | 0 / 0 | 0 | 0 | 0 / 201 |

The pinned task set contains no exact whole-sentence homophone distractor under
any pronunciation listed in this CMUdict revision. This makes exact dictionary
homophony an unlikely explanation for the gap between random-distractor and
hard-distractor results on this task. It does **not** rule out ambiguity from
actual speaker realization, accents, reductions, recording quality, or
near-homophones; dictionary entries are not acoustic annotations.

## Train-only option-shortcut check

A separate structural audit of the same pinned TRAIN JSONL found balanced
correct-option positions (3,499 / 3,500 / 3,406 / 3,497), no duplicate options
within any question, and no mismatch between `target_text` and its indexed
correct option. A rule that chooses the option whose **word count is closest
to the median of the four choices**, breaking ties uniformly at random, attains
32.07% expected accuracy on hard TRAIN choices versus 25% four-way chance.
The same rule is 25.07% on random TRAIN choices. This identifies a measurable
length cue in the hard-choice construction; it does not estimate held-out
performance or prove that the prior validation text-only model used this cue.
The hard-choice result should therefore not be interpreted as a pure measure
of phonetic discrimination without a matched length-only baseline.

The longest-character-count heuristic reaches 29.13% and median-character-count
reaches 26.90% on hard TRAIN choices; all tested simple length heuristics stay
near 25% on random TRAIN choices. These are descriptive train-set diagnostics
only and were not used to fit, select, calibrate, or revise a model or task.

To test whether length leakage can be reduced without shrinking this cohort,
an independently versioned exact-word-count condition was generated for both
TRAIN and validation. It preserves all rows and old conditions; 13,877/13,902
TRAIN rows and 3,444/3,467 validation rows have exactly matched word counts,
with the remaining rows explicitly flagged as legacy-hard fallbacks. A fixed
existing audio+text readout scored 87.40% on this validation condition versus
92.21% on the old hard condition. This validation was already used in
development, and the model checkpoint's selection provenance is UNKNOWN
because its history/report is missing. The result is diagnostic only and does
not isolate word count as the only changed factor. Details, hashes, predictions,
and limitations are recorded in
`R2_LIBRISPEECH_EXACT_LENGTH_DIAGNOSTIC_20261203.md`.

## Data-quality interpretation

The existing hard condition remains a synthetic, source-grounded exact
transcript selection task over read audiobook speech. Its hard choices are
sampled from other recordings using phonetic, lexical, and length similarity.
The strong Path A result is evidence for this task only. It does not establish
natural speech decision quality, general audio understanding, or performance
on text, image, video, or sensor inputs. Improving data coverage and task
validity remains necessary before making broader quality claims.

## Reproduction and artifacts

Run the CPU audit with `scripts/pretrained_reuse/audit_librispeech_train_homophones.py`;
it rejects any input whose SHA-256 differs from the pins above. Regression
tests cover alternate pronunciations, exclusion of the correct choice, and
counting matching distractor pairs. Option-position and length heuristics are
reproduced with `scripts/pretrained_reuse/audit_librispeech_train_choice_bias.py`;
tests cover tie handling, answer identity, balanced positions, and duplicate
IDs. The saved homophone JSON result is
`D:\CodexArtifacts\pretrained-reuse-r2-local\librispeech-train-homophone-audit-20261203-attempt-01\report.json`
with SHA-256
`06bb0042b986b2fd8f1f27a56188644f9f784fcee7a80dd6cd5b9fe81e981453`.
The choice-bias result is
`D:\CodexArtifacts\pretrained-reuse-r2-local\librispeech-train-homophone-audit-20261203-attempt-02\choice-bias.json`
with SHA-256
`b2732d9e17ec27687a97ae9332b2d1133a0143467c89c0056e120bd6f689396d`.
The exact-length candidate-pool feasibility receipt is
`D:\CodexArtifacts\pretrained-reuse-r2-local\librispeech-train-homophone-audit-20261203-attempt-03\choice-bias.json`
with SHA-256
`d65769ab139750d82eda85fb1202d1b759d67b44e2283c96cbe2fc38331fb36e`.

An initial throwaway calculation mistakenly included the target option and
returned a tautological all-match result. It was discarded. The committed
implementation and tests exclude `target_index`; only the corrected result in
this report is valid.
