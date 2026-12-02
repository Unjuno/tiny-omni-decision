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
counting matching distractor pairs. The saved JSON result is
`D:\CodexArtifacts\pretrained-reuse-r2-local\librispeech-train-homophone-audit-20261203-attempt-01\report.json`
with SHA-256
`06bb0042b986b2fd8f1f27a56188644f9f784fcee7a80dd6cd5b9fe81e981453`.

An initial throwaway calculation mistakenly included the target option and
returned a tautological all-match result. It was discarded. The committed
implementation and tests exclude `target_index`; only the corrected result in
this report is valid.
