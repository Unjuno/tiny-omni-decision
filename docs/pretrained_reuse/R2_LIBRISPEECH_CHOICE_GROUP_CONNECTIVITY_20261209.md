# LibriSpeech choice-source group connectivity audit — 2026-12-09

## Finding

A CPU-only graph audit of the frozen 352-question train-other-500 development
cohort found that all questions are connected through the source speakers (and
therefore source chapters) used by the target or by a distractor. This holds
for the hard-negative bank, the random-negative bank, and both banks together.
The materialized question set cannot be divided into multiple source-disjoint
folds after choice construction.

| Choice bank | Questions | Unique source speakers/chapters | Connected components | Largest component | Maximum questions touching one group |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hard negatives | 352 | 353 | 1 | 352 | 19 |
| Random negatives | 352 | 358 | 1 | 352 | 15 |
| Both banks | 352 | 358 | 1 | 352 | 30 |

The speaker and chapter counts match because the LibriSpeech IDs identify each
chapter by its speaker/chapter pair. Book identity was not separately joined
and remains unknown in this audit.

## Method and immutable input

The audit reads only `evaluation-examples.jsonl`, inspects target and donor
sample IDs, and builds a graph whose nodes are questions. Questions are joined
when any target or donor uses the same speaker (or chapter). Connected
components are counted with union-find. No transcripts, audio, predictions,
model weights, or validation scores are read. No inference, training, or
sealed-audit access occurred.

- Input SHA-256:
  `d5e8825b420658d90d00a4ec57b177d4590c6dde9fe36df3c0c7823b47c990f7`.
- Input rows: 352.
- Machine result SHA-256:
  `94acde02911cfe349499d5058b0b88419f4fc4e31bfb9b31b351b757b084d5cc`.
- Audit implementation SHA-256:
  `b0ee07b4a3fa54e873b8b86b1e957e11f43dd594f95639a422a549ae3260f4cc`.
- Test file SHA-256:
- Final immutable audit output:
  `C:/CodexArtifacts/librispeech-other500-choice-group-connectivity-20261209-attempt-02/audit.json`.
- External result:
  `C:/CodexArtifacts/librispeech-other500-choice-group-connectivity-20261209-attempt-01/audit.json`.

Reproduction:

```powershell
python scripts/pretrained_reuse/audit_librispeech_choice_group_connectivity.py `
  --examples C:/CodexArtifacts/librispeech-other500-audio-hardneg-20261209-attempt-01/evaluation-examples.jsonl `
  --output C:/CodexArtifacts/librispeech-other500-choice-group-connectivity-20261209-attempt-02/audit.json
```

The regression tests use synthetic IDs and verify both speaker- and
chapter-mediated joins. Six CPU tests passed; Ruff passed for the new script
and tests.

## Interpretation and next data rule

This does not invalidate the already reported paired hard-versus-random model
scores, and it does not prove that donor-source reuse caused those scores. It
does narrow the uncertainty interpretation: resampling the 352 target
speakers while keeping the choice banks fixed estimates variation conditional
on those banks. It is not an independent resample of the full target-plus-
distractor source-generation process. The earlier accuracy, NLL, Brier, and
ECE results remain exposed development diagnostics; they were not recomputed.

For a new LibriSpeech comparison, assign speakers and chapters to train,
validation, and audit partitions **before** selecting targets or generating
distractors. Construct each choice bank entirely within its assigned
partition, then verify target/donor group isolation and normalized-text
overlap. If group-safe partitioning leaves too few valid choices, report that
support limit instead of reusing cross-partition donors.

This is an audio-text data-integrity finding only. It does not supply the
rights-cleared, aligned, both-input-required video/audio task still needed for
R2 multimodal admission. It makes no general quality claim and does not
justify a BERT sweep or model promotion.
