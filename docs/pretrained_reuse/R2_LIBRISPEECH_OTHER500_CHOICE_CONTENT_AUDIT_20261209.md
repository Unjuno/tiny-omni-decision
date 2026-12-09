# LibriSpeech train-other-500 materialized choice content audit — 2026-12-09

## Finding

A CPU-only audit of the frozen 352-item development cohort verified that both
paired four-choice conditions are structurally consistent with the extracted
official chapter transcripts. All 352 target strings are unique after the
project's transcript normalization. In each condition, all 1,056 distractor
IDs and normalized distractor strings are unique; no distractor duplicates its
target, shares its target speaker or chapter, or disagrees with its referenced
source transcript. The target position is unchanged between the hard and
random conditions. There were zero normalized duplicate-option rows.

This reduces concern that the measured difference between the task-matched
CE and CE+CTC heads was caused by a malformed option list or donor/transcript
join on these 352 rows. It does not prove that the official transcript is
acoustically unambiguous for every clip, that the generated hard negatives
have equal semantic difficulty, or that Whisper has not seen LibriSpeech
during pretraining. That exposure remains UNKNOWN.

## Scope and immutable inputs

- Dataset: OpenSLR SLR12 LibriSpeech `train-other-500`, CC BY 4.0.
- Cohort: 352 targets from 352 unique speakers and chapters.
- Evaluation JSONL SHA-256:
  `d5e8825b420658d90d00a4ec57b177d4590c6dde9fe36df3c0c7823b47c990f7`.
- Extracted source transcript files: 359.
- Deterministic source transcript inventory SHA-256:
  `2c43466a25e38dd8d6c968deabc348a4102a40a2843ef3251cc18c77b86225ec`.
- Aggregate audit receipt SHA-256:
  `b2879708a4d5b861f6a5e18f242ff3ac84d4cbc89fbe63b024c9e7239ec427d9`.
- Audit receipt:
  `C:/CodexArtifacts/librispeech-other500-audio-hardneg-20261209-attempt-01/materialized-choice-integrity-recheck-02.json`.

The audit reads only the fixed evaluation-example JSONL and already-extracted
TRAIN chapter transcripts. It does not load audio, model weights, predictions,
or sealed data. It does not perform inference or training. The earlier
CE-versus-CE+CTC scores remain an exposed development result, not a blind or
sealed estimate.

## Reproduction

```powershell
python scripts/pretrained_reuse/audit_librispeech_other500_materialized_choices.py `
  --dataset-dir C:/CodexArtifacts/librispeech-other500-audio-hardneg-20261209-attempt-01 `
  --output C:/CodexArtifacts/librispeech-other500-audio-hardneg-20261209-attempt-01/materialized-choice-integrity-recheck-02.json
```

The script validates target metadata against LibriSpeech IDs, exact normalized
source transcript joins, four distinct options per question, unique target and
distractor transcripts, target/distractor pool disjointness, group isolation,
and paired target-position preservation. Its CPU unit tests use synthetic
fixtures and do not require the media corpus.

## Interpretation for data selection

The hard-negative cohort's choice construction passes this structural check;
its main remaining weaknesses are the small 352-item development size, the
already-observed status of the cohort, unknown Whisper pretraining exposure,
and lack of human acoustic ambiguity review. The random-condition comparison
also has 13 options longer than the original 64-token training filter, while
the hard condition has none. Therefore the random-versus-hard contrast is not
a clean estimate of distractor difficulty. The matched hard-negative
CE-versus-CE+CTC comparison is not affected by that specific length imbalance.

No data, checkpoint, or prior evaluation result was changed. No model was
promoted.
