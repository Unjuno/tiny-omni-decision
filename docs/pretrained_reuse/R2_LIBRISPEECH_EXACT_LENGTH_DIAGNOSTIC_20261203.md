# LibriSpeech exact-length distractor diagnostic — 2026-12-03

## Purpose and scope

This is a separately versioned data-quality control for the frozen LibriSpeech
train-clean-100 four-choice transcript-matching task. It addresses the measured
word-count cue in the existing hard distractors without replacing or editing
the frozen random/hard conditions. It is not a new natural-audio benchmark and
does not support claims about other modalities.

The new condition matches all four options on exact word count where eligible.
Distractors come from the same split, a different speaker and chapter, a
different normalized transcript, share at least one word with the target, and
have character-length ratio >= 0.65. Candidates are ranked by CMUdict
first-pronunciation phoneme-bigram multiset Dice, vocabulary Jaccard,
character-length ratio, and stable sample ID. Original target positions are
preserved. Rows without three eligible candidates retain the old hard options
and are explicitly flagged; no rows are removed.

## Data construction

Inputs were frozen TRAIN SHA-256
`a4d171d36237b44972361ccb0985889a98ddab47731173ddf2aca7ee3559e78c`, frozen
validation SHA-256
`df2d590b97af91a847f0982c20d1e88a449d289327678f632504db560bcfb6ed`, pinned
CMUdict revision `cmusphinx/cmudict@74790861f652b15e4ac49015a90074ad62a27690`
(SHA-256 `81917843c7f44ce2b094ac63873c2c7a4cf802040792c455ba3ca406891c3d22`),
and its pinned license file (SHA-256
`bd4ce8e44170a5f9f481310ca85c51de3c4f851a65e679b40e603b143bd3542a`). Train
and validation donor pools were constructed independently. No sealed audit,
test split, media, or model was used during construction.

| Split | Rows retained | Exact word count | Flagged legacy-hard fallback | Unique donor sources | Maximum donor reuse |
|---|---:|---:|---:|---:|---:|
| Train | 13,902 | 13,877 | 25 | 10,913 | 39 |
| Validation | 3,467 | 3,444 | 23 | 2,824 | 28 |

The output validator confirmed stable row IDs/order, unchanged legacy options,
unchanged target indices, distinct choices, same-split donor identity, and
cross-speaker/chapter separation. Artifacts are outside the repository:

- Train JSONL SHA-256: `e1c068a77d89f40b028954a3f5fc0bc340273a2cc1b011bd6b86d556c2a19164`
- Validation JSONL SHA-256: `275216551a02203bc9159ebd2cc1046d7a0160203ee66c17f36ed6e6f146838c`
- Generation report: `D:\CodexArtifacts\pretrained-reuse-r2-local\librispeech-exact-length-candidates-20261203-attempt-02\report.json`
- Generation report SHA-256: `CAAA3431645A616E20416E17AD5023F6FA7E1FB3A223E5B9969B16AE841CDBD1`

## Fixed-checkpoint validation diagnostic

One existing joint audio+text readout was evaluated on the exact same 3,467
validation utterances and cached frozen features for all three choice
conditions. No training, checkpoint selection, calibration, or GPU execution
occurred. Metrics are ordinary utterance-level Accuracy, NLL, multiclass
Brier, and 15-bin ECE.

| Choice condition | Accuracy | NLL | Brier | ECE-15 | Mean confidence |
|---|---:|---:|---:|---:|---:|
| Random distractors | 96.13% | 0.1108 | 0.0596 | 0.0140 | 0.9743 |
| Existing hard distractors | 92.21% | 0.2213 | 0.1176 | 0.0306 | 0.9504 |
| Exact-word-count hard condition | 87.40% | 0.3775 | 0.1866 | 0.0507 | 0.9246 |

The fixed readout loses 4.82 percentage points on the new condition versus the
existing hard condition. This demonstrates that the new validation choices
are harder for this readout and that the old score does not transfer unchanged
to them. It does **not** isolate word-count as the sole causal feature: the
new donor pool and the phonetic/lexical ranking also differ from the old
hard-choice sampling. The new validation was already used in development and
must not be described as blind evidence. The 92.21% old-hard result is
reproduced here for the same checkpoint and IDs, but it is not independent.

Checkpoint provenance is incomplete. The artifact folder contains
`effective-config.json` and `joint-best.pt` but no training history or run
report. The checkpoint SHA-256 is
`e09a40be94710b58e300508664b1b6ba0dc1088d29703221ba4be587be1cbfa6`; whether
it is the intended validation-selected checkpoint is UNKNOWN. Its effective
config records frozen audio/text encoders and a 344,321-parameter readout, but
this does not establish the missing selection history.

## Reproduction and limits

Build the condition with
`scripts/pretrained_reuse/build_librispeech_exact_length_task.py`; evaluate a
fixed checkpoint and cached features with
`scripts/pretrained_reuse/evaluate_librispeech_exact_length_patha.py`. The
evaluation script verifies the pinned baseline validation hash, exact sample
ID order, unchanged legacy choices, target identity, and cached feature
availability. Full per-example predictions and hashes are saved at
`D:\CodexArtifacts\pretrained-reuse-r2-local\librispeech-exact-length-eval-20261203-attempt-01\`.
Evaluation report SHA-256: `00C1C980A8AC54626D13176E1A1EDB3B2E74FEF255565BB8B34EB765DCB88D54`;
predictions JSONL SHA-256:
`EED6A0EE5BBEA666B5F17881BC759E16C481170237D55F42E970ADA324933772`.

The diagnostic is specific to read English audiobook transcript matching.
It does not meet the project’s general multimodal quality objective, does not
establish 95–98% performance, and is not a sealed audit. A future training
comparison would need to train/validate on this exact frozen condition with
selection confined to validation, then use a separate untouched audit set.
