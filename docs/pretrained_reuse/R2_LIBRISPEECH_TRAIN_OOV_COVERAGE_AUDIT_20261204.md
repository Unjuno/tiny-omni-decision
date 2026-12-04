# LibriSpeech training-only CMUdict coverage audit — 2026-12-04

## Result

A deterministic metadata-only audit scanned transcript files only for the 175
speaker IDs already present in the frozen `train.jsonl`. It did not open
validation speaker files, sealed-audit identities or transcripts, audio media,
model weights, or inference outputs.

| Item | Count / rate |
|---|---:|
| Training speakers | 175 |
| Transcript files under those speakers | 421 |
| Raw unique utterances | 19,917 |
| Utterances with complete CMUdict coverage | 12,449 |
| Utterances containing at least one CMUdict OOV word | 7,468 (37.50%) |
| OOV token occurrences | 10,806 |
| Unique OOV word types | 5,854 |
| OOV share of normalized word tokens | 1.56% |
| Rows outside the current basic English grapheme inventory | 0 |

One normalized target duplicate exists in these training speakers, consistent
with the original corpus preparation removing one duplicate. Frequent OOV forms
include audiobook character/place names and non-English names. This indicates
that the utterance-level exclusion is broad relative to the OOV-token rate.
The current experiment's effective 7,494 training examples are a subset of the
12,449 CMU-covered train utterances and do not use these 7,468 OOV utterances.

## Interpretation

The previous CMUdict phoneme CTC setup cannot cover the full training split.
The normalized transcripts in this train-only audit all fit the existing
`A-Z`, apostrophe, and word-separator grapheme inventory, so a character/grapheme
CTC auxiliary output is a concrete candidate for using OOV transcripts without
an external pronunciation lookup. This audit does not establish that such a
loss improves decision quality. It also did not measure whether OOV targets
have enough source-independent hard distractors.

Do not use these counts to make model-selection decisions on validation or the
sealed audit. Before a grapheme-CTC comparison, keep the current model/result
as a fixed reference, construct a new speaker-disjoint validation cohort, audit
candidate-set difficulty and option shortcuts, and use the same inputs and
validation IDs for all model arms. A source such as LibriSpeech train-clean-360
is only a candidate until archive integrity, license attribution, speaker
separation, and data support are checked. The sealed-audit partition remains
untouched.

## Reproduction and provenance

- Script: `scripts/audit_librispeech_train_oov_coverage.py`
- Script SHA-256: `b3c9b833dce1c75f2038f43c094740d2190f9ee332a5f16ee05eb3613698bc4f`
- Focused CPU tests: `tests/test_librispeech_train_oov_coverage.py`, 2 passed.
- Input train JSONL SHA-256: `2ec8bbb1324f9557d7e2f2e8da10a1728a518194dd5736acdf04e833cc6c13d1`
- Pinned CMUdict SHA-256: `81917843c7f44ce2b094ac63873c2c7a4cf802040792c455ba3ca406891c3d22`
- External report: `D:\CodexArtifacts\librispeech-multitask-decision-v0\train-oov-audit-20261204-attempt-04\report.json`
- External report SHA-256: `089c316ce1df45633609f7dd2015640603b46669812f4e2b8b98302f05dad61a`
- No training, checkpoint change, validation access, sealed-audit access, or audio read occurred.
