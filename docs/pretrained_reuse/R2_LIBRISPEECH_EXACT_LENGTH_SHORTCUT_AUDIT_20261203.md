# LibriSpeech exact-length construction shortcut audit — 2026-12-03

## Purpose

This read-only construction audit checks whether the exact-word-count choice
condition actually removes simple answer cues. It read only the pinned train
and exposed validation task JSONL files. It loaded no audio, features, or model,
and did not inspect the sealed audit. No task generation or model selection was
changed based on these measurements.

## Integrity checks

- Train: 13,902 rows; SHA-256 `e1c068a77d89f40b028954a3f5fc0bc340273a2cc1b011bd6b86d556c2a19164`.
- Validation: 3,467 rows; SHA-256 `275216551a02203bc9159ebd2cc1046d7a0160203ee66c17f36ed6e6f146838c`.
- Target text matched the indexed option in every row; no duplicate normalized choices.
- Exact-word-count rows had no word-count mismatch.
- All rows are retained; fallback status is separately counted.

| Split | Exact word-count | Flagged fallback | Position counts (0,1,2,3) | Majority-position accuracy |
|---|---:|---:|---|---:|
| Train | 13,877 | 25 | 3,499 / 3,500 / 3,406 / 3,497 | 25.18% |
| Validation | 3,444 | 23 | 870 / 899 / 856 / 842 | 25.93% |

## Length-only baselines

For each row, a deterministic shortest, longest, or median-length rule selects
among tied options uniformly. This is a text-metadata diagnostic, not an audio
model or acoustic baseline.

| Split | Word shortest | Word longest | Word median | Character shortest | Character longest | Character median |
|---|---:|---:|---:|---:|---:|---:|
| Train | 25.04% | 24.96% | 25.00% | 19.53% | 24.31% | 28.06% |
| Validation | 25.07% | 24.92% | 25.00% | 20.67% | 23.48% | 27.91% |

Exact word-count matching neutralizes these simple word-count rules at the
four-choice chance level. However, a character-count median heuristic remains
above chance on both splits (28.06% train; 27.91% validation). The candidate
condition therefore removes one targeted shortcut but does not eliminate
surface-form cues. The small validation target-position imbalance is also
reported rather than silently assumed to be exactly uniform.

These aggregate heuristics do not diagnose phoneme quality, lexical ambiguity,
transcription correctness, or whether the audio supports the target. Further
condition design must use a new source-grouped development set or be frozen
before looking at another untouched evaluation. Do not tune against this
exposed validation result.

## Reproduction

Command:

```powershell
python -m scripts.pretrained_reuse.audit_librispeech_exact_length_shortcuts `
  --train D:/CodexArtifacts/pretrained-reuse-r2-local/librispeech-exact-length-candidates-20261203-attempt-02/train.jsonl `
  --validation D:/CodexArtifacts/pretrained-reuse-r2-local/librispeech-exact-length-candidates-20261203-attempt-02/validation.jsonl `
  --output D:/CodexArtifacts/pretrained-reuse-r2-local/librispeech-exact-length-candidates-20261203-attempt-02/shortcut-audit.json
```

- JSON report SHA-256: `2E733CE673BE026D25ADC3AC06C82FC853B2B1E7C78C3AF35DBA0CB8CFF274A7`.
- Audit source SHA-256: `E5DA9A0EB2A782EF86182FD8C632E02537E1FF04321FD5A3576B769CFF215A58`.
- Tests: focused exact-length, builder, and existing choice-bias tests; 12 passed.
- Ruff: passed after formatting.
- No GPU, paid compute, training, or external data access was used.

