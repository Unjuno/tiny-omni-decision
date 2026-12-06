# VizWiz train crowd-vote distribution by answer type — 2026-12-07

## Scope and provenance

This CPU-only diagnostic summarizes the ten crowd answers in the frozen
VizWiz training split. It reads no image pixels, model predictions,
publisher-validation/test annotations, or sealed-audit data. It emits only
aggregate counts and vote histograms; no question, answer text, image ID, or
row-level result is written. No labels were changed and no rows were removed.

- Train split: 15,392 rows
- `train.jsonl` SHA-256: `7526cfeec4dd6c35ffec18816a421ea1ecb1fb12a6ca364c5b97834fc6230738`
- Split manifest SHA-256: `86d065c347e0d1db4f6c093f118d90205c41a05806b192e1a7ff5fc6b8a7964f`
- Aggregate receipt:
  `D:\CodexArtifacts\pretrained-reuse-r2-local\vizwiz-train-vote-distribution-20261207-attempt-01\summary.json`
- Receipt SHA-256: `804552f2a86a8bd13762935e68bf82e7d3c234cbbcaa9ac0fe310cc3f754c64d`
- Reproduction: `scripts/audit_vizwiz_train_vote_distribution.py`
- Tests: `tests/test_audit_vizwiz_train_vote_distribution.py`

## Results

For each row, the audit counts how many of ten responses are the normalized
literal `unanswerable`, then computes binary vote entropy. “Support” means a
strict crowd majority agrees with the publisher's binary answerability label;
a 5-to-5 vote is a tie.

| Publisher answer type | Binary label | Rows | Majority support | Conflict | Tie | Mean vote entropy (bits) |
|---|---|---:|---:|---:|---:|---:|
| unanswerable | unanswerable | 4,149 | 3,663 (88.3%) | 49 (1.2%) | 437 (10.5%) | 0.7070 |
| other | answerable | 10,152 | 9,862 (97.1%) | 0 | 290 (2.9%) | 0.2994 |
| yes/no | answerable | 823 | 803 (97.6%) | 0 | 20 (2.4%) | 0.4080 |
| number | answerable | 268 | 267 (99.6%) | 0 | 1 (0.4%) | 0.3106 |

The train-only crowd-vote ambiguity is concentrated in the publisher's
unanswerable answer type. This is consistent with the observed difficulty on
the model's unanswerable class and gives a concrete data-quality reason to
prioritize visual-observability review and annotation analysis before changing
model branches or losses. It does **not** establish that those labels are
wrong: the ten crowd responses are not independent expert adjudication, and
this binary vote summary cannot determine whether the image contains enough
visual evidence.

This is descriptive evidence from the already-used train split, not an
independent quality estimate, validation result, or basis for model selection.
The 60-item blinded train-only observability form remains blank; its separate
answer key remains sealed. Do not tune on these aggregates or reopen the
exposed development IDs.

## Reproduction

```powershell
python scripts/audit_vizwiz_train_vote_distribution.py `
  --train-jsonl D:\CodexArtifacts\pretrained-reuse-r2-local\vizwiz-splits-20261129-attempt-01\train.jsonl `
  --output D:\CodexArtifacts\pretrained-reuse-r2-local\vizwiz-train-vote-distribution-20261207-attempt-01\summary.json
```

The script pins the exact train-split hash, refuses non-`train.jsonl` inputs,
and creates the output exclusively so the receipt cannot be overwritten.
