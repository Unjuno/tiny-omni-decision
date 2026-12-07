# R2 Numeric TRAIN Semantic Label Audit — 2026-12-08

## Result

The pinned frozen synthetic numeric TRAIN corpus passed an independent,
label-blind semantic consistency check: all 8,192 saved targets matched the
answer derived from each question, state, and supplied options. The check also
confirmed that reversing option order did not change the derived answer.

This is evidence that the generator's labels are internally consistent. It is
not evidence of real-world data quality, task utility, model accuracy, or
multimodal integration. The examples are synthetic structured-state decisions.

## Scope and method

- Input: `C:/CodexArtifacts/pretrained-reuse-r2/condition-relevance-corpus-01/numeric_train.jsonl`
- SHA-256: `c34b0d5ff04707b5af059f0886117583efd59808f5ec217fd995333aab644f9d`
- 8,192 TRAIN rows, 1,024 states, eight semantic task types.
- The answer oracle receives only question text, state JSON, and option text.
  It derives all answers before reading stored targets, supports all tied
  extrema as valid answers, and treats an explicit “no item qualifies” answer
  as valid when no item satisfies the filter.
- Reverse option-order invariance was checked for every row.
- No validation, calibration, test, sealed-audit, model, or prediction data was
  read. No training, optimizer updates, GPU, or media access occurred.

## Findings

| Measure | Result |
| --- | ---: |
| Rows / distinct states | 8,192 / 1,024 |
| Supported semantic task types | 8 / 8 |
| Unique-answer rows | 8,192 |
| Saved target matches | 8,192 (100%) |
| Target mismatches / unsupported rows | 0 / 0 |
| Option-order invariance rows | 8,192 / 8,192 |
| Extrema ties | 0 |
| Filter cases with no qualifying item | 211 / 1,024; all 211 targets matched |

Each of the eight tasks contains 1,024 rows over 1,024 distinct states.
Count and filtered-min tasks each contain 201 distinct question strings and
cover integer thresholds 0–200. The filtered-min task has 211 no-qualifier
cases. Semantic answer counts are included per task in the machine manifest.

## Reproducibility

Implementation: `scripts/pretrained_reuse/audit_numeric_train_semantics.py`.
Focused tests: `tests/test_audit_numeric_train_semantics.py` (7 passed); Ruff
passed for both files. The result and machine manifest are recorded at
`C:/CodexArtifacts/pretrained-reuse-r2/numeric-train-semantic-audit-20261208-attempt-02/result.json`.

## Limitation and next step

This resolves only a narrow label-generation concern for one synthetic TRAIN
corpus. It cannot substitute for a rights-cleared, group-disjoint, real task
source. Per ROADMAP R2, do not treat this as justification for another model
fit or as closure of the data-quality gate; continue source admission work for
a concrete product-aligned task and preserve the current frozen data and
model artifacts.
