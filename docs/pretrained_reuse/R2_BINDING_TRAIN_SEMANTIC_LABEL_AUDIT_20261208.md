# R2 Binding TRAIN Semantic Label Audit — 2026-12-08

## Result

The pinned frozen 40-choice binding TRAIN set passed an independent,
label-blind consistency audit. For each of 8,192 rows, the answer was derived
from only its question, structured state, and displayed option text. The
derived answer matched both the stored target and target ID in all rows, and
reversing candidate order did not change the answer.

This raises confidence in the synthetic task generator's internal label
consistency. It does not demonstrate natural-language generalization, visual
grounding, real-world decision quality, or multimodal fusion.

## Scope and method

- Input: `C:/CodexArtifacts/pretrained-reuse-r2/condition-relevance-corpus-01/binding_train.jsonl`
- SHA-256: `89f1f2dff2a3ea1bdddc8a488fab454889a3a04cc803e34962937597db3b91e1`
- 8,192 TRAIN rows over 512 states, with 2,048 rows each for color, count,
  shape, and texture.
- The oracle maps the visible question wording to a requested state field,
  parses each visible option into a field/value candidate, and selects the
  requested field's value from the state. It does not use stored target,
  target ID, field, option IDs, or supervision to derive the answer.
- All answers were re-derived after reversing option order.
- No validation, calibration, transfer, or sealed-audit data were read. No
  model, prediction, training, GPU, or media was used. Frozen corpus files were
  not modified.

## Findings

| Measure | Result |
|---|---:|
| Rows / distinct states | 8,192 / 512 |
| Supported fields | 4 / 4 |
| Stored target and target ID matches | 8,192 (100%) |
| Mismatches | 0 |
| Option-order invariance | 8,192 / 8,192 |
| Rows per field | 2,048 each |
| Question strings per field | 6 each |

Value frequencies vary within the finite state sample; the audit reports them
in the machine result rather than changing or rebalancing the corpus. The
binding corpus has 40 candidates and asks which one expresses a selected
property. It is useful for checking target routing and output-loss plumbing,
but it is synthetic structured-state text, not four independent modalities.

## Implication for shared-latent, multi-output experiments

The proposed shared representation with specialized output branches is a
testable multi-task design. This corpus can support a narrow CPU/GPU experiment
with four property-specific decision losses over the same structured state;
it cannot validate audio generation, drawing, motion imitation, future-state
prediction, or cross-modal feedback. Those objectives need paired inputs and
independently verified targets. The recent AVPS Path A result also found no
measurable paired-audio benefit on its six-room development cohort, so adding
cross-attention or modality-specific losses on that evidence alone would not
be justified. First secure an admissible, grouped dataset with multiple
verified outputs per observation; then compare a shared decision head against
task-specialized heads and report per-task metrics and gradient interaction.

## Reproduction

Implementation: `scripts/pretrained_reuse/audit_binding_train_semantics.py`.
Focused CPU tests: `tests/test_audit_binding_train_semantics.py` (4 passed);
Ruff passed. The full audit result is stored outside Git at
`C:/CodexArtifacts/pretrained-reuse-r2/binding-train-semantic-audit-20261208-attempt-01/result.json`.
Its SHA-256 and the code/input hashes are recorded in
`manifests/pretrained_reuse/binding-train-semantic-label-audit-20261208.json`.

## Limits and next step

This audit resolves a narrow concern about labels in one frozen TRAIN pool. It
does not close the R2 source-admission gate, justify a new model fit, or support
the requested 95–98% multimodal quality target. Continue prioritizing
rights-cleared, source-grouped data that provides multiple independently
checkable targets for the same observation. Keep all existing validation and
audit partitions isolated.
