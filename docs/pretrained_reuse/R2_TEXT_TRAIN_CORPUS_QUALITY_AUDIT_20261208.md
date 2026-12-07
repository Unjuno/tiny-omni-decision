# Frozen Text TRAIN corpus quality audit — 2026-12-08

## Scope and result

This read-only audit checks the three frozen Text TRAIN payloads used by the
native-language and condition-relevance paths. It checks row and state
uniqueness, exact target membership, duplicate options, source/task coverage,
and target-position counts. It does not open validation, calibration, transfer,
or sealed-audit payloads; read labels outside the TRAIN rows; load a model; run
inference or training; or use the GPU. No corpus files were changed.

The main positive result is that the three TRAIN pools contain 18,432 distinct
rows, 2,626 distinct canonical states, and no normalized duplicate
state/question/option-set identities within a pool. Canonical states are also
disjoint across the three pools. Every row has a target that exactly matches
one supplied option, with no repeated normalized options in a row. These are
useful integrity checks, not evidence that the generated tasks match a broad
real-world distribution.

## Pinned payloads and coverage

| TRAIN payload | Rows | Unique states | Question strings | Option counts | SHA-256 |
|---|---:|---:|---:|---|---|
| `binding_train.jsonl` | 8,192 | 512 | 24 | 40: 8,192 | `89f1f2dff2a3ea1bdddc8a488fab454889a3a04cc803e34962937597db3b91e1` |
| `numeric_train.jsonl` | 8,192 | 1,024 | 408 | 4: 6,144; 5: 2,048 | `c34b0d5ff04707b5af059f0886117583efd59808f5ec217fd995333aab644f9d` |
| `legacy_train.jsonl` | 2,048 | 1,090 | 1,142 | 2: 412; 3: 31; 4: 1,025; 5: 577; 6: 3 | `a6d363fe4349432ecaf2a29465ee166e7f53ddf577d930884afaa0327df0814c` |

The binding rows cover four fields evenly (2,048 each). Numeric rows cover
eight declared task families evenly (1,024 each). Legacy rows cover seven task
labels and two provenance labels (`original` 1,024; `curriculum` 1,024); its
option-count and task composition is heterogeneous. All three payloads are
synthetic/programmatic structured-state decision data. They add no native
media assets and must not be described as independent physical scenes or as
evidence of natural multimodal quality. The accompanying data contract says
binding has one correct candidate among 40 and retains all 40 candidates.

## Integrity and position findings

| Payload | Duplicate normalized options | Missing exact target | Duplicate normalized row identities | Cross-pool state overlap |
|---|---:|---:|---:|---:|
| binding | 0 | 0 | 0 | 0 |
| numeric | 0 | 0 | 0 | 0 |
| legacy | 0 | 0 | 0 | 0 |

Target positions were counted separately for each option count. Binding's
40-way target counts range from 156 to 260 (expected 204.8 per position if
uniform); numeric's 4-way counts range 1,517–1,563 (expected 1,536), and its
5-way counts range 391–435 (expected 409.6). These are descriptively close to
uniform.

Legacy is different. Its 4-choice target counts are `[312, 220, 265, 228]`
(expected 256.25 each), and its 5-choice counts are `[141, 120, 112, 113, 91]`
(expected 115.4 each). The task-level breakdown is more informative: legacy
`choice` has 4-choice counts `[96, 50, 23, 9]` and 5-choice counts
`[85, 63, 31, 5, 7]`, while `extremum` 4-choice counts are `[144, 102, 128,
138]`. Thus the aggregate position skew is not a corpus-wide constant; it is
partly tied to task construction. We report counts rather than a row-wise
significance test because rows repeat within state groups and the observations
are not independent.

The current pair-scoring path renders and scores each candidate separately;
the candidate's array index is not included in the rendered input. Therefore
position counts alone do not prove that a model can exploit a slot shortcut.
Still, the legacy `choice` skew is a real data-generation warning. Any future
use of these rows should include a candidate-permutation invariance check and
task-stratified reporting. Do not rebalance, remove, or regenerate examples
based on this audit; keep this corpus hash-pinned for historical comparisons.

## Interpretation and next data work

This audit supports row-level integrity and shows that the new binding and
numeric examples are intentionally balanced by their declared task/field
construction. It does not establish independent train/validation group
quality (that requires the relevant split audit), semantic correctness of all
legacy labels, human observability, or external validity. The binding set has
only 24 question strings across 512 synthetic states, so state-combination
coverage is much broader than wording coverage. The legacy position pattern
should be treated as a known limitation, not corrected after looking at model
results.

For the next data-focused stage, prioritize a permitted source with audited
labels and source-held-out groups that maps naturally to supplied-option
decisions. Keep the existing TRAIN/validation/evaluation contracts fixed,
measure candidate-order invariance, and establish annotation reliability and
task coverage before adding model branches or losses. No claim about 95–98%
quality follows from these synthetic training-row checks.

Machine-readable receipt: [manifest](../../manifests/pretrained_reuse/text-train-corpus-quality-audit-20261208.json).
