# VizWiz train-only crowd-label quality audit — 2026-11-29

## Scope and provenance

This is a data-only diagnostic of the immutable `train.jsonl` from the frozen
VizWiz 75/25 split. It reads no publisher validation/test annotation, no
project sealed-audit label, no image pixels, and no model prediction. It does
not change labels, remove rows, or select a model. Raw questions, answers, and
media IDs are processed only to form aggregates and are not written to the
receipt or this report.

Input: `D:\CodexArtifacts\pretrained-reuse-r2-local\vizwiz-splits-20261129-attempt-01\train.jsonl`

- Rows: 15,392
- Train JSONL SHA-256: `7526cfeec4dd6c35ffec18816a421ea1ecb1fb12a6ca364c5b97834fc6230738`
- Source publisher train annotations SHA-256: `f0725d0dfa790c48ee27fc3884a2a5d39dd79594da7b40a3a02e0612614ab351`
- Split manifest SHA-256: `86d065c347e0d1db4f6c093f118d90205c41a05806b192e1a7ff5fc6b8a7964f`
- Aggregate receipt:
  `D:\CodexArtifacts\pretrained-reuse-r2-local\vizwiz-train-crowd-quality-20261129-attempt-01\train-crowd-quality.json`
- Receipt SHA-256: `e2a70a353cc2764baf88efc3442d2d2ea280a076efdbd1a7d4492781e15bd015`
- Reproduction code: `scripts/audit_vizwiz_train_crowd_quality.py`
- Tests: `tests/test_audit_vizwiz_train_crowd_quality.py`

## Findings

The publisher's binary label is not equally supported across the two classes
by the ten crowd responses. “Agree” means a strict majority of responses are
consistent with the publisher label when an exact normalized `unanswerable`
response is treated as a vote for label 0. A 5–5 division is a tie.

| Publisher label | Rows | Crowd strict-majority agree | Conflict | Tie |
|---|---:|---:|---:|---:|
| Unanswerable (0) | 4,149 | 3,663 (88.3%) | 49 (1.2%) | 437 (10.5%) |
| Answerable (1) | 11,243 | 10,932 (97.2%) | 0 (0.0%) | 311 (2.8%) |

The asymmetry is concentrated in the unanswerable target: over one in ten
label-0 rows has no strict crowd majority. It is not a basis for deleting or
relabeling those rows; crowd responses are not an independent adjudication of
whether the image actually contains enough evidence to answer the question.

There are 363 of 8,843 normalized-question groups with both publisher labels,
covering 5,938 train rows. For those repeated question strings, the answer
changes with the image-specific record, so question-only shortcuts cannot
represent the target consistently. This is evidence that image grounding is
necessary for this task design, not proof that each individual label is
visually observable.

The median number of distinct normalized answer strings per row is 3 for the
unanswerable class and 5 for the answerable class. This is a literal
NFKC/casefold/whitespace normalization count; semantically equivalent answers
may remain distinct. `answer_confidence` values are annotator confidence labels
attached to individual answers, not probabilities that the binary answerability
label is correct, and are preserved only as aggregate counts in the receipt.

## Interpretation and next data gate

These results reinforce the Path A finding that negative/unanswerable examples
are the main label-quality risk. The frozen-feature model's 45.6% validation
accuracy on the unanswerable class cannot be attributed solely to model
capacity: the train annotations themselves show substantially weaker crowd
consensus for that class. Conversely, the 363 mixed-label question groups make
this a real image-conditioned task rather than a text-only benchmark.

The next useful evidence is a blinded visual-observability review of the
predeclared, stratified sample from the **train split only**, including
crowd-agree, tie, and conflict cases from both labels. A 60-item offline packet
is now ready; its design, local path, and hashes are in the
[review-packet record](R2_VIZWIZ_BLINDED_OBSERVABILITY_REVIEW_20261129.md).
Reviewers should record whether the image supports the question, whether
answerability is visually decidable, and whether the image is
degraded/occluded, without seeing the publisher label or crowd answers. Keep
all original rows and the current model validation intact. The response form is
blank; do not open its separately stored key until the response CSV is frozen.
If no independent reviewer is available, retain `UNKNOWN` for visual
observability; do not infer it from model errors.

No additional training or validation selection follows from this audit. The
Path A result remains task-specific exposed-development evidence; publisher
validation labels remain unopened and the overall R0–R8 goal remains unmet.
