# VizWiz TRAIN answerability vote-panel reproducibility — 2026-12-10

## Finding

An exact combinatorial re-partition of the ten recorded crowd votes into two
disjoint panels of five finds an 11.84% strict-majority disagreement rate over
the frozen 15,392-row TRAIN split. The rate is concentrated in the publisher's
`unanswerable` type: **23.76%**, versus 7.42% for `other`, 8.65% for `yes/no`,
and 4.46% for `number`. This is evidence that the binary answerability target
is less stable for unanswerable examples under the existing annotation votes.
It is relevant to the weak unanswerable-class validation result, but does not
show that the publisher labels are wrong or that annotation noise is the sole
cause of model errors.

| TRAIN answer type / publisher label | Rows | Disagreeing panel allocations | All allocations | Disagreement rate |
|---|---:|---:|---:|---:|
| Unanswerable / unanswerable | 4,149 | 248,454 | 1,045,548 | 23.7630% |
| Other / answerable | 10,152 | 189,828 | 2,558,304 | 7.4201% |
| Yes/no / answerable | 823 | 17,940 | 207,396 | 8.6501% |
| Number / answerable | 268 | 3,012 | 67,536 | 4.4598% |
| **All** | **15,392** | **459,234** | **3,878,784** | **11.8396%** |

## Method and limits

For each row, every distinct assignment of five of its ten recorded votes to
panel A was enumerated (`C(10,5) = 252`); the other five votes form panel B.
Each panel's binary answer is the strict majority of literal normalized
`unanswerable` versus all other responses. The estimate is exact over these
finite allocations and uses the existing vote-count histogram; no per-row
text, identifiers, or answer strings were emitted.

The panels are a partition of the same ten recorded votes, not newly sampled
annotators. Annotator independence and professional adjudication are unknown.
The disagreement rate is not a confidence interval, model-accuracy ceiling,
or label-error rate. It must not be used to relabel or filter examples, choose
a checkpoint, or claim that the data alone explains model performance.

This diagnostic reads only the already frozen internal TRAIN vote aggregate.
It does not load image pixels, publisher validation/test annotations, the
sealed audit, predictions, or a model. It does not change the training corpus
or make VizWiz a general Decision benchmark. No GPU or paid compute was used.

## Reproduction and artifacts

The script pins the input aggregate SHA-256 and its TRAIN/split hashes, checks
TRAIN-only scope and histogram totals, and writes a new result file
exclusively:

```powershell
python -m scripts.pretrained_reuse.audit_vizwiz_train_vote_panel_reproducibility `
  --vote-summary D:\CodexArtifacts\pretrained-reuse-r2-local\vizwiz-train-vote-distribution-20261207-attempt-01\summary.json `
  --output C:\CodexArtifacts\pretrained-reuse-r2-local\vizwiz-train-vote-panel-reproducibility-20261210-attempt-01\result.json
```

- Input vote aggregate SHA-256: `804552f2a86a8bd13762935e68bf82e7d3c234cbbcaa9ac0fe310cc3f754c64d`.
- TRAIN JSONL SHA-256: `7526cfeec4dd6c35ffec18816a421ea1ecb1fb12a6ca364c5b97834fc6230738`.
- Split manifest SHA-256: `86d065c347e0d1db4f6c093f118d90205c41a05806b192e1a7ff5fc6b8a7964f`.
- Result: `C:\CodexArtifacts\pretrained-reuse-r2-local\vizwiz-train-vote-panel-reproducibility-20261210-attempt-01\result.json`.
- Result SHA-256: `ec3a1b08d503635ca7117b6cf754cda73b09d13faf80c5e6bb6d3e02ab37021e`.
- Analysis script SHA-256: `7f29e127285059af01d15e118c99a5eccfa1fa89fa02e166c6d9166500e17b5b`.
- Machine-readable receipt: [`vizwiz-train-vote-panel-reproducibility-20261210.json`](../../manifests/pretrained_reuse/vizwiz-train-vote-panel-reproducibility-20261210.json).

The pre-existing 60-item blinded observability review remains the next
evidence gate for image observability; its response form must be completed and
frozen before opening its answer key. See the
[TRAIN image-quality audit](R2_VIZWIZ_TRAIN_IMAGE_QUALITY_AUDIT_20261129.md).
No new source is admitted for fitting by this diagnostic.
