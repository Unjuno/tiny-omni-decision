# Snapshot Serengeti fit-label review scorer

## Purpose and safeguards

This scorer accepts two independent completed forms for the pinned, targeted
attempt-03 packet. It is a data-quality adjudication aid, not model evaluation.
The five disagreement cases plus five matched controls are fit-only and
purposive, so their results cannot estimate the rate of label errors in the
full corpus.

Before opening the restricted answer key, the scorer:

- checks the pinned packet-manifest SHA-256 and all ten page hashes;
- checks both sheets have exactly the frozen IDs and order, matching task and
  species fields, valid answers, confidence 1–5, and visibility values;
- rejects missing, duplicate, reordered, or altered responses.

Only after both sheets pass does it verify the pinned key SHA-256 and input
hash binding. The output identifies disagreements, uncertain answers, and
partially/fully obscured cases for adjudication. It never changes training
labels. Reviewer independence cannot be proven from CSV files; the two
reviewers must not discuss cases before submitting their own sheets.

## Reviewer form

Make a separate copy of `review-form.csv` for each reviewer. Keep the row order
and `review_id`, `task`, and `species` unchanged. Fill:

- `answer`: presence is `yes`, `no`, or `uncertain`; count is `1` through `10`,
  `11-50`, `51+`, or `uncertain`;
- `confidence`: integer 1–5;
- `visibility`: `clear`, `partial`, or `obscured` for the event sequence;
- `notes`: optional explanation, without consulting source labels.

Reviewers should use the packet's event-order image pages only. The bottom 12%
is masked, and that can hide evidence; mark visibility `partial` or `obscured`
when necessary. Do not use one person's review to alter labels; disagreements
or uncertain/obscured cases need a separate adjudication decision.

## Run after both reviews are complete

```powershell
python -m scripts.pretrained_reuse.score_snapshot_serengeti_fit_label_review `
  D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\fit-label-review-packet-attempt-03 `
  D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\fit-label-reviewer-one.csv `
  D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\fit-label-reviewer-two.csv `
  D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\fit-label-review-key-attempt-03\answer-key.json `
  --output D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\fit-label-review-scored-attempt-01\results.json
```

The key path must remain with the scorer, not reviewers. The output path must
not already exist. The scorer records the packet/key/reviewer hashes,
inter-rater agreement, per-case source-target comparisons, and which cases
need adjudication. It does not report a population-level accuracy estimate or
authorize a training-label update.

Pinned packet-manifest SHA-256:
`eef59fad56fc3256df27951351b1d4017b3fd94c8ec8448b4104f1275e2b10ea`.

Pinned separate key SHA-256:
`4a844adde5ffe4e4ad8e8390a7f2d0f15cd02c78d7fb2ad77dc7c646829d1413`.

No reviewer sheets were available at implementation time; the scorer has not
been run on real judgments and no source labels have been adjudicated.
