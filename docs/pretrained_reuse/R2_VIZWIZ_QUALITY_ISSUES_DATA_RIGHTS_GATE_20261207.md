# VizWiz-QualityIssues data-rights gate — 2026-12-07

## Decision

Keep the additional VizWiz-QualityIssues annotations at
`REVIEW_NOT_ADMITTED_FOR_JOIN_OR_FIT` until the publisher clarifies their
license scope. This source could add useful image-level crowd observations to
the existing VizWiz answerability data, but the available notices do not
establish permission for the separate quality-annotation layer.

## Evidence reviewed

- The official [Image Quality Assessment page](https://vizwiz.org/tasks-and-datasets/image-quality-issues/)
  describes 39,181 images, 23,431 training / 7,750 validation / 8,000 test
  images, five crowd votes per image, quality-flaw categories, and
  recognizability labels. It says quality annotations are public for train and
  validation and hidden for test, but also lists an evaluation CSV named
  `VizWiz_quality_issues_train_val_test.csv`. Test-label visibility is therefore
  ambiguous from the page alone. The page has no license statement. No CSV was
  opened to resolve the ambiguity.
- The pinned source code repository is
  `chiutaiyin/VizWiz-QualityIssues@736265e64805685d8595bc43c01364e8e51efae2`.
  Its [README](https://github.com/chiutaiyin/VizWiz-QualityIssues/blob/736265e64805685d8595bc43c01364e8e51efae2/README.md)
  distinguishes VizWiz-VQA annotations from VizWiz-ImageQualityIssues
  annotations, but does not state a data license. Its [LICENSE](https://github.com/chiutaiyin/VizWiz-QualityIssues/blob/736265e64805685d8595bc43c01364e8e51efae2/LICENSE)
  is MIT and applies to software; it does not grant rights to the annotation
  dataset.
- The separate official [VizWiz-VQA page](https://vizwiz.org/tasks-and-datasets/vqa/)
  states that the VQA work is CC BY 4.0. That is positive evidence for the
  already-used VQA data, but does not explicitly extend that license to the
  separately published QualityIssues annotations.

## Data-quality value and limits

If terms are clarified, a train-only join on exact VizWiz image filename can
measure match rate, duplicate/missing IDs, and cross-tabs between the five-rater
blur / brightness / framing / obstruction / rotation / unrecognizability votes
and the existing VQA answerability label. This could distinguish image-level
quality problems from some label-disagreement patterns. It would not make
`unrecognizable` equivalent to “this particular question is unanswerable,” nor
would it be independent adjudication of VQA answers. The existing VizWiz
internal validation has already selected checkpoints and must not be reused to
select new models or thresholds.

The repository's existing train-only pixel-statistic report is a proxy, not a
human quality label. No annotations from the quality-issues dataset were
downloaded or joined for this gate. No validation/test quality labels, VQA
publisher validation/test labels, images, model, GPU, or sealed-audit material
were accessed. The status of any publicly downloadable quality-issues test
annotations is `UNKNOWN`; do not fetch or inspect them.

## Next admissible action

Use only an explicit publisher grant or a published license that clearly covers
the quality annotations. If obtained, pin the exact annotation file hash and
process the official TRAIN records only; never download or parse validation or
test annotation files for this diagnostic. Until then, continue using the
existing VQA-only train evidence and keep independent visual observability
`UNKNOWN`.
