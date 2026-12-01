# EgoBlind assistive VideoQA source gate — 2026-12-01

## Disposition

`NOT_ADMITTED_FOR_PRODUCT_DIRECTED_FIT`. EgoBlind has stronger human-grounded
question design than many egocentric video sources: questions are posed or
verified by blind/low-vision users, answers have multiple human references,
and the task is tied to assistance needs in the recorded situation. But the
pinned repository license explicitly limits processed data and annotations
to non-commercial research, education, and evaluation. Commercial use requires
prior permission. Do not use this dataset for the product-directed goal
without a compatible written grant.

Only the official repository README/license and the NeurIPS paper were read.
No train/test CSV rows, videos, answer files, model outputs, or Google Drive
contents were accessed. No license acceptance, access request, model fit,
evaluation, or GPU work occurred.

## Pinned primary sources

- Official repository HEAD observed 2026-12-01:
  `doc-doc/EgoBlind@14f8c828c7d0649eff7f2e51678f46ceebd44cab`.
- Its pinned `LICENSE` says processed data and annotations are CC BY-NC 4.0,
  permits noncommercial research/education/evaluation, and says commercial use
  requires prior permission. It also disallows redistribution of original
  videos subject to third-party restrictions.
- Its pinned README says 1,392 egocentric videos, 5.3K questions, and describes
  questions as posed or generated and verified by blind users. It calls use
  research-only and requires source-video citations for distribution.
- The NeurIPS 2025 paper describes 5,311 questions across 1,329 videos, with
  2,746 train questions / 673 videos and 2,565 test questions / 656 videos.
  It reports no same-source-video overlap between splits. Questions may be
  generated, but annotators review them; each question has 1–4 valid answers
  (about three on average), resolved through majority/author consensus.

The video-count discrepancy between the pinned README (1,392) and the paper
(1,329) is unresolved because the data manifest was not accessed. Counts in
the paper are not evidence that the currently downloadable archive matches
that version.

Sources: [pinned repository README](https://raw.githubusercontent.com/doc-doc/EgoBlind/14f8c828c7d0649eff7f2e51678f46ceebd44cab/README.md),
[pinned data license](https://raw.githubusercontent.com/doc-doc/EgoBlind/14f8c828c7d0649eff7f2e51678f46ceebd44cab/LICENSE),
[NeurIPS 2025 paper](https://papers.neurips.cc/paper_files/paper/2025/file/25b9960c8a5bd887eb5476c951260403-Paper_Datasets_and_Benchmarks_Track.pdf).

## Data-quality fit and limits

This is a promising **video-only assistive QA** task for noncommercial
research: questions are tied to in-situation user needs, timestamped answers
support online evaluation, and multiple references address answer
subjectivity. The authors' paper reports human overall performance of 87.4%
and best evaluated model performance around 60%; these are publisher-reported
benchmark figures, not a result for this repository's model.

It does not directly meet the current project task contract:

- The task is open-form answer generation, not calibrated probabilities over
  supplied options. Constructing distractors would require a separately
  frozen conversion protocol and could introduce answerability shortcuts.
- It contains video, not audio or sensor streams, so it cannot validate
  multimodal fusion or all-modality quality.
- The paper describes a user/video-disjoint test set, but its labels are
  publicly released in the repository. Treat that test as exposed if later
  accessed; it is not a sealed audit for iterative development.
- The paper and README disagree on video count; exact archive hashes, group
  coverage and usable question counts remain unaudited.

## Decision

Exclude EgoBlind from product-directed fitting unless the rights holder grants
compatible commercial model-training and derivative-weight rights in writing.
If a future noncommercial research-only objective is explicitly selected,
first reconcile the release count and hashes, verify exact source-video/user
grouping, preserve the exposed-test boundary, and pre-register any option
conversion. Its label quality is a useful reference for strong user-grounded
data, but it does not replace a rights-cleared four-modality dataset.
