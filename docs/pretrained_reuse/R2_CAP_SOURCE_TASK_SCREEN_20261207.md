# Consented Activities of People (CAP) source/task screen — 2026-12-07

## Disposition

**`PROMISING_VIDEO_TRAINING_SOURCE_NOT_ADMITTED_FOR_PATH_A_FIT`.** CAP is a
stronger rights and annotation lead for a narrow video activity task than
web-scraped clips: the publisher declares CC BY 4.0 and informed consent, and
the paper describes a review workflow. But its published train/validation
split is verified only at video-UUID level, collector/person independence is
unknown, and the only identified classification archive is 288 GB. The source
has no audio, sensor, or text input. It cannot validate the proposed
cross-modal multi-output architecture or the full Omni objective.

This is a public-metadata/train-validation-label audit only. The publisher's
sequestered challenge test was not accessed. The exposed public validation
labels must not be called blind or sealed and must not be used to tune an
architecture. No model was loaded and no fit or quality evaluation was run.

## Pinned source and terms

- Official [CAP repository](https://github.com/visym/cap) at commit
  `8a04fd865667cd80c661e552e260ea0de8ab41d5`.
- README SHA-256:
  `389ddc8720ecdd8735de2cde4ac655e3f2a895414e7f83ce37c6351d492ad99c`.
- Official [project page](https://visym.github.io/cap/) declares CC BY 4.0.
  It says all recorded subjects consented to public sharing for visual-AI
  research; non-consented bystanders are face-blurred. Review downstream
  privacy, retention, and attribution requirements before product use.
- The paper describes 1,454,540 clips, 512 fine activity labels, 144 coarse
  labels, 780 collectors, 33 countries, and a collection/review app. Recorded
  labels are activity instances with temporal bounds and bounding boxes.
  Participants annotate while recording and may correct annotations; submitted
  items are reviewed. The paper does not report inter-rater agreement or
  quantified review coverage.
- CAP is video-only. Activity categories provide a narrow supervised video
  task; the data do not provide a calibrated supplied-option Decision target.

## Public train/validation metadata audit

At the pinned repository revision, the public
`classification/trainvalset_split.json` and `trainvalset_truth.csv` were read
to check split structure and label support. The exact file hashes are in the
machine-readable manifest. This was not a test-set audit.

| Split | Listed activity instances | Unique IDs | Unique video UUID prefixes | Classes | Per-class rows, min / median / max |
|---|---:|---:|---:|---:|---:|
| Train | 828,436 | 826,876 | 175,261 | 490 | 9 / 1,324 / 13,166 |
| Validation | 104,677 | 104,560 | 21,779 | 485 | 1 / 170 / 1,464 |

- Train/validation exact activity-ID overlap: **0**.
- Train/validation video-UUID-prefix overlap: **0**. An ID such as
  `UUID_3` was grouped under its `UUID` prefix for this check.
- There are 1,677 repeated truth rows; all repeats for an ID have the same
  category. The split file and truth table reconcile to 933,113 rows.
- The publisher's paper says the standard model uses validation for selection
  and reports a top-100-collector training ablation. It does not establish
  that collectors, primary subjects, households, or collection sessions are
  disjoint across train and validation. The public split contains video UUIDs,
  not those group identities. Collector/person-level independence remains
  **UNKNOWN**.
- Labels are highly imbalanced: 490 of 512 declared fine classes appear in
  train and 485 in validation; validation's smallest supported class has one
  row. Any future task would require a predeclared supported label subset,
  group-level metrics, and a separate untouched evaluation cohort. Do not
  optimize against this exposed validation or the benchmark's public scores.

## Acquisition and fit gate

The official page lists a 288 GB `cap_classification_clip.tar.gz` training /
validation archive, a 386 GB padded archive, and a separate 0.9 GB detection
validation archive. The small archive is validation-only, not a training
subset. At audit time C: had 1,718,165,504 bytes free and D: had
43,690,283,008 bytes; neither can hold the 288 GB archive while maintaining
the project's 2 GiB C: reserve. No media archive was downloaded. The public
repository clone containing source code and train/validation metadata was
removed after hashing and recording the audit, to restore local headroom.

Before reconsideration, require a legally valid, bounded way to acquire
training videos; verify collector/person/session grouping and group-isolated
splits; assess per-class label quality and support; and define a task that
contributes to video quality without being confused with joint-modality
evidence. Keep CAP's public validation exposed and do not use it as a blind
test. The large clip counts do not substitute for independent people or
validated labels.

## Audit actions

- Public code and metadata only; train/validation label table opened for
  aggregate integrity and class-support checks.
- Test/challenge labels, media, and feature payloads: **not accessed**.
- Model/checkpoint load, feature extraction, GPU, training, or evaluation:
  **not used**.
- The repository clone was temporary and removed after hashing; no CAP source
  files or data were added to this repository.

Primary sources: [official CAP repository](https://github.com/visym/cap),
[publisher's project page](https://visym.github.io/cap/), and the
[WACV paper](https://openaccess.thecvf.com/content/WACV2023/papers/Byrne_Fine-Grained_Activities_of_People_Worldwide_WACV_2023_paper.pdf).
