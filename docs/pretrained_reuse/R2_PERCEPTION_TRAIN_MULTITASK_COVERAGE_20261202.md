# Perception Test train-only multi-output coverage audit — 2026-12-02

## Disposition

`TRAIN_ANNOTATION_COVERAGE_ONLY_NOT_ADMITTED_FOR_FIT`.

The pinned Perception Test training annotations contain substantial same-video
coverage for multiple distinct outputs. This makes the source a plausible
candidate for a future shared-latent / multi-loss experiment. It does **not**
admit a new fit: the annotations do not expose a verified participant,
recording-session, or script-family group key; question wording is highly
reused; earlier Perception Test development cohorts are already exposed; and
co-located labels do not establish that the multiple-choice Decision target
requires both audio and video.

This audit re-read only the already downloaded official `all_train.json` member
from the train annotation archive. It did not open media, validation, test, or
sealed-audit files, load a model or feature cache, score predictions, or fit
weights. It does not change any past metrics or admit the Perception Test
validation set for further selection. The publisher's pinned source README
declares non-code materials CC BY 4.0; the exact source revision and archive
hash are recorded in the machine-readable receipt.

The official paper says variations of a script shot by a participant are kept
in the same **official** split. That helps separate the publisher's train,
validation, and test sets, but the training annotation metadata does not expose
the participant/script key needed to reproduce that grouping for a new
train-only holdout. The audited metadata fields are limited to split, video ID,
frame rate, frame count, resolution, audio sample count/rate, cup-game flag, and
camera-motion flag; there is no participant, session, or script identifier.

## What the train data supports

The train annotation archive contains 2,184 video records, all marked `train`,
and 7,392 three-choice multiple-choice questions across 1,955 videos. Answer
positions are nearly balanced (2,503 / 2,495 / 2,394 for positions 0 / 1 / 2),
so a fixed answer-position prior is not an obvious strong shortcut in this
aggregate screen.

Many videos carry more than one annotation type:

| Train annotation | Videos with nonempty labels | Items |
|---|---:|---:|
| Multiple-choice QA | 1,955 | 7,392 |
| Temporal action localization | 2,135 | 13,644 |
| Temporal sound localization | 2,149 | 25,757 |
| Grounded QA | 586 | 1,176 |
| Object tracking | 2,184 | 35,373 |
| Point tracking | 28 | 1,758 |

There are 1,883 videos with multiple-choice QA plus both action and sound
localization annotations; 549 of those also have grounded QA. This is enough
annotation co-location to investigate whether auxiliary task losses help a
Decision head, if source-group and task-quality gates can be closed. Point
tracking is too sparse to be a sensible first auxiliary task.

These counts describe annotation coverage only. They do not certify label
accuracy, temporal alignment quality, person-level independence, or a causal
benefit from using multiple outputs.

## Question-template concentration and split feasibility

After lowercasing, retaining ASCII alphanumeric tokens, and collapsing
whitespace, the 7,392 questions reduce to 132 exact normalized question
templates. Every template occurs in multiple videos. The number of distinct
videos per template ranges from 6 to 688 (median 45). A split by video alone
would therefore place identical normalized question wording on both sides and
could reward memorizing the template-to-answer pattern.

The template co-occurrence graph is also fully connected: all 132 nodes form
one component because different templates appear together in videos. Therefore
its connected components cannot serve as a nontrivial split unit or recover
source-script identities. This does not itself prove train/validation leakage;
it shows that the annotation graph cannot resolve higher-level independence.
The template-holdout counts below are only row/video feasibility bounds, not a
substitute for independent source groups.

The audit constructs five **feasibility-only** template-holdout splits (seed 17) by
assigning entire normalized question templates to splits, balancing question
row counts greedily, then assigning every video containing a held template to
that split's validation side. Training uses only other videos and non-held
templates. Exact video-ID and normalized-template overlap are zero in each
split. This necessarily discards non-held questions from videos assigned to
validation. Across folds, each validation side retains 1,477–1,480 held-template
questions over 978–1,243 videos; training retains 1,528–2,465 questions over
941–1,206 videos.

This is not a new independent validation set: it is carved from the previously
used official train annotation pool, groups only by video ID, and does not
verify that distinct video IDs come from distinct participants, sessions, or
script instances. The five splits are not pooled group-wise cross-validation:
a video may appear in another split's training side. They are split-size
diagnostics, not model-selection results.

## Implication for the proposed multi-loss model

If a future task-specific experiment is admitted, this dataset supports a
controlled sequence such as:

1. Train the same shared video/audio feature readout with the MCQA Decision
   loss only.
2. Add one temporal auxiliary head at a time (action localization or sound
   localization), keeping data, backbone features, seed, and selection rule
   fixed.
3. Compare Decision accuracy, NLL, Brier, ECE, and input-removal / shuffle
   controls; separately report each auxiliary task's own metric.

Do not average heterogeneous outputs into one ensemble score. Cross-attention
or recurrent state updates are not justified by the annotation counts alone;
they require a matched experiment showing that the aligned audio/video inputs
improve a predeclared Decision target. Existing Perception Test cohorts and
their exposed validation IDs remain unavailable for further tuning.

## Reproduction and evidence

- Source revision: `3938d2f1ba3a6b502025741cea4cd73c7b3bdfaf`.
- Train annotation archive SHA-256: `9eaa6aad3fabdf4cde4955f333cfddf3b9e6839c5abcb271afa410870f640d78`.
- Analyzer: `scripts/analyze_perception_train_multitask_coverage.py`.
- Pinned official README and source license:
  [Perception Test README at the audited revision](https://github.com/google-deepmind/perception_test/blob/3938d2f1ba3a6b502025741cea4cd73c7b3bdfaf/README.md).
- Official split-group description:
  [Perception Test paper, split generation](https://storage.googleapis.com/dm-perception-test/perception_test_report.pdf#page=21).
- Machine-readable results, including all five split-count rows:
  `manifests/pretrained_reuse/perception-train-multitask-coverage-20261202.json`.
- The analyzer refuses any archive record whose `metadata.split` is not
  exactly `train`; focused tests verify this fail-closed behavior and split
  non-overlap.
- CPU-only execution; no media/model/GPU/training/cloud compute or cost.
- The RTX 3080 was not used. This report does not promote a checkpoint or
  change the product-quality target.

## Next gate

Before this source can support a new fit, establish a defensible grouping rule
stronger than `video_id` (participant, capture session, or source script),
audit question-template and source-media duplication under that rule, and
confirm on train-only examples that the chosen Decision questions genuinely
need both inputs. If those checks fail, keep this data as auxiliary-task
research evidence only and continue searching for a rights-cleared, independent
joint AV task.
