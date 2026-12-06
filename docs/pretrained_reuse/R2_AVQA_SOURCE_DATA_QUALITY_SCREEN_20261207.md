# R2 synchronized AV question-data screen — 2026-12-07

## Decision

`NO_AVQA_SOURCE_ADMITTED`. AV question answering is a close task match for
question text + synchronized audio/video + a supplied-choice output. The two
public candidates screened here do not currently meet the project source and
split gates. No annotations, raw video, audio, features, models, or evaluation
labels were downloaded or opened; this is a pinned-source metadata/paper
review only. Do not start a fit, fetch media, or infer quality from their
published model scores.

## Candidate 1: MUSIC-AVQA

- Official project source: `GeWu-Lab/MUSIC-AVQA`, HEAD observed
  2026-12-07 at `cc8809514a2ee3d7ae81a3021c15e7c0679170d`.
- The publisher reports 45,867 QA rows across 9,288 videos, with 7,423 real
  and 1,867 synthetic videos, nine question types, and 42 answer classes.
  It includes audio-only, visual-only, and audio-visual question categories,
  so modality necessity must be established per question type rather than
  treating the whole dataset as a joint AV task.
- The official page says its videos were manually collected from YouTube and
  its dataset/benchmark release is CC BY-NC 4.0. That non-commercial grant
  does not establish rights in the underlying source videos for this
  product-directed path. The code repository has its own software-license
  notice; it does not change the dataset or media rights.
- The official paper describes template-driven question construction and
  accepts an answer after the same answer is selected twice; the project page
  itself warns that instrument/geography correlations may exist. These
  properties require answer-prior, question-only, video-only, audio-only,
  and shuffled-input controls before any quality claim.
- The project provides real and synthetic videos. A valid first task would
  need to predeclare whether it tests real scenes only or separately reports
  both; mixing the generated audio/video cases into a single score would hide
  a material source difference.

**Disposition:** do not acquire or use on the current product path. The
publisher's non-commercial label and unresolved underlying video rights are
already sufficient to withhold admission; label-bias concerns are additional
data-quality reasons.

## Candidate 2: AVQA (Tsinghua)

- Official project source: `AlyssaYoung/AVQA`, HEAD observed 2026-12-07 at
  `a5056c1d82849aa0981f50fa4c5a57bd16658c52`.
- Its official page defines audio-visual question answering and supplies
  multiple-choice annotations tied to YouTube IDs and timestamps sourced from
  VGG-Sound. The paper reports manual annotation and 57,335 QA rows across
  57,015 videos.
- The paper describes a random 70/30 split over samples; the project page also
  documents a per-video split field in its URL CSV. Without the actual
  annotation-to-CSV join, these descriptions do not prove that every parent
  video is isolated across train and validation. The split must not be
  presumed group-safe.
- The authors report that their initial dataset had the largest answer bias
  among the compared multiple-choice datasets, then applied confusion-option
  replacement and manually removed 363 hard-to-balance items. This makes
  answer-prior and question-only baselines essential. The final published
  counts do not, by themselves, establish balanced or unambiguous labels.
- The official dataset page does not state a license for the annotations or
  the underlying VGG-Sound/YouTube media. The repository's software license
  cannot be treated as a grant for those separate assets.

**Disposition:** `REVIEW_NOT_ADMITTED`. Do not download media or use the
annotations for product-directed fitting until an explicit data grant and
video-group split are verified. The random-sample versus per-video split
description must be resolved from the exact files before any use.

## Data-quality and architecture consequence

These sources demonstrate why “many question rows” is not the same as clean
independent multimodal supervision. Each admitted candidate must pass separate
checks for rights of annotations and media, parent-asset grouping, answer
ambiguity, question/option shortcuts, class support, and whether each required
input changes the decision. Candidate sources that fail those gates do not
justify ensembling, extra output branches, cross-attention, or recurrent
feedback. The current R2 gate remains open pending a rights-cleared,
video-group-disjoint AV Decision task with preserved answer probabilities and
matched unimodal/perturbation controls.

## Primary sources

- [MUSIC-AVQA official project page](https://gewu-lab.github.io/MUSIC-AVQA/)
- [MUSIC-AVQA official paper](https://gewu-lab.github.io/MUSIC-AVQA/static/files/MUSIC-AVQA.pdf)
- [MUSIC-AVQA official code repository](https://github.com/GeWu-Lab/MUSIC-AVQA/tree/cc8809514a2ee3d7ae81a3021c15e7c0679170d)
- [AVQA official project page](https://mn.cs.tsinghua.edu.cn/avqa/)
- [AVQA official paper](https://mn.cs.tsinghua.edu.cn/xinwang/PDF/papers/2022_AVQA%20A%20Dataset%20for%20Audio-Visual%20Question%20Answering%20on%20Videos__camera_ready.pdf)
- [AVQA official code repository](https://github.com/AlyssaYoung/AVQA/tree/a5056c1d82849aa0981f50fa4c5a57bd16658c52)
