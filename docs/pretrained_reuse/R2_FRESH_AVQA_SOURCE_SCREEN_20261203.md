# Fresh AVQA source screen — 2026-12-03

## Decision

No newly screened source is admitted for product-directed training or model
selection. Three current candidates demonstrate that useful AV question
formats exist, but their license, split, or role in the research process does
not support a new fit. No datasets, annotations, labels, or videos were
downloaded or opened; only public publisher pages and license documentation
were read.

## Qualcomm Interactive Video Dataset (QIVD)

- The official page describes 2,900 face-to-face audio/video recordings and
  1,661 questions with answer timestamps in 13 categories. The `Audio-Visual`
  category has only 22 items in the official category table; the page does not
  declare a train/validation/test split or provide supplied answer options.
- Annotation is described as crowd-sourced by non-experts followed by quality
  checking. This is a useful situated QA source, but it is not evidence of a
  calibrated fixed-option target without an additional protocol.
- Qualcomm's linked Data License Agreement — Research Use defines Research Use
  as non-profit internal research and explicitly excludes Commercial Use,
  including processing for results intended for a commercial product or
  service. Therefore QIVD is not admitted for this product-directed path.
- Consent statements in the paper do not override the downstream data license.
  No agreement was accepted and no download was attempted.

## ANCHOR

- The released annotation/retrieval export reports 2,319 video records and
  8,272 QA entries drawn from multiple source datasets, including AVQA, COIN,
  Ego4D, MAVERIX, MovieChat, THUMOS14 and Video-MME. Ten entries retain an
  unknown source label.
- The export has no train/validation/test assignment. Its annotations may
  include machine-assisted reasoning traces; the publisher says missing,
  edited, or machine-generated traces should not all be treated as verified
  ground truth.
- The annotation release is CC BY-NC-ND 4.0; source video media remain subject
  to each upstream dataset's separate access and license terms. It is not
  admitted for product-directed fitting or tuning.

## KilometerAudio

- The ECCV 2026 challenge page describes human-collected and research-team-
  verified five-choice questions that require both audio and video. It reports
  500 new test questions over 218 videos and no training split; its 8-question,
  6-video validation subset reuses earlier challenge questions.
- The videos are public YouTube walking tours. A compatible media license and
  redistributable access grant were not established in the source material
  checked here. The test labels remain unopened.
- Disposition: not training data. Preserve only as a potential one-time AV
  audit lead if the governing video rights are clarified and a candidate model
  is frozen before access. Do not use its earlier-edition validation questions
  for selection.

## Implication for model development

These sources confirm that high-quality audiovisual decision questions are
possible, but do not supply a currently admissible train/evaluation path for
this product. Do not substitute generated candidate actions, infer labels
from captions, or tune on prior challenge validation. Continue seeking a
rights-compatible source with source-group splits, fixed answer options,
human-verified labels and a usable training partition. The existing MAVD
result remains a narrow, exposed development reference; the new sources do not
justify another architecture fit.

## Primary sources

- Qualcomm QIVD page: <https://www.qualcomm.com/developer/software/qualcomm-interactive-video-dataset-qivd>
- Qualcomm QIVD Research Use license PDF: <https://www.qualcomm.com/content/dam/qcomm-martech/dm-assets/documents/qvid-dataset-research-license-mar-27-2025.pdf>
- ANCHOR official dataset card: <https://huggingface.co/datasets/AnchorBenchmark/ANCHORDataset>
- KilometerAudio challenge page: <https://perception-test-challenge.github.io/kilometeraudio.html>

This is a metadata/license/source-role screen, not legal advice or model
quality evidence.
