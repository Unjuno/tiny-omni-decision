# XRFv2 Plus sensor/vision/language source screen — 2026-12-01

## Disposition

`REVIEW_NOT_ADMITTED`. XRFv2 Plus is a strong task-shape lead for a narrow
sensor/video/text temporal Decision study, but its current public Kaggle
metadata reports the dataset license as `Unknown`. Do not download or use its
payload until a clear license grant covering the data and derived annotations
is established. This metadata-only screen does not accept a license or infer
that the upstream software license covers the data.

## Why it merits review

The author describes 853 synchronized sequences with Wi-Fi CSI, five-position
IMU, AirPods IMU, one-second RGB video embeddings, Kinect depth/IR video and
human-pose representations. It includes temporal action localization,
captioning and action QA. The Kaggle page describes 34 action classes and
108,929 QA pairs across 21 question types. This matches a sensor-plus-video
time-series task better than the robotics state/action studies already run.

It is not a four-modality benchmark: the released “AirPods” stream is IMU, not
audio; raw RGB is explicitly omitted for privacy; and the public video
representation is a precomputed Swin3D-B embedding. Thus it cannot establish
native audio understanding or raw-image processing. Its 853 sequences come
from 16 volunteers and three rooms, so samples are highly clustered. Any later
split must group by volunteer and sequence, with room held out where the
sample count permits; window-level random splits would leak participant,
scene and continuous-action context.

The public README says many action-QA annotations are deterministic template
conversions of temporal labels. Questions derived from one action/sequence
must remain in one split, and template/label-only baselines must be measured
before fitting. The reported 108,929 QA rows are not 108,929 independent
examples. This source is not evidence for broad Omni quality or 95–98%
accuracy.

## Rights, provenance and size checks

- Kaggle dataset: `airslab2020/xrfv2-multimodal-tal-caption-qa-no-rgb`, current
  version 4, last updated 2026-06-05; public Kaggle API reports
  `licenseNameNullable: Unknown` and total bytes `210,794,980,577` (about
  196.3 GiB). No dataset files or label rows were downloaded or opened.
- The XRFV2 GitHub repository's MIT `LICENSE` is software licensing; the
  inspected repository does not state an explicit license for this newer
  XRFv2 Plus Kaggle payload. Do not extend that code license to data by
  assumption.
- Zenodo record `10.5281/zenodo.20564312` is a 1.2 MB preprint PDF carrying
  CC BY 4.0 and pointing to the separate Kaggle dataset. That record does not
  itself license the 210.8 GB dataset.
- The Kaggle description says raw RGB is omitted because it may contain
  identifiable faces. This is a useful privacy safeguard, but does not
  resolve the release license for sensor, embedding and annotation files.

## Evidence and next gate

Metadata sources inspected on 2026-12-01:

- [Kaggle dataset page](https://www.kaggle.com/datasets/airslab2020/xrfv2-multimodal-tal-caption-qa-no-rgb)
- [XRFV2 project repository at observed revision `622284a8e0362ca516128a689beb7792d4c2afae`](https://github.com/airslab2020/XRFV2/tree/622284a8e0362ca516128a689beb7792d4c2afae)
- [XRFv2 Plus Zenodo preprint record](https://zenodo.org/records/20564312)

No access request or author contact was made. Reconsider only after an
authoritative data license is published or supplied and the team confirms
product-path eligibility. If rights clear, first obtain a metadata/manifest
subset and perform sequence/volunteer/template/label-baseline audits before
any model training; do not download the full release by default.
