# MotorSense multimodal source and quality gate — 2026-12-01

## Disposition

`NOT_ADMITTED_FOR_PRODUCT_DIRECTED_FIT`. MotorSense is a technically relevant
video + EMG/IMU + audio source, but the released dataset's applicable data
license is unresolved, its annotated action subset is limited to 85 recordings,
and independent participant/session grouping has not been verified. The full
release is approximately 0.9 TB. Do not download media, use labels, or fit a
candidate until the publisher states compatible terms and the group/split audit
passes. This is a metadata-only source screen, not a result about model quality.

## Pinned sources and observed facts

- Project repository: `edess442/MotorSense`, HEAD at
  `536180c611834ae81a8dea14716896284057da77`.
- Hugging Face dataset revision:
  `3fec7844694f692a11d2818735aec535a001b7f7`.
- The project page describes 370 recordings and 70.4 hours of synchronized
  egocentric video, bimanual surface EMG, six-axis IMU and audio.
- The project README reports 5,209 verb/noun action segments on 85 recordings
  and 4,700 per-hand contact intervals on 57 recordings. The action split has
  3,584 train and 1,625 validation segments, but those counts are rows, not
  independent participants or sessions.
- The dataset contains about 5.97 million frames and is approximately 0.9 TB.
  Public metadata describes video and signals as sharing a clock. Smartphone
  recordings are not attributed to participants; the videos are not face-blurred.
- The Hub API marks the dataset license as `other`; neither the project page nor
  the reviewed dataset card supplies a clear data-use grant. The GitHub MIT
  license is for the software repository and does not establish rights to the
  human recordings. No license was accepted.
- The released MotorSense checkpoints were contrastively pretrained on all 370
  recordings. They therefore cannot serve as an independent representation
  baseline for a test drawn from this source.

## Fit to this project

The synchronized modalities and multiple annotation types could support a
shared temporal state with action/contact auxiliary outputs. However, action
labels are absent from most recordings, the annotation task is action
classification/contact prediction rather than supplied-option Decision QA, and
the public split's participant/session independence is unknown. The recording
count alone does not establish enough independent evidence. The source is also
too large for the current local storage plan. These limits make it unsuitable
for the next fit even aside from the unresolved rights.

## Access boundary and next gate

Only official project/Hugging Face metadata and public README content were
reviewed. No annotation CSV, media, signal, checkpoint, validation label, or
sealed audit was downloaded or opened. No model was loaded and no GPU was used.

Reconsider only after a written data license or terms page explicitly covers
the intended model training and resulting weights, and a metadata-only audit
establishes recording-to-participant/session mappings, split isolation, label
coverage by group, and a feasible subset/storage plan. The released MotorSense
pretraining checkpoint must not be treated as independent evaluation on this
corpus.

## Official references

- [Project page](https://www.cs.umd.edu/~edessale/motorsense/)
- [Pinned dataset card](https://huggingface.co/datasets/edessa/motorsense/tree/3fec7844694f692a11d2818735aec535a001b7f7)
- [Pinned project repository](https://github.com/edess442/MotorSense/tree/536180c611834ae81a8dea14716896284057da77)
- [Paper](https://arxiv.org/abs/2610.41127)
