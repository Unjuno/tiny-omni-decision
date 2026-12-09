# Audio-Visually Indicated Actions source/task screen — 2026-12-09

## Decision

**`REVIEW_NOT_ADMITTED`. Do not request, acquire, or fit this dataset for the
current product-directed multimodal Decision objective.** The dataset has
time-aligned RGB video, raw 128-channel audio, acoustic images, and 14 action
labels. However, the official access route is a signed, non-commercial,
research-only agreement with confidentiality and no-third-party-sharing terms.
The release contains only nine performers across three scenarios, and its
actions were selected so that their sounds are as distinct and indicative as
possible. Those properties make audio-only shortcuts likely and leave too few
independent people for a useful person-held-out evaluation of broad audiovisual
Decision quality.

This was a public metadata/terms screen only. No access request was sent; no
agreement was signed; no dataset payload, media, or labels were obtained; and
no model, GPU, or paid compute was used.

## Pinned evidence

- Official IIT PAVIS project page, observed 2026-12-09:
  <https://pavis.iit.it/audio-visually-indicated-actions-dataset>.
- Official request-form PDF, retrieved from the URL linked by the project page;
  51,023 bytes, SHA-256
  `b88f7c65fd19795cd55ce28d71dc3887b75fccb68d39fefdda2f475256d26bc6`.
- Official code repository: `afperezm/acoustic-images-distillation`, HEAD
  observed as `c0152dc26587f814d5b891a4a813b8cd15626993`. The pinned README Git
  blob is `63343efca1da1ca1b8e1a7a12838b8a6ca94f344`. The repository's MIT
  license applies to code; its README directs users to the separate controlled
  dataset request process.
- Paper: Pérez et al., *Audio-Visual Model Distillation Using Acoustic
  Images*, 2019: <https://arxiv.org/abs/1904.07933>.

The official page reports 378 synchronized sequences, 30–60 seconds each,
recorded with nine people in an anechoic chamber, open-space office, and outdoor
terrace. It lists 14 actions. It explicitly says the actions were selected so
their associated sounds were as distinct as possible and indicative of the
executed action. Thus action labels do not establish a task requiring both
audio and video; an audio-only baseline is essential, and the source design
raises a concrete shortcut risk.

The official page offers access only for non-commercial research/education and
requires an institutional email plus a completed request. The form grants a
non-exclusive, non-transferable share for the named user's described research
project; requires confidential storage and use on computers owned or leased by
that user; restricts access to authorized employees; and prohibits sharing the
dataset or derived annotations with third parties absent written consent. The
form also provides for termination and destruction/return of copies. This is
not a permissive dataset license for the current product-directed path. Do not
infer data rights from the code repository's MIT license.

## Data-quality disposition

- **Rights/use:** not admitted. Research-only controlled access is incompatible
  with treating the resulting corpus and shared evaluation artifacts as an
  openly reusable product-development dataset under the current goal.
- **Independent support:** nine people are the relevant participant clusters,
  not 378 sequences. Three recording scenarios do not substitute for a
  participant-held-out cohort.
- **Label/task validity:** action labels are clearly defined, but the dataset
  intentionally makes sound indicative of action. This is useful for studying
  acoustic-image distillation, not evidence that audiovisual fusion is needed
  for those labels.
- **Split:** the code repository describes segment-level splitting of 30-second
  recordings into temporal chunks. That does not establish participant-
  disjoint evaluation. No dataset files were obtained to inspect or repair the
  split.
- **Runtime:** the release is not acquired, and no compatibility or storage
  test was attempted because the rights and group-support gates fail first.

This screen does not rule out the dataset for the authors' intended research
use. It rules it out for this project's current admission gate. Reconsider only
if the provider grants written terms compatible with this project's intended
use, and if a participant-disjoint task can demonstrate value over audio-only
and video-only controls. Do not contact the provider or submit personal or
institutional information on the user's behalf.

## Sources

- [Official dataset page](https://pavis.iit.it/audio-visually-indicated-actions-dataset)
- [Official request form](https://www.iit.it/documents/1452990/1488719/Request-Form-AV-Actions-Dataset.pdf/e593a105-5823-cf39-7f5b-a06e41f7cbba?t=1655891886633)
- [Pinned code repository](https://github.com/afperezm/acoustic-images-distillation/tree/c0152dc26587f814d5b891a4a813b8cd15626993)
- [Pinned README](https://github.com/afperezm/acoustic-images-distillation/blob/c0152dc26587f814d5b891a4a813b8cd15626993/README.md)
- [Paper](https://arxiv.org/abs/1904.07933)
