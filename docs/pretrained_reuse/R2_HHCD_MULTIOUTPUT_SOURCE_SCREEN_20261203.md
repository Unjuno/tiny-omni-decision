# HHCD multi-output temporal source screen (2026-12-03)

## Disposition

`NOT_ADMITTED_FOR_FITTING_PENDING_GROUP_SUPPORT_AND_PARTICIPANT-USE_REVIEW`.
The Human-Human Commensality Dataset (HHCD) is unusually well matched to a
temporal multimodal Decision experiment: video, directional audio, and
participant-state features accompany manually annotated bite events. It offers
a concrete setting for a shared temporal latent with distinct decision and
auxiliary outputs. However, it has only 30 session groups, not enough for the
project's provisional 200-independent-group screen, and the public evidence
does not establish that the recorded-video consent covers model training and
distribution. No dataset payload, media, annotation file, questionnaire, or
model weights were accessed; no fit or GPU run occurred.

## Pinned source metadata

- Publisher dataset: Harvard Dataverse, DOI
  [`10.7910/DVN/IZYYPB`](https://doi.org/10.7910/DVN/IZYYPB), released version 3
  (`RELEASED`, March 12, 2023).
- Dataverse API declares **CC0 1.0**. The version lists 875 files, 61,581,887,712
  bytes in total, and zero files marked restricted. Metadata lists 120 raw
  video files (30,004,190,921 bytes), 29 raw audio files (2,000,895,228 bytes),
  and derived audio, count, timing, gaze, and head-pose features. Session 09
  lacks audio. This is a metadata inventory; no media or feature file was
  downloaded.
- Retrieved API JSON SHA-256:
  `f5b112211bb9d48d8d4bd4d46e1de65f30182c97669db4f13d3fe7fab022868d`.
- Publisher README SHA-256:
  `8582b1673f818dde86c173baac05bd0eb65cf4ef5444ce4bf5dae091e4f641af`;
  its Dataverse MD5 is `f0cb11a0677f0245d91e47332eeb39b4`.
- Metadata snapshot and README are retained outside Git at
  `D:/CodexArtifacts/pretrained-reuse-r2-local/hhcd-source-screen-20261203/`.

The Cornell project page states that data collection received Cornell IRB
approval and participants consented to video recording. The source documentation
does not state whether consent covers ML model training, redistribution, or
release of derived identity-linked representations. A CC0 data license does
not by itself resolve those separate questions. Do not use the raw human media
or face/gaze representations for model fitting until this scope is resolved.

## Task and architecture fit

The publisher describes 30 groups of three people (90 people) over more than
18 hours. Inputs include four microphone channels, mixed/directional audio,
participant and scene RGB-D video, speaking status, gaze/head pose, and event
history. The paper reports 30,806 manually annotated food, drink, and napkin
events; food-to-mouth and mouth-open annotations each have 6,834 events, and
food-lifted has 6,830. The source's intended task is bite-timing prediction in
social dining, a concrete decision about whether to offer food at a given time.

A future task-scoped experiment could define a supplied-option decision such as
`["wait", "offer a bite"]` for a fixed prediction horizon. A compact temporal
latent could receive pretrained video/audio features plus permitted state
features, with separate heads for the bite decision and an independently
grounded auxiliary prediction such as future speaking status. Compare the same
frozen encoder inputs under late fusion and cross-attention/shared temporal
fusion; keep all windows from each of the 30 sessions together. Report session
group bootstrap intervals and strong persistence/time-since-last-bite baselines.
These are design candidates only, not validated targets or a new run.

The 30 groups are far below the provisional 200-group screen, so any later
study would be a pilot, not general quality evidence. Overlapping windows are
not independent samples. The paper and published models also make this dataset
selection-exposed, so new folds would not create a blind benchmark. In addition,
the participant group in this dataset is not the mobility-limited population
the eventual assistive-feeding use case is intended to serve.

## Evidence and next gate

- [Cornell project and consent statement](https://emprise.cs.cornell.edu/hrcom/)
- [Published task paper](https://proceedings.mlr.press/v205/ondras23a.html)
- [Supplementary annotation and dataset statistics](https://proceedings.mlr.press/v205/ondras23a/ondras23a-supp.pdf)
- [Pinned Harvard Dataverse version metadata](https://dataverse.harvard.edu/api/datasets/:persistentId/?persistentId=doi%3A10.7910%2FDVN%2FIZYYPB)

Do not acquire the 61.6 GB payload for this project yet. First establish the
allowed model-training and derived-feature use with the dataset authors or
institutional privacy/licensing review, and decide whether a 30-session pilot
is worth running despite the independent-group limit. No evidence here supports
the project-wide four-modality 95–98% target.
