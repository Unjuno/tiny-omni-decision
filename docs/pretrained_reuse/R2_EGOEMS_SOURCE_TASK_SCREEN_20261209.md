# EgoEMS source and task screen — 2026-12-09

## Decision

`REVIEW_NOT_ADMITTED`. EgoEMS is unusually close to the desired joint video,
audio, sensor and multi-output Decision task: it publishes synchronized
egocentric video, audio and smartwatch IMU, with keystep, transcript, CPR
quality, bounding-box and mask annotations. Current public evidence does not
establish a product-compatible license for the hosted data, participant-
disjoint evaluation, adequate independent-group scale, or a still-unobserved
test set. Do not download or fit this dataset under the current evidence.

## Pinned public evidence

- Official project page: <https://uva-dsa.github.io/EgoEMS/>.
- Paper: arXiv `2511.09894v2`, posted 2025-11-15:
  <https://arxiv.org/html/2511.09894v2>.
- Official code repository revision: `UVA-DSA/EgoEMS@843738e4487e5178c6f44407f42f34a7f64e2ced`.
- The repository root `LICENSE` is CC0 for repository material. It does not,
  by itself, establish the license or participant permissions for the separate
  Dataverse video/audio/IMU and annotation release.
- The project page links the dataset to Harvard Dataverse. The repository
  instructions require an account/token and guestbook for full data access.
  No account was used, no guestbook or license accepted, and no gated metadata
  or payload accessed.

## Task and data fit

The authors report over 20 hours, 233 simulated emergency scenarios and 62
participants (46 EMS professionals). The release has synchronized video,
audio and IMU plus multiple targets that could be represented with separate
outputs: temporal keystep recognition/segmentation, speech transcripts, CPR
rate/depth, and spatial object annotations. This is a plausible data source
for testing whether a shared representation can support distinct task losses.

However, the independent group unit matters. There are only 62 participants in
the full dataset, so a participant-disjoint validation cannot meet the
repository's provisional 200-independent-group screen. The paper documents
trial-level train/validation/test splits for the segmentation benchmark; the
public evidence inspected here does not establish that people are disjoint
across those splits. The authors also publish benchmark results on their test
split, so that test is already exposed and cannot serve as this project's
untouched audit.

The annotation pipeline is not fully human-gold: the paper describes
semi-automatic transcript generation and reports WER 0.31 on a manual check of
10 samples. This does not invalidate the data, but it is insufficient to
assume every target is correct. Any later task would need a predeclared,
independent, blinded human audit of the selected train/validation labels and a
clear group-disjoint split before fitting.

## Admission gates

1. Confirm the hosted dataset and annotation license, attribution obligations,
   and participant-data terms from the actual Harvard Dataverse record and
   guestbook. Do not infer them from the code repository's CC0 license.
2. Establish participant/session/scene identities and zero cross-split
   identity overlap without opening published test labels.
3. Select a task whose target requires the intended input streams; compare
   unimodal, missing, shuffled and time-offset controls.
4. Verify selected transcript, keystep and sensor labels under a documented
   human-review protocol. The reported 10-sample ASR check is not a substitute.
5. Confirm a feasible, bounded train/validation subset and storage footprint
   after the rights and identity gates pass.

No files were downloaded; no labels, audio, video, IMU, model, GPU, training,
validation/test result, or sealed audit were accessed. No user identity or
license agreement was submitted. This is a source/task screen only.
