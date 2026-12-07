# R2 AVMIT synchronized audio/video data-quality screen — 2026-12-07

## Disposition

`PROMISING_AV_LABELS; REVIEW_NOT_ADMITTED_FOR_FIT_OR_EVALUATION`.

AVMIT is more aligned with a multimodal Decision task than a generic action
dataset: each 3-second clip was rated for whether a named audiovisual event is
present and whether it is prominent, with three independent ratings from a
pool of eleven trained raters. The authors report 57,177 rated clips and a
separate, balanced 960-clip test set over 16 event classes. These facts make it
a useful candidate for a narrow audio/video Decision probe, not evidence for
general Omni quality.

Admission is blocked by the upstream Moments in Time video source. AVMIT's
paper says raw video use requires separately obtaining access to Moments in
Time; source-video rights and model-training scope are not established by the
AVMIT annotations' Zenodo record. The official record's API uses the generic
license identifier `cc-by`, while its rendered page names Creative Commons
Attribution 1.0 Generic. Neither resolves rights for the underlying MIT videos.
The paper's CC BY 4.0 statement applies to the paper, not by itself to those
video assets. No access request or personal information was submitted.

The source split is also not adequate yet for a fresh evaluation claim. The
paper's 960-item benchmark is already a published test set and must not become
a repeatedly consulted tuning set. Available evidence does not establish
source-video/creator grouping, overlap among the 57,177 annotations and the
960 test videos, or how a project-specific train/validation/audit split could
be made without opening the ratings and benchmark labels. No labels, test
identifiers, features, videos, or audio were downloaded or opened in this
screen.

## Pinned publisher evidence

- Paper: Joannou et al., *Audiovisual Moments in Time*, PLOS ONE 19(4), 2024,
  DOI `10.1371/journal.pone.0301098`.
- Dataset record: Zenodo record `8253350`, version 1, DOI
  `10.5281/zenodo.8253350`, published 2023-08-16.
- Zenodo API response SHA-256:
  `e62208c733d41ed8b223efd6dc8e49ddcac5719086ea998e2b13d394961dd3e5`.
- API metadata is preserved outside Git at
  `D:\CodexArtifacts\pretrained-reuse-r2-local\avmit-source-screen-20261207-attempt-01\record.json`.
- Machine-readable screen:
  [`avmit-source-screen-20261207.json`](../../manifests/pretrained_reuse/avmit-source-screen-20261207.json).

The Zenodo record lists `video_ratings.csv` (6,867,402 bytes), a curated
`test_set.csv` (121,081 bytes), and two precomputed feature archives totaling
2,561,832,960 bytes. The feature archives are described as VGGish/VGG16 and
YamNet/EfficientNetB0 embeddings. They are not model checkpoints; exact weight
revisions, feature extraction code/configuration, and asset-level group split
proof were not established here. None of these payload files was downloaded.

The paper describes a three-level rating protocol: event absent, present but
not the most prominent event, and present as the most prominent event. The
three ratings per video can support disagreement-aware targets. However, a
model must not infer source identity or split independence from the count of
ratings or clips. The dataset derives its video subset from Moments in Time;
the original project's access request is a prerequisite for raw-video use.

## Data-first decision

Do not fit a model or select an architecture on AVMIT yet. Before admission,
obtain an explicit rights-cleared route for the exact source videos and
model-training use, then inspect only allowed training metadata to establish
unique source-video groups, label agreement, class support, and overlap. Freeze
train/validation/audit by source group before loading media or training. Keep
the published 960-item test set out of iterative model selection.

If those checks pass, the smallest useful experiment is a frozen-feature,
supplied-choice Decision readout on the three-level event judgment, with
prompt-only, audio-only, video-only, and fused controls; shuffled/stale-stream
controls; source-group bootstrap; and calibration metrics. The existing
precomputed features can be compared only after their exact provenance and
reuse terms are verified. Otherwise use audited local pretrained encoders on
an authorized media subset.

This source screen did not load a model, use GPU, request access, inspect any
labels, download media/features, train, evaluate, or touch a sealed audit.

## Primary sources

- [AVMIT paper](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0301098)
- [Zenodo AVMIT version 1 record](https://zenodo.org/records/8253350)
- [Moments in Time project](http://moments.csail.mit.edu/)
