# Multi-target data candidate screen: TextVQA, OpenMarcie, CUHK-X, and MultiDialog (2026-12-03)

## Purpose

The proposed architecture has separate prediction branches with different
losses and a shared latent representation. This screen checks whether recently
examined sources provide trustworthy targets for that design. It is
metadata and annotation-summary work only; no model, features, pixels, audio,
video, GPU, or sealed-audit data were accessed.

## TextVQA v0.5.1: useful annotations, image-rights gate fails

The pinned train and validation annotations contain 34,602 questions / 21,953
images and 5,000 questions / 3,166 images. The 25,119 image IDs are disjoint
between those splits; 779 normalized question strings repeat across splits.
No test annotations or images were accessed. The annotation files match the
official dataset-card hashes recorded in the manifest.

Each question has ten human answer slots. The top answer receives at least six
votes on 78.00% of train and 77.38% of validation questions. Empty answer slots
are 107/346,020 and 20/50,000. These are consensus/coverage facts, not a model
accuracy estimate. A text-only majority answer prior has mean validation
consensus score 0.0711; this is not directly comparable with Accuracy.

An official Open Images V4 train-image metadata snapshot was streamed and joined
to the 25,119 TextVQA image IDs without retaining the 638 MB source CSV. All
25,119 matched records are in the Open Images `train` subset and list
`https://creativecommons.org/licenses/by/2.0/`. Open Images says its image
license identifications are not warranted and asks users to verify each
image's rights. This project's existing source gate excludes CC BY 2.0, so
these images are not admitted; the CC BY 4.0 annotation license does not
override the underlying image terms. No image was fetched. The official page
also identifies the labels as open-ended human answers, so conversion into
supplied-option probability decisions would need a separate, predeclared task
contract rather than fabricated distractors.

**Disposition:** `NOT_ADMITTED_FOR_FIT_OR_MODEL_SELECTION`. Retain this as a
metadata-quality screen only. Do not convert these answers into multiple
choice or add it to the image training mix under the present rights policy.

## OpenMarcie: strong multi-target design reference, not admitted data

The official CVPR paper and project page describe synchronized egocentric and
exocentric video, wearable inertial signals, environmental/instrumental audio,
and aligned text. Published tasks include activity classification,
open-vocabulary captioning, and cross-modal alignment. This is directly
relevant to testing whether separate task losses can usefully specialize
branches while sharing a representation. The paper reports 36 participants
across two assembly scenarios and describes subject-disjoint benchmark splits.
That is a useful small exploratory cohort, but far below this project's
provisional 200-independent-group screening floor and does not establish broad
deployment generalization.

Label provenance is mixed: scenario A uses manual action annotations; scenario
B converts transcribed observer narration through LLM-based stages into hard
labels. The paper's contact/impact labels are also derived from action text by
rules plus LLM refinement. The audio input is described as instrumental or
environmental sound, not ordinary speech. Therefore it could support action,
caption, and temporal prediction branches, but it cannot by itself validate a
spoken-audio branch or a general four-modality Decision model. Any use would
need an independent label audit and exact participant/episode split closure.

The project's official page links four Kaggle data packages. Kaggle's
metadata API, read on 2026-12-03, reports `CC BY-SA 4.0` for all four
packages. However, package sizes are inconsistent: the same-day search API
response (SHA-256
`63f2f5cde1180017e7717975223fe7b04aea8259e52a46315c17020f8c756f63`)
totals 591,290,808,729 bytes, matching the values recorded in the
2026-10-29 metadata follow-up in
[`R2_OPENMARCIE_SOURCE_TASK_SCREEN_20261028.md`](R2_OPENMARCIE_SOURCE_TASK_SCREEN_20261028.md),
while the same-day per-dataset view API responses (hashes in the manifest)
total 765,381,831,668 bytes. The per-package declared sizes differ across
these endpoints despite matching dataset IDs and version numbers. Therefore
the total and feasible extraction size are **UNKNOWN** until the publisher
provides a consistent versioned file inventory. D: had about 197.8 GB free
at the screen, so no full-package download should be attempted. No package,
file listing, or media was downloaded.

The official GitHub repository's Apache-2.0 license applies to code; it is
not evidence that the data have the same license. This project's unresolved
share-alike/model-weight policy remains a rights blocker. The previous
2026-10-28 report's 591,290,808,729-byte figure remains an accurate record of
what its metadata follow-up observed then; this follow-up does not rewrite
that historical observation. It records that current metadata endpoints do
not agree.

**Disposition:** `REVIEW_NOT_ADMITTED`. Treat OpenMarcie as the best source
design reference found in this screen, not as a licensed training source. Do
not fetch its data until the data/model-weight rights are resolved and a
storage-safe subset plus independently grouped validation is documented.

## CUHK-X: directly relevant multi-output design, license blocks product use

The official repository at pinned revision
`515953dea50593cfee620ec8084c3f17a5c3df60` describes seven synchronized
streams (RGB, infrared, thermal, depth, mmWave radar, skeleton, and IMU),
64,267 samples, and tasks spanning action recognition, captioning, emotion,
sequence reordering, action selection, and next-action prediction. This is a
useful architectural reference for task-specific output heads sharing a
temporal representation. It has no audio input, however, and its public
description reports 30 participants across two indoor environments. The
challenge split holds out some participants, but this is below the project's
provisional independent-group floor and does not establish broad modality
quality.

The exact `LICENSE` at that revision supersedes earlier project terms and
restricts all materials to non-commercial use; it also requires written
permission before dataset access and prohibits redistribution. The README's
older MIT/CC BY description is inconsistent with this superseding license.
The pinned license SHA-256 is recorded in the manifest. This product-directed
project has no commercial-use grant for CUHK-X, and no access request was
submitted. Neither code nor data will be used for fitting. The source remains
useful only as a design reference for distinct heads and explicit cross-subject
evaluation.

**Disposition:** `NOT_ADMITTED_NONCOMMERCIAL_DUA_AND_AUDIO_ABSENT`.

## MultiDialog: rich AV/text targets, but non-commercial and few speakers

Pinned the official Hugging Face dataset metadata at revision
`49a79605cf7f07c94f5d6f12ebddfed0be5e7986` and its README. The source
describes 8,733 dialogues / 187,859 utterances (about 340 hours), with paired
audio/video, transcripts, and seven emotion labels. That makes it a useful
example of how distinct transcript, emotion, and audiovisual tasks can align
to dialogue context. The README says recordings are actors following scripts
derived from TopicalChat, and identifies 12 speakers / six partner pairs; this
is not evidence of broad independent speaker generalization. Its train,
frequency/rare validation, and frequency/rare test buckets are dialogue-level
counts; the pinned README does not claim speaker-disjoint partitions, while
speaker identity is encoded in filenames. It also describes a “gold emotion”
subset selected by actor-level emotion accuracy, which must not be treated as
an untouched representative evaluation set.

The pinned Hub metadata and README declare CC BY-NC 4.0. The video files are
distributed separately from the audio/metadata repository, so their exact
rights, inventory, and grouping are not independently pinned by this screen.
This project is product-directed and does not have a commercial grant. No
video or audio archive, example annotation, or public test content was
downloaded or opened.

**Disposition:** `NOT_ADMITTED_NONCOMMERCIAL_AND_SPEAKER_SUPPORT_LIMITS`.

## Decision for the proposed architecture

The branch/loss idea is testable only when each branch has a reliable target
for the same underlying episode. OpenMarcie's published classification,
captioning, and alignment tasks illustrate that structure, but its access
conditions, small participant count, and weakly supervised targets do not
clear the current admission gates. TextVQA cannot substitute for it because
its images are outside the project's current source-license gate and the
source task is open-answer QA.

Therefore this screen does **not** justify implementing or fitting a new
multi-branch model. The next data action is to find a product-compatible,
storage-feasible source with at least two independently verifiable targets
aligned to each video/audio/sensor episode, then freeze a participant/session
split and label-review sample before feature extraction. Existing live
BSD35k-CS acquisition remains separate and unadmitted until blind label review
and duplicate adjudication are complete.

## Reproduction and scope

- Source code branch: `codex/r2-librispeech-homophone-audit-20261203`.
- Source commit before this report: `ddf1f73b4a05af1dbd573a89aee9f735fcae9413`.
- TextVQA and Open Images hashes, sizes, revisions, and local metadata-only
  artifact paths are recorded in
  [`multitask-data-candidate-screen-20261203.json`](../../manifests/pretrained_reuse/multitask-data-candidate-screen-20261203.json).
- OpenMarcie source references: [official project](https://hymalaidfki.github.io/OpenMarcieCVPR/), [CVPR paper](https://openaccess.thecvf.com/content/CVPR2026/papers/Bello_OpenMarcie_Dataset_for_Multimodal_Action_Recognition_in_Industrial_Environments_CVPR_2026_paper.pdf), [supplement](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Bello_OpenMarcie_Dataset_for_Multimodal_Action_Recognition_in_Industrial_Environments_CVPR_2026_supplemental.pdf), [Kaggle data listing](https://www.kaggle.com/datasets/openmarciea/openmarciea-again). The earlier repository screen is linked above for its independently dated Kaggle metadata observation.
- CUHK-X sources: [pinned official repository](https://github.com/openaiotlab/CUHK-X/tree/515953dea50593cfee620ec8084c3f17a5c3df60), [pinned README](https://github.com/openaiotlab/CUHK-X/blob/515953dea50593cfee620ec8084c3f17a5c3df60/README.md), and [pinned license](https://github.com/openaiotlab/CUHK-X/blob/515953dea50593cfee620ec8084c3f17a5c3df60/LICENSE).
- MultiDialog sources: [pinned official Hugging Face dataset](https://huggingface.co/datasets/IVLLab/MultiDialog/tree/49a79605cf7f07c94f5d6f12ebddfed0be5e7986), [pinned README](https://huggingface.co/datasets/IVLLab/MultiDialog/blob/49a79605cf7f07c94f5d6f12ebddfed0be5e7986/README.md), and [official project page](https://multidialog.github.io/).
- TextVQA references: [official dataset](https://textvqa.org/dataset/), [official download page](https://textvqa.org/download/), [Open Images V4 license notice](https://storage.googleapis.com/openimages/web/factsfigures_v4.html), and [Open Images V4 metadata schema](https://storage.googleapis.com/openimages/web/download_v4.html).
- No training, evaluation, GPU, cloud compute, or paid compute was used.
