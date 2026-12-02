# BBBD source-quality screen — 2026-12-03

## Scope

Metadata-only review of the official Brain, Body, and Behavior Dataset
(BBBD) Zenodo record and project pages. No dataset archive, participant
recording, quiz response, or original video was downloaded or opened. No model,
feature cache, GPU, evaluation split, or sealed-audit data was used.

## Source, license, and content

Zenodo record [24024314](https://zenodo.org/records/24024314), version 1.2,
declares CC BY 4.0 and reports 178 participants across five experiments, about
110 hours of EEG/EOG/ECG/respiration/gaze/pupil/head measurements, 11 video
stimuli, and five experiment archives totaling 24.2 GB. The version history
mentions corrections to quiz/video labels in v1.2; any future use must pin this
version and verify the corrected label mapping.

The [project site](https://bbbd.pythonanywhere.com/) and
[stimulus page](https://bbbd.pythonanywhere.com/stimuli-page) describe
educational videos sourced from YouTube and provide stimulus/timing metadata.
The CC BY declaration for the dataset does not establish rights to redistribute
or use the underlying third-party YouTube video payloads. No such video rights
were verified. The NEMAR [Experiment 4 record](https://www.nemar.org/dataset/nm000147?v=v1.0.1)
also notes that its metadata package does not include video.

## Task and leakage risks

The [questionnaire page](https://bbbd.pythonanywhere.com/questionnaires-page)
describes quizzes about the viewed educational material, with roughly 10–11
questions per question type and stimulus. This is a specific memory/learning
task, not a general video Decision benchmark. There are only 11 unique stimulus
groups, so participant-disjoint validation would test new participants on
repeated, known content; content-disjoint validation would have very few groups
and would not support a broad generalization claim.

The public quiz tables place the correct answer in `option1`, while the project
reports that option order was randomized during experiments. A benchmark built
from the public tables must reconstruct the actual presented option order and
prove that labels are aligned; otherwise answer-position leakage can dominate.
The public questions and answer keys are already exposed, so they cannot serve
as a blind audit. A query-only / answer-position baseline and stimulus-group
split would be mandatory before any narrow research fit.

## Disposition

`NOT_ADMITTED_FOR_PATH_A_FIT`. The sensor/video combination is relevant, and
the dataset's declared license is promising for its own files, but third-party
stimulus rights are unresolved, public answer keys and label corrections need
reconciliation, and 11 content groups are insufficient for a broad video
quality claim. Do not acquire the 24.2 GB archives or treat this as evidence of
general multimodal quality. Reconsider only for a narrowly named learning/memory
task after video rights, option-order reconstruction, version-pinned labels,
and a defensible group-held-out protocol are established.

This is a metadata screen, not a model result. No accuracy claim is made.
