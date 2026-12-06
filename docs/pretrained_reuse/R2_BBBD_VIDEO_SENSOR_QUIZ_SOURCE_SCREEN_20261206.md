# BBBD video/sensor/quiz source screen — 2026-12-06

## Decision

`NOT_ADMITTED_FOR_BROAD_MULTIMODAL_QUALITY_SELECTION`. The Brain, Body, and
Behavior Dataset (BBBD) is a relevant research lead: participants viewed
educational videos while synchronized physiology and behavior were recorded,
then answered multiple-choice knowledge questions. It could support a narrow
study of participant-specific memory/answerability or sensor-derived auxiliary
targets. The current metadata does not support a broad, unseen-video decision
claim or an immediate product-directed fit.

The five experiments contain 178 total participants, with only 27, 31, 29, 43,
and 48 participants per experiment. They reuse just 11 video stimuli and reuse
the corresponding quiz across experiments. A participant-held-out evaluation
would therefore still expose video/question content across folds; a
video-held-out evaluation has only 11 stimulus groups. The source links to
YouTube stimuli rather than providing those videos in the dataset, and rights
for the underlying third-party video/audio have not been established by this
screen.

## Pinned source and license evidence

- Official project pages: [overview](https://bbbd.pythonanywhere.com/),
  [experiments](https://bbbd.pythonanywhere.com/experiments-page),
  [stimuli and timing](https://bbbd.pythonanywhere.com/stimuli-page),
  [questionnaires](https://bbbd.pythonanywhere.com/questionnaires-page), and
  [license/about](https://bbbd.pythonanywhere.com/about-page).
- The publisher's site declares CC BY 4.0 for all files available from its
  download pages and explicitly permits commercial use with attribution. It
  also says the experiment used 11 educational videos sourced from YouTube;
  the stimulus page links to the original YouTube videos and documents frame
  timing rather than granting rights to those underlying videos. Treat video
  and audio rights as unresolved unless each source asset is independently
  cleared.
- The associated 2026 Scientific Data article describes 178 analyzed
  participants and 11 video stimuli: [DOI 10.1038/s41597-026-07215-1](https://doi.org/10.1038/s41597-026-07215-1).
- Metadata was retrieved on 2026-12-06. HTTP 200 page and aggregate-table
  response bodies were hashed in memory; hashes and sizes are in the receipt.
  The experiment table contains only experiment-level counts/modalities; the
  video table contains stimulus metadata, not participant responses.

## Task and data-quality findings

| Experiment | Participants | Published signals |
|---|---:|---|
| 1 | 27 | gaze, pupil |
| 2 | 31 | EEG, ECG, EOG, eye tracking, head |
| 3 | 29 | EEG, ECG, EOG, eye tracking, head |
| 4 | 43 | EEG, ECG, EOG, respiration, eye tracking, head |
| 5 | 48 | EEG, ECG, EOG, respiration, eye tracking, head |

- Signals are reported resampled to 128 Hz and cut to the video duration;
  synchronization uses start/end flash and beep triggers. This supports a
  real temporal sensor/video alignment study, subject to runtime verification.
- The quiz overview describes pre-video domain questions and post-video
  memory questions, usually 10–11 questions per stimulus. The same quiz is
  reused when a stimulus recurs. Its reference table always lists the correct
  answer in `option1`, although presentation order was randomized. Any data
  construction must use stable semantic option IDs and restore presented
  order; raw source option position is a shortcut.
- Experiments differ in whether questions were expected, whether distraction
  was induced, and whether participants were shown questions and rewarded
  before a second viewing. Pooling them without an explicit protocol variable
  would mix distinct task conditions. Experiment 4/5 also report a known 16 Hz
  electrical component in some EEG data related to sensor setup.
- The 178-person total is below the roadmap's provisional 200-independent-group
  screen, and experiment-specific groups are far smaller. The 11 stimuli are
  repeated content groups. Neither participants nor questions may be counted
  as independent unseen video scenes.
- The model target needs a precise choice: predicting the canonical correct
  answer from video/question, predicting an individual participant's response
  or correctness from sensors, or predicting engagement/attention. These are
  different tasks. Only the latter two directly depend on participant-specific
  physiology; neither alone proves visual/video grounding.

## Gate before any fitting

1. Resolve the rights for each YouTube audiovisual stimulus or obtain an
   explicitly licensed replacement; dataset CC BY terms do not by themselves
   clear third-party source media.
2. Freeze one task and group rule. Keep all rows from a participant together,
   and separately report that only 11 source videos/questions are available.
   Do not select a model using folds that share the same stimulus content.
3. Freeze the exact experiment subset and its label semantics. If pooling
   experiments, stratify and report experiment/protocol effects; do not mix
   repeated-view and single-view conditions silently.
4. Audit quiz order encoding and participant-response missingness on approved
   training-only payloads. Establish video/sensor feature alignment before
   any fusion claim.
5. Compare video+question against question-only, sensor-only, and fused
   controls on the same group-held-out rows. Separate auxiliary physiological
   targets from answer-quality metrics and retain all per-experiment results.

Even if these gates pass, call the result a narrow educational-memory or
sensor-conditioned Decision diagnostic. It cannot establish generic video
reasoning or the four-modality product target.

## Scope

Public pages and two aggregate CSV tables only. No participant-level recording,
physiological signal, response, quiz answer row, video/audio, checkpoint, model,
or sealed evaluation was accessed. No acquisition request, fitting, inference,
GPU, cloud, or paid compute was used.

The machine-readable receipt is
[`bbbd-video-sensor-quiz-source-screen-20261206.json`](../../manifests/pretrained_reuse/bbbd-video-sensor-quiz-source-screen-20261206.json).
