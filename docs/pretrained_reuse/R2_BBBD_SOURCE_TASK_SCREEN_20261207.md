# BBBD source/task screen — 2026-12-07

## Decision

`REVIEW_ONLY_NOT_ADMITTED_FOR_VIDEO_SENSOR_DECISION`.

The Brain, Body, and Behavior Dataset (BBBD) is a well-documented,
rights-cleared release of synchronized physiology, gaze, and behavioral
questionnaires. The official website and Zenodo record license the released
files CC BY 4.0. It is a stronger physiological-data source than EduGage, but
it does not currently clear the core video-plus-sensor Decision gate:

- The 178 participants belong to five separate experiments with different
  conditions, modalities, stimuli, and label contracts. Per-experiment group
  counts are only 27, 31, 29, 43, and 48; do not pool experiments to manufacture
  one task's independent support. No experiment reaches the project's
  provisional 200 independent-group / 1,000-example quality floor.
- The data archive contains physiological and behavioral files, not the
  stimulus videos. The videos are external YouTube material and their
  individual rights are not granted by the BBBD CC BY 4.0 license. No audio
  track is supplied as a model input, and there is no recorded participant
  video stream.
- The publisher supplies no train/validation/test assignment. Participants
  can be separated by experiment and subject ID, but each experiment's
  benchmark split would be project-created, small, and selection-exposed if
  used repeatedly.
- Conditions are experimental manipulations (attention, learning context, or
  incentives), not direct ground truth for cognitive state. Quiz scores are
  useful observed learning outcomes but depend on video-specific material.

No media, physiological signal payload, questionnaire response row, or model
weight was downloaded or opened. The only downloaded source was the public
`recordings.csv` inventory metadata (87,597 bytes), which lists experiment,
participant, session, condition, stimulus and file-availability flags. No
training, evaluation, GPU, or sealed-audit access occurred. The 24.24 GB
Zenodo archives were not acquired.

## Pinned source and metadata inventory

- Official project: <https://bbbd.pythonanywhere.com/>.
- Official experiments and modality coverage:
  <https://bbbd.pythonanywhere.com/experiments-page>.
- Official questionnaires and quiz contract:
  <https://bbbd.pythonanywhere.com/questionnaires-page>.
- Zenodo record `24024314`, version `1.2`, DOI
  <https://doi.org/10.5281/zenodo.24024314>.
- Zenodo API response body UTF-8 SHA-256:
  `9A147AA446AB465DAAD19987C8C73C3F6DDBAB53B2F85424D40B5E6BCD2C10D3`.
- Zenodo API declares `cc-by-4.0` and five experiment archives totaling
  24,244,784,925 bytes. Archive sizes/checksums are in the machine manifest.
- Official `recordings.csv` inventory: 1,457 rows, 87,597 bytes;
  SHA-256 `A5ABE3203795731C163969D0E038B1F173C874A76B8B52AB28752074FF1ABEF0`.
  It confirms modality availability is incomplete for some recordings.
- The official website states that all 178 participants took part in only one
  experiment and that participant IDs restart within each experiment. The
  group key for any future analysis must therefore be `(experiment, subject)`.

| Experiment | Participants | Metadata rows | Conditions | Video stimuli | EEG/ECG/gaze availability |
|---|---:|---:|---|---:|---|
| 1 | 27 | 263 | attentive / distracted | 5 | 0 / 0 / 263 |
| 2 | 31 | 310 | attentive / distracted | 5 | 291 / 310 / 302 |
| 3 | 29 | 338 | attentive / distracted | 6 | 332 / 321 / 323 |
| 4 | 43 | 258 | attentive_untested / attentive_tested | 6 | 256 / 258 / 252 |
| 5 | 48 | 288 | attentive / intervention | 3 | 279 / 288 / 288 |

These experiments are not exchangeable samples: for example, Experiment 2 is
incidental learning with an end-of-session quiz, Experiment 3 varies video
presentation style, Experiment 4 compares two tested/untested attentive
sessions, and Experiment 5 repeats the same videos after a monetary incentive
and advance question preview. Experiment 4/5 EEG also has a documented
non-physiological 16 Hz electrical artifact.

## Task and label validity

The release includes multiple-choice memory questionnaires, engagement
responses, demographics, and physiological signals. Official questionnaire
documentation says stimulus quizzes contain roughly 10–11 questions per
question type, question options are randomized in presentation, and the
published page lists option 1 as the canonical correct answer. Version 1.2
contains scoring corrections, including corrected video labels and
`is_correct`/`total_correct` rules for Experiments 4 and 5. These are useful
provenance facts, but no response rows were opened in this screen.

The video questions and quiz scores could support a narrow memory/learning
Decision experiment only if the exact target, question option order, training
split, and video rights were resolved. Because video content is external and
not included in the licensed physiology archive, it cannot currently serve as
a legally audited video input. Predicting the experimental condition from
physiology would only measure recognition of an experimental manipulation;
it would not establish naturalistic attention understanding or product-level
Decision quality.

## Fit decision and next gate

Do not add BBBD to the core Path A multimodal training corpus, and do not use
it to justify video/sensor fusion, audio/video understanding, or general
attention claims. Keep it as a possible sensor-plus-questionnaire research
lead only. Reconsider only after selecting one experiment-specific target,
resolving video asset rights or removing video from the claim, freezing a
participant-grouped split with a genuinely untouched evaluation cohort, and
establishing sufficient independent participant support. Any future work
must preserve experiment identity in grouping and report condition/order,
stimulus, missing-stream, and questionnaire-baseline controls.

## Evidence sources

- [Nature Scientific Data paper](https://www.nature.com/articles/s41597-026-07215-1).
- [Official project overview and CC BY 4.0 statement](https://bbbd.pythonanywhere.com/).
- [Official experiment and modality documentation](https://bbbd.pythonanywhere.com/experiments-page).
- [Official quiz and answer-order documentation](https://bbbd.pythonanywhere.com/questionnaires-page).
- [Official Zenodo v1.2 record and file inventory](https://zenodo.org/records/24024314).
- [Official NEMAR Experiment 4 record](https://www.nemar.org/dataset/nm000147).
