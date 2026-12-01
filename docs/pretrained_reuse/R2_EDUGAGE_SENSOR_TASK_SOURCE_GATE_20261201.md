# EduGage sensor-task source gate — 2026-12-01

## Disposition

`NARROW_SENSOR_TASK_ONLY; NOT_ADMITTED_FOR_OMNI_AV_FIT`. EduGage is a useful
candidate for a narrowly scoped, participant-independent sensor decision task,
but it does not supply a synchronized audiovisual input benchmark or show that
video and sensor inputs are jointly required. No archive, labels, biometric
signals, model, or checkpoint was accessed in this screen.

## Source and task evidence

The publisher describes 16 learners, 64 lecture-viewing sessions, 699
participant self-ratings, and approximately 12 hours of synchronized signals
from 11 streams across six devices. A label is the participant's answer to
“How difficult was it to pay attention during the last minute?” on a 1–5
scale. Inputs used by the published benchmark are the 44 seconds of sensor
signals before each probe. The source page reports participant-disjoint
four-fold evaluation. Its published modality-aware benchmark has 70.96%
binary accuracy and 62.90% binary macro-F1; this is a descriptive reference,
not an independent result for this repository. The paper characterizes the
ratings as inherently noisy, and a persistence baseline beats the one-minute
forecasting task.

The public Figshare record identifies version 9 (2026-10-13), a 3.05 GB raw
archive, and CC BY 4.0. The publisher says participants consented to release
of de-identified recordings. The archive contains physiological signals
(including EEG, ECG, PPG, and EDA), gaze, device logs, and de-identified
responses. Before any product-directed use, the project's R1 governance gate
must explicitly assess the sensitivity of these participant measurements and
whether the consent/release scope covers the intended derived model use.

Although participants watched lecture videos, the documented archive consists
of sensor exports, experiment logs, and video metadata; the benchmark predicts
from sensors. It does not establish licensed video pixels/audio as model inputs,
or labels whose correctness requires both the lecture media and sensors. Thus
it cannot substantiate the user's broad text/image/audio/video Decision target
or a 95–98% quality claim. Its 16 independent people also make it unsuitable
as a high-confidence generalization claim for that broad target.

## Decision

Do not download or fit EduGage for the current Omni/AV path. Keep it as a
possible later sensor-only task if the R1 review approves the consent and
privacy scope and a predeclared participant-held-out protocol is justified.
Do not convert the 1–5 self-report into an objective “engagement truth” claim.
For the current R2 joint-input gate, continue seeking a source with clear
commercially compatible media rights, independently grouped examples,
well-supported labels, and a task whose ground truth demonstrably requires
both synchronized inputs under unimodal and perturbation controls.

## Pinned references

- Publisher project page: <https://zikangleng.github.io/edugage/> (observed
  2026-12-01).
- Figshare dataset record: <https://doi.org/10.6084/m9.figshare.32145994>,
  version 9; license CC BY 4.0.
- Publisher code/reproduction protocol: <https://github.com/ZikangLeng/EduGage>
  (observed 2026-12-01; repository revision was not pinned in this metadata-only
  screen).
- Paper: <https://arxiv.org/abs/2605.01238>, version 2 dated 2026-10-06.
