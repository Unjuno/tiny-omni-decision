# EduGage source/task screen — 2026-12-07

## Decision

`EXPLORATORY_SENSOR_TASK_ONLY; NOT_ADMITTED_FOR_CORE_QUALITY_OR_M2`.

EduGage is a legitimate candidate for a narrow sensor-to-ordinal-decision
probe: 16 participants watched instructional videos while wearable and
behavioral streams were synchronized to self-reported attention-difficulty
ratings. The publisher provides fixed participant-disjoint folds and reports
CC BY 4.0 for the dataset. It does **not** provide a participant-video stream
for model input; the lecture videos are external stimuli. The source therefore
cannot test video-plus-sensor fusion, modality necessity across video and
sensors, or the four-modality product objective.

The dataset has only 16 independent participants, 699 ratings, repeated
measurements within participants, and already published four-fold benchmark
results. The R2 provisional screen is 1,000 examples and 200 independent
groups when available; EduGage falls far below the group floor and cannot
provide a new blind final audit cohort. Its 5-point self-report is a useful
target for a separately labeled exploratory sensor task, not objective or
general engagement ground truth. Do not use this candidate to promote a model
or claim product quality.

No raw files, annotation rows, participant signals, video stimuli, model
weights, or labels were downloaded or opened. No training, evaluation, GPU, or
sealed-audit access occurred. Keep this as a source screen only.

## Pinned source and inventory

- Official project page: <https://zikangleng.github.io/edugage/>.
- Figshare article `32145994`, version 9, published 2026-10-13; DOI
  <https://doi.org/10.6084/m9.figshare.32145994>.
- Figshare version API endpoint:
  <https://api.figshare.com/v2/articles/32145994/versions/9>.
- UTF-8 SHA-256 of the HTTP response body read from that endpoint:
  `E2BD4460CC9D55B7DB41CBD14D84E89C4D8E6E6D9B9D163E746682EA89F2DE9E`.
- API declares 194 files totaling 3,278,332,198 bytes; names contain 16
  participant IDs (`P1`–`P16`), one session per participant. Figshare's
  rendered article lists CC BY 4.0; the version API `license_id` field is
  `null`, which is recorded as a metadata inconsistency. Publisher README also
  states CC BY 4.0. The collection code repository is a separate work and has
  no `LICENSE`/`COPYING` file at the inspected revision; do not reuse its code
  without separate rights review.
- Official code repository revision:
  `73f9f44d948bd4849bb873508bab0d7d49654ded`.
- The complete Figshare archive is approximately 3.05 GiB. Metadata-only
  aggregation shows that `engagement_log.csv`, `ACC.csv`, `GYRO.csv`,
  `Polar_ECG.csv`, and `MARKERS.csv` together total 652,845,710 bytes (0.608
  GiB) across all 16 participants. This is a possible selective sensor
  subset, not an acquired or validated corpus; the current C: free space is
  below the preserved 2 GiB working reserve, so acquisition is not feasible
  under the current storage constraint.

## Task and label contract

The official task predicts each participant's response to “How difficult was
it to pay attention during the last minute of the lecture?” on an ordinal
1–5 scale, using the preceding 44 seconds of sensor data. `X` responses denote
external distraction and are excluded by the publisher's benchmark. The
ratings are subjective self-reports, not externally verified attention or
learning outcomes. Some participants use only a narrow portion of the scale,
so windows must remain grouped by participant and class/participant support
must be reported.

The publisher's fixed 4-fold split is participant-disjoint:

| Fold | Held-out participants |
|---|---|
| 1 | 1, 2, 3, 10 |
| 2 | 4, 5, 7, 9 |
| 3 | 6, 8, 11, 12 |
| 4 | 13, 14, 15, 16 |

The 8 lecture stimuli are reused across participants and are from MIT Open
Learning. Those video assets are not part of the raw participant-sensor
archive; their rights and availability are separate. Avoid video input in any
EduGage-derived probe unless the exact stimulus license and split controls are
audited independently. A video-only arm could otherwise memorize lecture
identity rather than participant state.

## Reported benchmark evidence and limits

The official project reports mean ± SD over the four participant folds:

| Published model | Within-1 accuracy | Binary accuracy | Binary macro-F1 | MAE |
|---|---:|---:|---:|---:|
| Peer-window mean, sensor-free | 53.47 ± 4.24% | 63.49 ± 8.01% | 50.84 ± 5.31% | 1.05 ± 0.12 |
| Modality-aware sensor model | 83.18 ± 6.78% | 70.96 ± 10.17% | 62.90 ± 8.84% | 0.80 ± 0.20 |

These are publisher-reported task-specific results, not our measurements.
They suggest sensor information improves on a simple sensor-free baseline in
this task, but do not reach the project's per-task quality aspiration. The
published metrics are not calibrated 5-way NLL/Brier/ECE, and published
cross-validation results are not a blind final evaluation for this project.

## Fit decision and next gate

Do not add EduGage to the core Path A training corpus or use it to justify a
shared video Lens, cross-attention, model merging, or a multimodal-fusion
claim. Its optional sensor route may be revisited only as a separately
scoped, low-power exploratory Decision task after storage is available and
the pinned raw-file label/window contract is independently validated. Such a
run must use a predeclared participant holdout, report participant-clustered
uncertainty, include label-only and sensor-free baselines, and disclose the
published benchmark exposure. It cannot close the 200-group or blind-audit
gate.

The currently audited MOMENT-1-small checkpoint is a technically runnable,
35.34M-parameter frozen sensor-feature candidate, but its task quality is
unmeasured and its pretraining-overlap status remains unknown in the R1
inventory. Do not describe an EduGage/MOMENT result as non-overlapping until
the checkpoint's exact pretraining cutoff and EduGage collection dates are
matched from pinned evidence.

## Evidence sources

- [Official project page and benchmark](https://zikangleng.github.io/edugage/).
- [Official Figshare article, version 9](https://doi.org/10.6084/m9.figshare.32145994).
- [Official Figshare version metadata API](https://api.figshare.com/v2/articles/32145994/versions/9).
- [Official code repository at pinned revision](https://github.com/ZikangLeng/EduGage/tree/73f9f44d948bd4849bb873508bab0d7d49654ded).
- [Official MIT Open Learning Library](https://openlearninglibrary.mit.edu/) (the external lecture-video stimulus source; not acquired).
