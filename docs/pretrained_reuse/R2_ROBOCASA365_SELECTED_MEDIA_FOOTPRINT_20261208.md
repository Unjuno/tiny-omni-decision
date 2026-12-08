# RoboCasa365 frozen 60-task Path A media footprint — 2026-12-08

## Finding

At pinned dataset revision `522e4ffa3bb9d9729f79b241c65fc9e589f2659c`, the
frozen 60-task split selects 2,580 TRAIN and 662 validation episodes. A
read-only Hub file-tree audit found that the exact Path A inputs—each selected
episode's Parquet plus its `robot0_agentview_left` MP4—total **2,893,965,007
bytes (about 2.69 GiB)**: 452,836,584 bytes of Parquet and 2,441,128,423 bytes
of video. All 60 tasks have selected episodes; 15 are atomic and 45 composite.

This is a meaningful increase in episode/task coverage, but not an equivalent
increase in independent scenes: the frozen split contains 928 global TRAIN
groups and 233 global validation groups. Per-task validation support is only
5–18 groups. The earlier extension audit found that adding tasks 41–60 added
just 154 globally new layout/style groups. More task names and episode rows
therefore do not solve the independent-data bottleneck.

## Data and architecture implications

RoboCasa can support a narrow video/state-to-action experiment. It does not
provide speech, drawing, or other outputs that would justify those branches.
The prior five-task experiment already compared state-only, video-only,
concatenation, cross-attention, a fixed ensemble, and cross-attention with a
future-state auxiliary loss. The auxiliary loss worsened task-normalized
action MAE from 0.31829 to 0.33223; the fixed ensemble scored 0.31213, but its
paired interval against cross-attention included zero. Thus distinct output
losses are testable only when the data contain verified, useful labels for
each output; adding heads by architectural analogy is not supported here.

Before another fit, the data gate remains: define a typed action target and a
task-success check, design TRAIN-only event-aware sampling, and freeze a new
group-safe validation cohort with adequate independent support. The 60-task
metadata split alone is not admitted for fitting. The earlier probe's sparse
uniform query policy missed action modes, and its action MAE is not evidence
of successful task decisions or calibrated JSON probabilities.

## Capacity and execution decision

At audit time C: had 3,046,625,280 bytes free. The selected raw files would
leave about 152.7 MB before accounting for download temporary files, decoded
frames, features, or checkpoints. That is not a safe working margin, so no
payload was downloaded. D: had 37,234,900,992 bytes free; the exact estimate
would fit there, but this audit did not start a transfer or feature extraction.
The RTX 3080 remained occupied by external PID 4528 and was not used.

The current evidence therefore favors improving target validity and
independent validation coverage before scaling model capacity or adding
multi-output branches. If a future run is admitted, preserve the current
60-task split, Path A checkpoints, and the five-task comparison as references;
do not treat a fit on these development labels as product-quality evidence.

## Reproduction

- Metadata-only auditor:
  `scripts/pretrained_reuse/screen_robocasa365_selected_media_footprint.py`
- CPU regression tests:
  `tests/test_screen_robocasa365_selected_media_footprint.py`
- External input/result:
  `D:/CodexArtifacts/pretrained-reuse-r2-local/robocasa365-selected-media-footprint-20261208-attempt-01/footprint.json`
- Result SHA-256:
  `F1D5E47453AA15DC73BC3EAC4E36AB770232DF9892E398DB892C01BA93BD4F96`
- Frozen split SHA-256:
  `54b6ee45ccb4376cf88d68a4a42125b31c62b08aecaa6e739dead300e92c198e`
- No labels, Parquet contents, media, model, checkpoint, sealed audit, or GPU
  were accessed. No download, training, paid compute, or process intervention
  occurred.
