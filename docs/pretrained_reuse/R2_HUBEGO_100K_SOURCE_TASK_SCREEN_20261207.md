# HubEgo-100K source/task screen — 2026-12-07

## Disposition

**`PROMISING_VIDEO_IMU_PRETRAINING_SOURCE_NOT_ADMITTED_FOR_DECISION_FIT`.**
HubEgo-100K is a potentially useful source for video/IMU temporal representation
reuse or imitation-learning research. Its public card does not establish a
validated, supplied-option Decision benchmark. It is access-gated, and no data
access request was submitted or accepted in this screen. Do not use it for a
quality claim or for multi-output branch training yet.

## Pinned public metadata

- Official [dataset card](https://huggingface.co/datasets/HubLabs/HubEgo-100K)
  and pinned [README at revision
  `2cd099f4db2b36d26b9c01aca4784c17a30753f2`](https://huggingface.co/datasets/HubLabs/HubEgo-100K/blob/2cd099f4db2b36d26b9c01aca4784c17a30753f2/README.md).
- The pinned README was fetched from the revision-specific public URL; SHA-256
  `7857e71b38b386b61a92ea4f0a79a3610b6dd4f986a98a97507a3b23a975276a`
  (20,387 UTF-8 bytes).
- The card declares CC BY 4.0, including commercial use, with attribution, and
  requests name, organization, country, and intended use to grant gated access.
  No personal information or agreement was submitted. Credit and any product
  data-retention implications still need review before use.
- The card describes releases 1–3: 30,120 hours, 216,372 episodes, 24,333
  contributors, RGB video and IMU. Audio, location, device identifiers, and
  contributor identity are removed. This is not a four-modality source.

## Data quality and task fit

The source has meaningful temporal structure: 30 fps head-mounted video,
frame-aligned accelerometer/gyroscope readings, and native timestamped sensor
streams. The card documents stable `contributor_id` and `recording_id`,
source-recording segments, duplicate-footage flags, timing-quality fields,
and sensor-gap flags. A future split must group at least by contributor and
source recording; episode-level random splitting would leak related work.

Every episode has a task description/instruction, action family, skill group,
difficulty and environment. However, the card says timed action steps are
short model-written phrases and are not human-checked. It does not provide
annotator agreement, verified decision-choice labels, calibrated probabilities,
or a benchmark split. Human review can override some automated curation, but
the card does not quantify coverage or establish label reliability. Treat the
large headline count as raw coverage, not as the number of independent,
validated decision examples.

This could eventually support a narrow, explicit task such as predicting a
next action or checking temporal state against sensor readings, if target
provenance and group-disjoint splits are validated. It cannot currently test
the proposed speech/drawing/motion/prediction output branches together: there
is no audio, drawing target, or verified multi-output supervision. Adding
cross-attention or separate losses now would confound architecture with weak
or absent targets. The current decision is therefore data-first: do not fit a
new fusion or multi-head model on this source from public-card evidence alone.

## Gate status

- Public metadata and license declaration checked at a pinned revision: **PASS**.
- Dataset payload, annotation rows, split IDs, and media accessed: **NO**.
- Access accepted or personal information submitted: **NO**.
- Independent group-disjoint split verified: **NO**.
- Task/label provenance sufficient for Decision quality evaluation: **NO**.
- Supplied-option target and modality necessity established: **NO**.
- Path A fitting or product quality use admitted: **NO**.
- Model, GPU, feature extraction, training, or evaluation used: **NO**.

Before reconsidering, obtain access through the user's account, then audit only
permitted metadata: annotation provenance/QA, duplicate and contributor/site
grouping, split policy, candidate task targets, and payload footprint. Freeze a
group-disjoint corpus and predeclare unimodal/joint/control tasks before any
fit. Do not inspect held-out labels during development.
