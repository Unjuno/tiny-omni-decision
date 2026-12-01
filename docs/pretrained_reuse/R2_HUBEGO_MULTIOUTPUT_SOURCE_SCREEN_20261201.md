# HubEgo-100K multi-output data source screen — 2026-12-01

## Disposition

`CANDIDATE_PENDING_ACCOUNT_OWNER_ACCESS_APPROVAL`. This is the strongest new
data lead found in this screen for a broad, real-world video + sensor temporal
study. It has enough reported independent contributors to make group-held-out
evaluation plausible and provides several aligned prediction targets. It is
not admitted for fitting: the dataset is gated, the account owner has not
approved access, and the release's annotations need a quality audit. Do not
submit the required access form or retrieve gated dataset files before the
account owner approves it.

Only the public dataset card, public paper, and public Hugging Face repository
metadata were read. No catalog, annotations, Parquet, MCAP, sensor sequence,
video, examples, answer labels, or test/audit material were accessed. No model
was run and no GPU was used.

## Pinned public source and declared terms

- Dataset: `HubLabs/HubEgo-100K`.
- Hugging Face dataset repository revision observed on 2026-12-01:
  `a92c91094e9b847047175817313692b7a62a9d61`.
- Hugging Face API metadata reports `gated=auto` and `license=cc-by-4.0`.
  The public card says content access requires login and a short form asking
  for name, organization, country, and intended use. No form was submitted.
- The publisher declares CC BY 4.0, including commercial use with attribution,
  and says recordings were made by first-party contributors who agreed to AI
  and robotics training/evaluation. This source-level statement is not a
  substitute for the required account access approval.
- The current public card reports release 2 went live 2026-11-23. Releases 1
  and 2 together contain 20,113 hours, 124,991 episodes, 21,259 contributors,
  28,104 contributor-environments, 56 task types, 30 work categories, and 35
  action families. The overall Hub page reports 83.9 TB; the full corpus is
  neither needed nor feasible to acquire locally.

Primary sources: [official dataset card](https://huggingface.co/datasets/HubLabs/HubEgo-100K/tree/a92c91094e9b847047175817313692b7a62a9d61),
[paper](https://arxiv.org/abs/2611.21938), and
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Why this source fits the data-first experiment

Each episode pairs head-mounted 1080p/30-fps video with frame-aligned
accelerometer/gyroscope data and native sensor streams. Per-episode fields
include a task description and instruction, action-family and skill labels,
difficulty, environment, and timed action steps. This could support a narrowly
defined video + IMU Decision task with distinct auxiliary targets from the
same episode, for example:

1. a supplied-option action-family decision from video, IMU, and task context;
2. future IMU prediction from the observed sensor sequence; and
3. temporal step localization or next-step selection.

These are candidate tasks, not frozen tasks or measured results. The input
modality's necessity must be established with video-only, IMU-only,
instruction-only, joint, missing-input, and shuffled-input controls. The source
contains no audio: the publisher says audio was removed before release. It
cannot close the audio gate or prove four-modality quality.

## Data-quality risks and admission gates

- The task taxonomy, contributor count, label balance, and independent group
  support must be recomputed from the exact pinned catalog. Aggregate release
  counts do not establish adequate support for any particular task.
- The paper and card state that descriptions, instructions, action-family,
  difficulty, skill, and timed-step annotations are model-generated, with human
  review overriding automated decisions where available. The publisher says
  timed action phrases are not checked by people. Audit target quality and
  observability before treating them as ground truth; preserve weak-label
  strata instead of filtering examples based on model errors.
- Split by stable contributor identity, while keeping every recording and
  every episode from that contributor together. Also check `recording_id`,
  episode parts, duplicate flags, exact media hashes, and near-duplicate video
  content across splits. The public card does not establish a ready-made
  independent evaluation split.
- Verify per-task group counts, target availability, label consistency,
  timestamp/frame alignment, sensor gaps/holds, repeated frames, and task or
  instruction overlap. Do not infer independent examples from the 124,991
  episode count.
- The public card says privacy filtering removes detected faces, minors,
  private text, location, device identifiers, audio, and contributor identity.
  Respect the use restrictions; never attempt to identify contributors.
- Exact overlap with VideoPrism/MOMENT pretraining and any current repository
  training exposure is unknown. Audit provenance before interpreting transfer.
- At the live check, C: had 0 free bytes and D: had 236,096,909,312 free bytes.
  Use D: for any approved bounded subset. Never download the full release; the
  source page reports 83.9 TB. The publisher describes retrieving individual
  episodes and metadata, so first request only the metadata needed for a
  metadata-only admission audit after access is approved.

## Decision

Prior RoboCasa and MAVD results show that multiple losses can train, but their
quality gains are mixed and their source/task limits prevent an architecture
verdict. HubEgo is a higher-volume candidate for testing the user's shared
temporal representation idea because it offers many first-party contributors,
video, aligned sensors, and multiple targets. The weak point is label quality,
not nominal row count. Do not train until the account owner approves access,
the pinned metadata are audited, an untouched contributor-held split is frozen,
and task/annotation quality passes.

If access is approved, the next safe operation is a metadata-only fetch of the
pinned `mono/catalog.parquet`, `mono/meta/annotations.parquet`,
`mono/meta/subtasks.parquet`, `mono/meta/subtask_occurrences.parquet`, and
`mono/episode_flags.parquet`. Then measure per-task independent contributors,
target-label support, scene/recording duplication, annotation missingness, and
the size of a deterministic contributor-disjoint subset before any video or
signal download. Keep the publisher's task split untouched if one is defined;
otherwise build and hash a train/validation split by contributor identity.

## Provenance

- Screened: 2026-12-01 (JST), from worktree source commit
  `b2eb157d682c1b5b9a3f607d9b0b03e8da58d6e0`.
- Local storage: C: 0 bytes free; D: 236,096,909,312 bytes free.
- GPU: NVIDIA GeForce RTX 3080 Laptop GPU, 16,384 MiB; 0 MiB used at check.
- Dataset payload, pretrained checkpoint, model outputs, and large artifacts:
  none accessed or added.
- No data, permissions, personal information, or existing artifacts were
  changed.
