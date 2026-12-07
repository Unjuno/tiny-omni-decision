# Wake Egocentric 100h source/task screen — 2026-12-07

## Decision

**`NOT_ADMITTED_FOR_QUALITY_PASS; METADATA_ONLY`.** This source has a useful
video-plus-IMU temporal shape and its pinned card declares Apache-2.0. It does
not currently provide enough independent episode-level examples for the
project's provisional quality gate: 926 episodes versus 1,000 required. The
card reports 448 contributors, but their grouping, episode distribution, and
repeat relationships have not been inspected. There is no audio, robot state,
or action stream; the `observation.state` and `action` schema columns are
zero-filled throughout. Episode task titles/instructions are not by themselves
a calibrated supplied-option Decision benchmark. Keep this as a low-power
temporal-video/IMU lead only, not a quality-pass corpus or product multimodal
proof.

## Pinned source and access

- Dataset: [`wake-inc/egocentric-100h`](https://huggingface.co/datasets/wake-inc/egocentric-100h)
- Hub API revision: `35923b0fc580096905f7df16ee4359b37008965c`, resolved
  2026-12-07; last modified 2026-12-03.
- Pinned README SHA-256:
  `3532ba73f902c154e5b1a3421c02bb27acfd68f6ce3bbd3903c08d2ff5e20d70`.
- Repository card declares Apache-2.0. The Hub API reports `gated: auto`, and
  the current page asks users to agree to share Hugging Face account
  information, while the README describes the export as public and free to
  download without an account. This access-state discrepancy must be resolved
  before any payload request. No terms were accepted and no account details
  were submitted.

## Data/task evidence from the pinned card

The card reports 100.30 hours, 926 episodes, 10,832,086 frames, and 160 tasks,
recorded by 448 contributors across 44 countries and 54 devices. Each episode
is a 30-fps head-mounted phone video with time-aligned IMU; 10,695,325 frames
are reported with IMU samples. Video has no audio. The export is estimated at
527,074,459,941 bytes (about 491 GiB).

The 926-episode count is below the project's 1,000-example eligibility floor
if the prediction unit is one episode. Frame windows could create more
prediction rows, but they would be clustered within at most the reported 448
contributors and would not create more independent human groups. No window-
level target or annotation-validity evidence has been audited. The card lists
160 tasks with substantial task-frequency imbalance; some task names in its
published table appear only once. A robust task-specific option set and
minimum per-class support are therefore not established.

The source is direct human demonstration footage, not robot telemetry. The
card explicitly states there are no measured robot state/action labels; two
corresponding schema fields are zero-filled. This makes action imitation or
robot-control claims invalid without a separate measured target and mapping.
The card's acceptable-use policy prohibits identifying, tracking, profiling,
surveillance, or inference of personal attributes. It says contributors
recorded published tasks under Wake's contributor recording agreement, but
the agreement itself and detailed consent scope were not reviewed here.

There is one `train` split in the published LeRobot metadata; no independent
validation/test split is advertised in the pinned card. Any future use would
need a frozen contributor-disjoint split, task/scenario overlap audit, and
matched video-only, IMU-only, fused, missing-input, shuffled-input, and
time-offset controls. A new split over exposed data would be development data,
not a blind audit.

## Acquisition boundary

Only the pinned README and repository API metadata were fetched. No parquet,
episode metadata, labels, frame tables, video, IMU values, checkpoint, or model
were opened. No personal data were submitted. No GPU, training, evaluation, or
sealed audit was used.

## References

- [Pinned Wake Egocentric 100h README](https://huggingface.co/datasets/wake-inc/egocentric-100h/blob/35923b0fc580096905f7df16ee4359b37008965c/README.md)
- [Hub API at the pinned revision](https://huggingface.co/api/datasets/wake-inc/egocentric-100h/revision/35923b0fc580096905f7df16ee4359b37008965c)
- [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)
