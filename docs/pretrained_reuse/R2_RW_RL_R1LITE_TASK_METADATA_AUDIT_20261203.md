# RW-RL task and R1Lite metadata audit — 2026-12-03

## Disposition

`CANDIDATE_NOT_ADMITTED_FOR_DECISION_QUALITY`. The pinned RW-RL release is a
promising source for synchronized video, robot-state, motion/action, and text
task targets. The 31 task-level metadata files cover 33,830 episodes and
73,621,000 frames, but all 31 declare train only. Seven task folders omit
vendor, source, and location identifiers; the remaining task metadata exposes
only three distinct source and location values and does not identify people or
sessions. No task schema declares audio or a reward/success/done target. The
release could support motion/action plus state-prediction heads, but its current
metadata does not provide the independent evaluation and outcome supervision
needed to establish Decision quality.

## Relevance to the shared-latent / output-feedback proposal

Do not repeat the same architecture experiment on the already exposed RoboCasa
development cohorts. The repository has already measured a frozen-feature
shared cross-attention latent with separate movement-decision, action,
future-state, future-video-latent, and simulator-stage outputs and distinct
losses. On the smaller OpenDrawer comparison, multi-task Accuracy was 60.7%
versus 57.3% for action-only, but NLL was slightly worse (0.7855 versus
0.7843) and scene-bootstrap intervals included zero. On the expanded cohort,
the cross-attention multi-output action normalized MAE was 0.3249 versus 0.3189
for its matched action-only control. A fixed 50:50 ensemble improved over the
two multi-output components on that exposed validation, but its 0.3210 action
MAE did not beat the action-only control; this does not isolate a causal gain
from auxiliary losses.

The predicted-state feedback rollout also degraded: action MAE rose from
0.07780 to 0.13026, and stage accuracy fell from 0.97603 to 0.57763. This was
teacher-forced checkpoint reuse, not closed-loop interaction with a physical or
simulated environment. These results argue against adding branches, output
ensembling, or autoregressive feedback to a product model without a new
independent cohort and target-valid task. Full protocols, artifacts, and limits
are recorded in [the shared-latent experiment](R2_ROBOCASA_SHARED_LATENT_MULTITASK_20261130.md),
[the expanded multi-output results](R2_ROBOCASA_EXPANDED_MULTIOUTPUT_RESULTS_20261201.md),
[the fixed ensemble comparison](R2_ROBOCASA_MULTITASK_ENSEMBLE_20261202.md), and
[the state-feedback diagnostic](R2_ROBOCASA_STATE_FEEDBACK_20261130.md).

RW-RL's robot-state/action streams could eventually support different motion
and state-prediction heads, but its train-only metadata, missing person/session
identity, and absent outcome labels do not supply the fresh evaluation data
needed to decide whether those branches help. No fit is justified from this
metadata screen.

## Scope and pinned source

This was a metadata-only audit of the official
[`MINT-SJTU/RW-RL-Dataset`](https://huggingface.co/datasets/MINT-SJTU/RW-RL-Dataset)
at repository revision `7fe64eb2c43346f3aea587d4e25e50fbb04ee7df` (the
observed `HEAD` on 2026-12-03). The repository's dataset license file is
CC BY 4.0. We fetched the pinned README and license, all 31 task-level
`meta/info.json` files, plus `meta/tasks.parquet` and the three small
`meta/episodes` Parquet shards for one R1Lite task to D: for structural checks.
No video, sensor time series, action rows, checkpoint, or model output was
downloaded or opened. No access form was submitted.

The Hub reports 5.52 TB for the repository; no media payload was requested.
The publisher's README describes this as a continuously expanding multi-task
data program and says each episode is expected to pass automated checks and
human review. That program-level statement does not establish review coverage
for every file or disclose reviewer agreement.

## All-task metadata scan

The pinned README names 31 task folders. Their task-level metadata sums to
33,830 episodes and 73,621,000 frames across three robot types. All 31 declare
only a `train` split. Every task exposes robot state and action features; none
declares an audio feature or reward/success/done field. Among the 137 declared
video streams, 116 explicitly set `has_audio: false`; the other 21 omit that
flag, but none has a separate audio feature. Task folder counts are 19
Galaxea R1Lite, 5 G2A, and 7 `bi_so_follower` (SO101/BI-SO101). Ten task
folders are 15 FPS and 21 are 30 FPS. The state/action schemas are consistent
within each family but have different dimensions:

| Robot family | Task folders | Action dimensions | State dimensions |
|---|---:|---:|---:|
| Galaxea R1Lite | 19 | 20 | 62 |
| G2A | 5 | 44 | 97 |
| `bi_so_follower` (SO101/BI-SO101) | 7 | 12 | 12 |

A shared encoder could feed robot-specific heads; a single unqualified action
head would mix incompatible outputs. The full release therefore offers useful
action and state targets for a narrow multi-head probe, but it does not supply
the independent person/session split, audio supervision, or outcome labels
needed for a general Decision quality claim.

Only three distinct non-empty source IDs and three distinct non-empty
locations appear in those task-level records. Seven task folders (all six
SO101 folders and the BI-SO101 insert-screw folder) omit vendor, source, and
location. None of the 31 `meta/info.json` files contains a person, operator,
participant, or session key. This does not establish that the underlying
episodes are person-disjoint. A future task-held-out test would be cross-task
transfer evidence, not a substitute for person/session-independent testing.

The 31 folders contain 27 normalized task prompts. Four prompt groups each
appear twice, once at 15 FPS and once at 30 FPS. These pairs must be kept in
the same split; the separate task IDs do not prove that the recordings or
underlying collection groups are independent. Seven folders also lack a task
ID.

## Observed task structure

| Measure | Pinned `plug_charger_to_power_strip` task |
|---|---:|
| Episodes | 2,308 |
| Frames | 1,363,911 |
| Duration in task info | 90,927.4 s |
| Frame rate | 15 Hz |
| Hub split | train: `0:2308`; no validation split |
| Video views | 4 synchronized RGB streams |
| State/action streams | robot joint, gripper, chassis/IMU, end-effector pose, and action vectors |
| Audio | absent; video metadata declares `has_audio: false` |
| Episode success/reward/done fields | absent from this task's declared feature list |

The three pinned episode metadata shards contain 1,000, 1,000, and 308 rows.
Episode indices cover 0–2,307 exactly once, with no duplicate indices. The
episode schema has no operator, person, participant, collector, session, or
source-identity field. Top-level task metadata reports one vendor, source,
device type, location, and task ID. The per-episode `task_scene` and `task_label`
are each constant across all 2,308 episodes.

There are two normalized `task_instruction` sequences among the 2,308 episodes:
the 2,307 six-step lists normalize to one sequence, while one episode contains
only five subtasks. The exact-string variants of the six-step list differ in
whitespace. This is a small but concrete annotation-completeness issue; it
does not justify dropping or repairing that episode without source
clarification.

The available targets can support a narrowly named action/motion prediction
experiment after a valid split is established. They do not directly support
speech, drawing, or task-success output branches for this task. State/action
prediction error alone would not establish successful task decisions.

## Data-quality decision

1. Do not fit or select a Decision model on this single task using a random
   episode split. The dataset exposes no independent validation split or
   episode-level person/session grouping key.
2. Keep this source as a prospective action/motion plus state-prediction
   candidate. A future task-held-out experiment across several task folders
   could test transfer to a different task, but must be labeled as
   task-transfer evidence and preserve source/scene grouping where available.
3. Before a quality experiment, audit the chosen tasks' complete metadata,
   video/state/action timestamp alignment, action degeneracy, duplicate source
   episodes, and human review coverage. Define decision outcomes separately
   from imitation targets.
4. Keep audio/video fusion claims separate: this release's video streams have
   no audio, so it cannot validate an audio branch or audio-video fusion.

## Reproducibility

External metadata-only artifacts:
`D:\CodexArtifacts\pretrained-reuse-r2-local\rwrl-r1lite-plugcharger-metadata-20261203-attempt-01\`.
All 31 task-level `meta/info.json` files and their aggregate audit are in
`D:\CodexArtifacts\pretrained-reuse-r2-local\rwrl-task-info-metadata-20261203-attempt-01\`.
The machine-readable receipt records sizes and SHA-256 for every downloaded
metadata file. No GPU, training, inference, paid compute, or sealed evaluation
was used.

Primary references: [pinned dataset card](https://huggingface.co/datasets/MINT-SJTU/RW-RL-Dataset/blob/7fe64eb2c43346f3aea587d4e25e50fbb04ee7df/README.md),
[pinned dataset license](https://huggingface.co/datasets/MINT-SJTU/RW-RL-Dataset/blob/7fe64eb2c43346f3aea587d4e25e50fbb04ee7df/LICENSE).
