# RoboCasa365 PRETRAIN group extension — 2026-12-08

## Finding

Adding 20 more fixed-hash PRETRAIN tasks increased task coverage but added
only **154 globally new layout/style group IDs** after reconciling with the
previous 40-task cohort and 14 prior local archives. The candidate rows reuse
many of the same kitchen groups across tasks. This is a useful warning against
counting each task/episode as an independent environment sample.

The combined, group-safe 60-task identity split has 1,161 fresh group IDs:
928 TRAIN and 233 validation. The original 40-task assignments (805/202) were
preserved. Only the 154 new groups were assigned; 31 went to validation under
the fixed seed-17 hash rule. Validation support remains just 5–18 groups per
task across the 60-task inventory. This is metadata coverage, not an admitted
training cohort or a model-quality result.

## Frozen source and scope

- Dataset: NVIDIA PhysicalAI Robotics Manipulation Kitchen Demos,
  revision `522e4ffa3bb9d9729f79b241c65fc9e589f2659c`.
- Terms recorded by the pinned source: CC BY 4.0, subject to retaining the
  dataset attribution and verifying applicable asset-specific conditions.
- Task selection: ranks 41–60 from the fixed seed-17 SHA-256 task order after
  the existing used-task exclusions. The selection was frozen before fetching
  group metadata. PRETRAIN paths only; target paths were not requested.
- Read 2,070 `ep_meta.json` identity records and retained only task name,
  `layout_id:style_id`, source path, and metadata SHA-256. No episode labels,
  Parquet, video, image, sensor stream, model, checkpoint, or sealed audit was
  read.
- The independent split produced by the new 20-task audit was **not** appended
  directly. An independent split could assign the same kitchen group to
  TRAIN in the old cohort and validation in the new cohort. The extension
  script inherits the existing 40-task group assignments and splits only the
  154 globally new identities, preventing that cross-cohort leakage.
- `layout_id:style_id` remains a proxy for a scene identity; the available
  metadata does not expose a separate explicit physical-scene key.

## Measured group accounting

| Scope | Candidate groups | Prior/reserved or repeated | Fresh groups | TRAIN | Validation |
|---|---:|---:|---:|---:|---:|
| Existing 40-task cohort | 1,973 | 966 | 1,007 | 805 | 202 |
| Added 20-task cohort | 1,384 | 1,230 | 154 new to the existing split | 123 added | 31 added |
| Combined 60-task cohort | — | — | 1,161 | 928 | 233 |

The added 20 tasks contain 721 group IDs that do not occur in the 14 prior
local archives, but 567 of those already occur in the existing 40-task
candidate split. Thus those 20 tasks contribute 154 new global group IDs, not
721 independent settings. Among all 60 tasks, validation group counts range
from 5 to 18; none supports a high-confidence per-task result by itself.

## Data decision

Do not start another fit from this extension alone. It improves identity
coverage, but it does not establish label quality, an adequately powered
task-specific validation set, a user-aligned option-choice target, audio
coverage, or real-world transfer. The earlier action probe also found that
uniform query times missed some meaningful action modes. A future action
benchmark needs event-aware TRAIN sampling, target-type-aware losses and
metrics, and evaluation sampling that does not inspect target labels.

For the shared-latent/multiple-output proposal, this source can support a
narrow video/state-to-action study. It cannot test audio/video fusion or
calibrated probabilities over supplied options. Prior results on a five-task
subset found that an auxiliary future-state loss worsened action error, so
more output branches should not be added without a new, independently split
cohort and a target-contract reason for each branch.

The data-first next step is to prioritize a source/task with more independent
validation groups and mechanically or independently verifiable decision
targets. If RoboCasa remains the chosen source, first establish target
semantics and event coverage on TRAIN, then freeze a new group-safe cohort
before measuring another Path A variant. Do not promote the existing
development validation or claim the 95–98% Omni target from this robotics
imitation result.

## Reproduction and artifacts

- Metadata fetch: `scripts/pretrained_reuse/audit_robocasa365_pretrain_groups.py`
- Cross-cohort split extension:
  `scripts/pretrained_reuse/extend_robocasa365_pretrain_group_split.py`
- CPU regression tests:
  `tests/test_extend_robocasa365_pretrain_group_split.py`
- External results and full group assignments:
  `D:/CodexArtifacts/pretrained-reuse-r2-local/robocasa365-pretrain-group-inventory-20261208-attempt-03/`
- Combined split SHA-256:
  `54b6ee45ccb4376cf88d68a4a42125b31c62b08aecaa6e739dead300e92c198e`.
- No GPU, training, paid compute, media download, or model evaluation was
  performed. The external GPU process was left untouched.
