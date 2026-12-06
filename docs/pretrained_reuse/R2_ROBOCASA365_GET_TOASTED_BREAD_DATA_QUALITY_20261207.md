# RoboCasa365 GetToastedBread data-quality audit — 2026-12-07

## Decision

`REVIEW_NOT_ADMITTED_FOR_MULTI_OUTPUT_DECISION_FIT`. This archive is a useful
rights-pinned, multiview video/state/action source for a narrow robot-control
task. It is not adequate evidence for the proposed general Omni Decision model
or for a shared-latent, multi-output quality claim: it contains no audio, only
one task, identical task-name and instruction labels on every frame, continuous
actions rather than supplied-option decisions, and only 59 scene groups that
are fresh relative to the prior local RoboCasa archives inventoried here.
Those 59 groups are not globally unseen and are below the roadmap's provisional
200-group screen. No train/validation split was created.

The measured reward/done fields do vary, but are sparse: reward is 1 on 1,649
of 160,526 frames, and `done` is true on 103 frames (one terminal row per
episode). This can support narrow success/termination auxiliary targets after
additional independent groups are found; it does not, by itself, justify
adding output branches or establish that they learn distinct useful functions.

## Pinned source and immutable local artifact

- Publisher dataset: [NVIDIA PhysicalAI Robotics Manipulation Kitchen Demos](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Manipulation-Kitchen-Demos/tree/522e4ffa3bb9d9729f79b241c65fc9e589f2659c).
- Exact dataset revision: `522e4ffa3bb9d9729f79b241c65fc9e589f2659c`.
- Dataset card license: CC BY 4.0. The pinned dataset README SHA-256 is
  `cca8c1790b36f1c0be28d74ae2e02f64487bc29abd281dffc9e1da073a793b87`.
- Exact archive path:
  `pretrain/composite/GetToastedBread/20250731/lerobot.tar`.
- Publisher LFS and locally verified archive SHA-256:
  `8f622963c5f44d2fc84f0cdfb162e75ceaff26198f2db87d0ec9463df486e84f`.
- Archive size: 450,406,400 bytes. This differs from the older Box metadata
  size (450,590,720 bytes); the Box share was unavailable and its ETag was not
  an immutable content hash. The NVIDIA mirror archive is treated as its own
  independently pinned file, not asserted byte-equivalent to that Box item.
- Local archive:
  `D:\CodexArtifacts\pretrained-reuse-r2-local\robocasa365-get-toasted-bread-data-audit-20261207-attempt-01\source\lerobot.tar`.
- Machine audit:
  `quality-audit-v2.json`, SHA-256
  `c984261cd15de702a2ae488df3b0d42b583c1339cdf55106d36c72a65b16c2ac`.
- Machine-readable summary:
  [`robocasa365-get-toasted-bread-data-audit-20261207.json`](../../manifests/pretrained_reuse/robocasa365-get-toasted-bread-data-audit-20261207.json).

The exact [pinned RoboCasa source](https://github.com/robocasa/robocasa/tree/8471065f52d088a0070d310c0d6ed599d099089e)
contains a `GetToastedBreadLabeler` that can derive five subtask stages by
replaying simulator state. These are privileged, rule-generated labels rather
than independent human judgments. The simulator runtime (`robocasa`,
`robosuite`, and `mujoco`) was absent from the local Python environment, so
stage labels were not generated or evaluated. Treat them as a separate
potential simulator-behavior target, never as an existing annotation.

## Direct archive checks

The tar was read in place without extraction. All 842 members were inventoried;
the summed uncompressed member size is 449,784,650 bytes. The metadata reports
103 episodes, 160,526 frames, one task, and 309 videos. Every episode has one
Parquet file and all three camera streams (`robot0_agentview_left`,
`robot0_agentview_right`, `robot0_eye_in_hand`); each stream has 103 files.
The dataset metadata describes the videos as H.264, 256×256 RGB, 20 fps, and
without audio. Video payloads were hashed but not decoded, so exact
frame-level cross-camera/state synchronization was not independently checked.

The 103 episode manifests, `ep_meta.json` records, Parquet files, and video
files align. Every Parquet row count matches its episode length and the total
matches `info.json`. State, action, and reward values are finite; timestamps
strictly increase and frame indices are contiguous within each episode. All
309 video files have distinct SHA-256 hashes within the archive and none
matches an exact video hash in the 14 prior local RoboCasa tar archives scanned.
The stored observation is 16-dimensional proprioceptive state and the action
target is a 12-dimensional continuous vector.

| Data evidence | Measured result |
|---|---:|
| Episodes / frames | 103 / 160,526 |
| Raw `(layout_id, style_id)` groups | 98 |
| Groups also present in prior local archives | 39 |
| Fresh relative to those local archives | 59 |
| Task-description labels | One value on all 160,526 frames |
| Task-name labels | `GetToastedBread` on all 160,526 frames |
| Reward `0.0` / `1.0` | 158,877 / 1,649 frames |
| `done=false` / `true` | 160,423 / 103 frames |
| Per-episode nonzero reward count | 16 in 102 episodes; 17 in 1 episode |
| Camera videos | 3 × 103; no exact duplicate video hashes |

The label column names include `annotation.human`, but the observed task-name
and task-description values are task-level metadata repeated over all frames;
the field name alone does not prove independent per-frame annotation quality.
The 160,526 rows must not be presented as 160,526 independent Decision labels.

### Existing local RoboCasa archive context

The 14 older local `.tar` files scanned for overlap contain 2,276 episode
manifests, 850,337 rows, and a union of 1,221 raw `(layout_id, style_id)`
groups before accounting for role and prior experiment exposure. This total
includes an exact byte-identical duplicate of the PickPlaceCounterToStove
pretraining archive (SHA-256
`9ca2f9e95a73382711273f885c496011e30629c2c4ee23f29168811b866ef74a`) and a
separate `target-human.tar` archive with 514 episodes in only 10 groups. If
that target-role archive and the byte-identical duplicate are excluded, the
remaining inventory is 1,654 episodes / 688,867 rows across 1,211 scene
groups. This is a storage inventory, not a newly eligible training or
validation corpus: several source tasks already have prior experiments, and
their example-level usage/exposure must be reconciled before any reuse. Scene
groups are deduplicated across task archives in the union count; row and episode
totals are not independent-sample counts.

## Audit correction and reproducibility

An earlier one-off `quality-audit.json` called its reward summary
`reward_unique_values_counts` and counted 103 episodes containing each unique
reward value. That field name and count did **not** represent frame-level
frequencies. The original file is preserved; the corrected reusable audit
script writes the correctly named `reward_step_counts` and `done_step_counts`
to the separate `quality-audit-v2.json` above. The new script also validates
archive SHA, manifest alignment, camera coverage, frame totals, finite values,
and prior-archive exact-media overlap. Its focused tests pass (3 tests), and
Ruff passes.

No video was decoded for this audit; no model was loaded or fit; no validation
or sealed audit was accessed; no GPU was used. No existing run, checkpoint,
dataset, or artifact was changed. No archive or media was added to Git.

## Relevance to the proposed multi-output architecture

This archive can supervise continuous action imitation and sparse reward or
termination prediction from language, camera video, and proprioceptive state.
It cannot supervise audio output, image generation, speech generation, or a
general supplied-option Decision distribution. Dense subtask labels would
require replaying the pinned simulator labeler and would remain simulator-rule
targets. The small number of fresh scene groups also prevents a credible
independent group-held-out quality estimate here.

Therefore this result supports the user's data-first caution: first secure
enough independently grouped, task-valid, auditable targets. Do not add
cross-attention, ensembles, or specialized branches to this cohort just because
the architecture can assign each branch a different loss. Revisit this source
only as part of a larger, predeclared multi-task robot-control cohort, with
scene-grouped train/validation, reward/stage/action priors, per-head metrics,
and shuffled-video / state-only / video-only ablations.
