# RoboCasa PrepareCoffee pretraining archive audit — 2026-11-30

## Scope and disposition

This is a follow-up to the pinned-source screen in
`R2_ROBOCASA_HUMAN_DEMO_DATA_SCREEN_20261130.md`. It verifies one official
`PrepareCoffee` human-pretraining archive and parses all episode metadata and
Parquet trajectories. It does not open the separate target archive, train a
model, decode video, or use the GPU.

**Disposition: useful for a narrow held-out-scene temporal stage/action probe;
not sufficient as a general Decision training corpus.** The acquired archive
contains real synchronized video, proprioception, robot action, task text and
simulator-derived subtask annotations, but only one composite task and 102
demonstrations. It has no audio. A future quality claim must be scoped to this
task and target type.

## Source and immutable receipt

- Official repository revision: `e1e5355827e76b937255d252d053017e9a225bbd`
- Archive: registry entry `human_pretrain`, `PrepareCoffee`
- Declared source license: CC BY 4.0 for assets and dataset in the pinned
  upstream README; preserve attribution and object-level provenance caveats.
- Download path, outside Git:
  `C:\CodexArtifacts\pretrained-reuse-r2\robocasa-preparecoffee-20261130-attempt-01\preparecoffee-pretrain-human.tar`
- Expected/observed bytes: `232806400` / `232806400`
- Box-provided SHA-1 / observed SHA-1:
  `71e878a5b25ef18ac787fa0492180170f114f31a`
- Observed SHA-256:
  `d140b24618542291a2662269eb05ec2fc2919959ba3ea73fce51d1c867cdfd93`
- Archive contained 102 Parquet episodes, 306 MP4 streams, 307 extras entries,
  and 7 metadata files. Only metadata files were extracted; the archive remains
  intact outside the repository.

## Measured data properties

- 102 episodes and 81,835 synchronized rows; episode lengths 417–1,295, median
  785 rows; declared sampling rate 20 Hz.
- Three 256×256 H.264 views per episode: eye-in-hand, left agent view, and
  right agent view. The archive has no audio track.
- Every episode has one task index and the same instruction:
  “Pick the mug from the cabinet, place it under the coffee machine dispenser,
  and press the start button.”
- State is 16 float64 values and action is 12 float64 values. Common trajectory
  fields include timestamp, frame index, done/reward, and human annotation
  fields. All 102 episodes had contiguous frame indices, a single matching
  episode index, and consistent row counts across the parsed fields; no
  alignment failure was found.
- `ep_meta.json` exists for all episodes and has non-null `layout_id` and
  `style_id`. The `(layout_id, style_id)` key identifies 98 distinct groups;
  four episodes repeat a pair. There are 45 distinct layout IDs and 42 style
  IDs. Keep each pair together in any split. This key is evidence of scene
  diversity, not proof that every rendered pixel or object instance is unique.
- The four simulator-derived subtask labels cover 23,686, 27,933, 26,063, and
  4,153 frames respectively: pick up mug, place mug, press start, and task
  complete. The annotations are stage state, not independent human judgments
  or action-quality labels. The stage vocabulary occurs in the same ordered
  sequence in all 102 episodes, so random frame splits would leak temporal and
  scene structure and produce misleadingly easy results.

## Evaluation implication

The archive can support a small, explicitly narrow study of predicting a
demonstration's simulator-annotated current/next stage from synchronized
observations, with complete `(layout_id, style_id)` groups held out. Before any
fit, freeze whether the target is current stage, next stage, or a human action
choice; do not conflate them. The first validation must be scene-grouped and
include task-text-only, state-only, video-only and joint controls, plus
temporally shuffled video/state controls. Report episode/scene-level metrics
and grouped uncertainty, not frame-count-only accuracy.

The 98 scene keys are far below the source-level 2,500-kitchen/300-task scale
advertised for the complete pretraining collection. This selected single-task
archive therefore cannot answer whether a model is a general multimodal
Decision system. Its repeated fixed stage sequence also makes a temporal
baseline essential: a high score may come from task progress/order rather than
visual grounding. Do not use the privileged subtask labels in a leaderboard
setting where the publisher disallows them.

## Runtime and preservation

At download start, C: had about 18.4 GiB free. The RTX 3080 showed 97%
utilization by an unrelated Orbitune workload and was left untouched. The
archive and metadata extraction live outside Git. No target-set labels or
media, sealed audit, model weights, or legacy artifacts were accessed or
changed. No training or evaluation result is claimed here.

## Reproduction

The audit used Python `tarfile`, `pyarrow.parquet`, JSON metadata and archive
listing against the byte-verified archive. It read all 102 Parquet tables and
the 102 `ep_meta.json` files without decoding the 306 MP4 files.
