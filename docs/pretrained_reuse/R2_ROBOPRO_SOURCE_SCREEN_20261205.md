# RoboPro source screen — 2026-12-05

## Decision

`NOT_ADMITTED_FOR_FIT_OR_QUALITY_SELECTION`. RoboPro is a potentially useful
narrow action-learning source: the pinned repository describes synchronized
three-camera video, robot state, action sequences, and task-language prompts.
It is small enough to fit the present local disk. However, the pinned metadata
does not provide a validation split, operator/collection-session identity, or
a mapping from its 1,622 prompt IDs to the 80 base tasks claimed by the card.
The data card also says the episodes come from one fixed lab and one Aloha-
Agilex unit, with no scene/camera variation and a small operator pool. These
limitations prevent a defensible independent task/source evaluation for the
proposed multi-output architecture.

The observed actions are teleoperated demonstration commands, not verified
optimal choices or task-success labels. The metadata does not declare audio or
outcome labels. This source therefore cannot validate speech, drawing, generic
video understanding, or a broad Omni Decision model. Do not add auxiliary
heads just because the dataset has synchronized streams; a later narrow
experiment would need to compare action-only against action plus an explicitly
defined future-state target on a genuinely held-out task/source split.

## Pinned source and rights

- Dataset: [Hoshipu/RoboPro](https://huggingface.co/datasets/Hoshipu/RoboPro)
- Repository revision: `90ec789bf4018eb9c0f75da9f69aab5c185f0fd0`
- The pinned Hugging Face metadata declares CC BY 4.0. The README byte hash is
  `4839860a9f4a1c074a0127303f29f22783047982937c8c3eb719e432610b8d54`.
  Attribution is required. The uploader's authority to license all underlying
  materials has not been independently established; retain rights status as
  `REVIEW`, not a legal clearance.
- Pinned repository `usedStorage`: 43,545,131,315 bytes (about 40.55 GiB),
  including 16,000 Parquet episode files and 48,000 MP4 files. This is a
  publisher-hosted metadata value, not a local download. Current D: free space
  was 69,104,529,408 bytes; no media was downloaded.
- Metadata hashes:
  - `meta/info.json`: `91c7d161a416685b08f9db5b195a6ba02f7047d966fa188e0262f854af386cfe`
  - `meta/episodes.jsonl`: `88492784987d483618b5144f37bac8c3036bdaaa11d2df730f7b26a804b68658`
  - `meta/tasks.jsonl`: `8e114f65fd235eeac8fcd1b32e3c95a859613c6e4af119179366394b976d65bc`
  - `croissant.json`: `b14029ac2607facab7f334cbd0365dae0abeb2ad496466f13ee896520c913904`

## Metadata audit

Only the README, Croissant metadata, `info.json`, `episodes.jsonl`, and
`tasks.jsonl` were fetched from the pinned revision. No Parquet row values,
video frames, action/state values, or model outputs were read.

| Property | Data-card claim | Pinned metadata observation |
| --- | --- | --- |
| Episodes | 15,999 | 16,000 (`episode_index` 0–15,999) |
| Frames | 3,728,445 | 3,728,773 |
| Tasks | 80 base tasks with clean and clutter variants; 1,622 unique prompts | 1,622 task rows; episodes point to natural-language prompt strings |
| Official split | Not described as a train/validation evaluation | `train: 0:16000`; no validation/test split |
| Streams | Three RGB camera views plus synchronized 14-DoF state and action | Confirmed in `info.json`; 50 fps; H.264; audio explicitly false |
| Episode identity | Individual episode indexes | Present, but no operator, session, recording setup, or independent task-family key |

The card and `info.json` disagree on episode and frame counts. The episode
metadata has only `episode_index`, `tasks`, and `length`; the task table has
only `task_index` and `task`. The 1,622 prompt strings are not mapped to the
80 claimed base tasks or 880 clean/clutter task variants. Counting paraphrased
prompts as independent task groups would create leakage risk. Exact prompt
holdout would also not prove semantic task disjointness.

The sample is a fixed-lab, fixed-robot setup. Holding out the 80 base tasks
could support a small task-transfer diagnostic if the publisher supplies the
mapping and source licensing is resolved, but 80 groups is below the
repository's provisional 200-group screen. A task/source bootstrap would have
low power and must not be reported as a stable product-quality estimate.

## Disposition for the proposed shared-output model

RoboPro contains a possible primary target (demonstrated action) and a
potential auxiliary target (future state or future visual representation).
It contains no verified speech, drawing, or task-success targets. The
architecture question can be tested here only as a narrowly scoped robotics
experiment, not as the user's multimodal product test. The appropriate
comparison, after the source/task mapping gate is resolved, would hold the
same episodes, features, split, and initialization fixed while comparing:

1. frozen visual/state/task features with an action-only head;
2. the same model with one defined future-state auxiliary loss;
3. cross-attention or an ensemble only if that controlled comparison shows a
   held-out task gain and training-only gradient evidence justifies it.

Report task-grouped uncertainty, action and future-state metrics separately,
input ablations, and whether state-only or task-only shortcuts explain the
result. Do not claim that synchronized input alone establishes multimodal
necessity. The current source is not admitted, so no model fit or checkpoint
selection was run.

## Scope and limits

Metadata only; no media, episode action/state values, public test labels,
sealed audit, model, feature cache, or GPU was accessed. No download, fit,
legacy artifact/worktree change, or split was created. Reconsider only if the
publisher clarifies the episode-count discrepancy, supplies an auditable
base-task mapping and collection-group metadata, and establishes the rights
scope for the exact media and annotations.
