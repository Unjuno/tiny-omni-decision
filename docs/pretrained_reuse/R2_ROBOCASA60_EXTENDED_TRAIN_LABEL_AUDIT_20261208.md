# RoboCasa 60-task TRAIN label audit

**Status:** Source-label support audit only. This is not model training, a model-quality result, or admission of the dataset for product use.

## Scope and provenance

- Source: `nvidia/PhysicalAI-Robotics-Manipulation-Kitchen-Demos`, pinned revision `522e4ffa3bb9d9729f79b241c65fc9e589f2659c`, CC BY 4.0.
- The audit covers only 880 PRETRAIN episodes from the 20 added tasks whose groups are assigned to the existing frozen TRAIN split. It observes 569 underlying groups across 777,694 frames.
- The 880 Parquet files total 119,701,211 bytes. Every downloaded file was checked against its SHA-256 and size in the pinned Hub listing before parsing.
- Validation payloads/labels, prior/reserved episode labels, and video/image payloads were not read. No model was fitted or evaluated; no GPU or paid compute was used.
- Existing 40-task and 60-task split artifacts were read-only. The underlying raw files and full receipts remain outside Git at `D:\CodexArtifacts\pretrained-reuse-r2-local\robocasa365-extended-train-target-audit-20261208-attempt-01\run`.

## Observed target support

| Signal | TRAIN observation | Interpretation for data design |
|---|---:|---|
| Action values | 9,332,328 / 9,332,328 finite | Dense frame-level control targets exist in the inspected files; this alone says nothing about action quality or generalization. |
| Frames with active base motion | 342,606 / 777,694 (44.1%) | Motion is present in a substantial subset, but some tasks have no active base motion under the inspected threshold. |
| Positive reward frames | 14,454 / 777,694 (1.86%) | Reward is sparse and unsuitable as the sole dense auxiliary target without a deliberate temporal/imbalance treatment. |
| `done` labels | 880 episodes have `done` only on the final frame | `done` provides episode-boundary supervision, not a dense intermediate objective. |
| Gripper sign transitions | Present in 19 / 20 tasks; 797 episodes contain both signs | Gripper behavior offers a more frequent task signal than reward, though transition counts vary and one task is constant-sign. |

These findings support retaining action as the primary supervised output and treating reward/done as sparse auxiliary signals. They do **not** establish that a shared latent, multiple output heads, cross-attention, recurrent memory, or closed-loop feedback improves a decision model. RoboCasa is robot-control data; translating it into the repository's option-probability Decision interface and defining a task-relevant evaluation remain open gates.

## Integrity receipts

- Frozen added-task grouping result SHA-256: `856cf60d707ad682357361b1d31a96aa0c7d3f725918154a99a0260840d03d90`
- Frozen added-task group rows SHA-256: `80e7662876e2160251159b5a7badba53c61d274f50ac4feeb667543536d8883e`
- Frozen combined 60-task split SHA-256: `54b6ee45ccb4376cf88d68a4a42125b31c62b08aecaa6e739dead300e92c198e`
- Pinned source-file listing SHA-256: `e207882e6fef1d0d474c64e97fc74913ce075f8f06a039aed8fd5f8f04a60027`
- Full local result JSON SHA-256: `3be5b64e1eae558027bf26467cfcad28621cff6a9aa2b9de9397ccbf36beb396`
- The full result includes per-episode receipts and per-task statistics; the concise findings above are the portion committed to Git.

## Decision

This audit strengthens the data-quality picture for a **robot action/outcome** experiment, but it does not clear the broader pretrained world-representation goal. Do not start a new multi-output model run on this evidence alone. First define a Decision-compatible target and a fixed task-specific validation protocol, then decide whether the existing frozen-feature Path A can consume these labels without leaking group identity or changing the project task.
