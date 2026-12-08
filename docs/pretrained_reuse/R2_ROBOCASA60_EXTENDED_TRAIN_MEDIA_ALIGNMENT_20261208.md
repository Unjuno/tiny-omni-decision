# RoboCasa 60-task extended TRAIN video/action alignment sample

## Result

A bounded sample of one deterministically selected, frozen-split TRAIN episode
from each of the 20 added tasks passed the pinned video/Parquet alignment
check. For all 20 pairs, decoded video frame count equaled Parquet row count,
and all sampled action/state values were finite. The maximum relative frame
timestamp difference was `3.052e-6` seconds. The sample ranged from 56 to 2,516
frames per episode.

This establishes alignment for the sampled pairs only. It does not establish
that the action labels are semantically correct, that tasks succeeded, that
the full media corpus is clean, or that a model can predict useful decisions.

## Frozen selection and integrity

- Source: `nvidia/PhysicalAI-Robotics-Manipulation-Kitchen-Demos`, revision
  `522e4ffa3bb9d9729f79b241c65fc9e589f2659c`, publisher-declared CC BY 4.0.
- Eligible episodes were the 880 added-task PRETRAIN episodes assigned to the
  existing 60-task TRAIN groups. One episode per task was selected by the
  lowest SHA-256 rank under `17:robocasa60-media-alignment:<source_path>`.
- Video files were listed at the pinned revision before transfer; the total
  selected size was 14,721,508 bytes, below the 200 MiB cap. Every video was
  checked against the listed byte size and SHA-256 before decoding.
- Each paired local Parquet was checked against the previously pinned source
  file manifest before reading. No validation, prior/reserved labels, or
  validation media were read.
- The sample included 9/20 episodes with active base motion, 9/20 with both
  control-mode values, and 18/20 with both gripper values. These are presence
  counts in one episode per task, not estimates of task-level rates.

## Reproduction receipts

- Grouping result SHA-256: `856cf60d707ad682357361b1d31a96aa0c7d3f725918154a99a0260840d03d90`
- Group rows SHA-256: `80e7662876e2160251159b5a7badba53c61d274f50ac4feeb667543536d8883e`
- 60-task split SHA-256: `54b6ee45ccb4376cf88d68a4a42125b31c62b08aecaa6e739dead300e92c198e`
- TRAIN Parquet source-file listing SHA-256: `e207882e6fef1d0d474c64e97fc74913ce075f8f06a039aed8fd5f8f04a60027`
- Preflight plan SHA-256: `7d524b2a1b20a997c10e14da5e7f5d1b38b37997eaec003c0c4104867a2000c7`
- Full result JSON SHA-256: `2ad902911dc7f315a8bb3064db6bcbb5d4cd696dda6007c378d5b31d4c0c9fe2`
- External preflight, full result, and verified videos are preserved under
  `D:\CodexArtifacts\pretrained-reuse-r2-local\robocasa60-extended-train-media-alignment-20261208-attempt-01`.
- Script: [`audit_robocasa60_extended_train_media_alignment.py`](../../scripts/pretrained_reuse/audit_robocasa60_extended_train_media_alignment.py).

## Decision

The added cohort has usable video/action synchronization in the sampled TRAIN
episodes. The earlier label-support audit still applies: action targets are
dense, while reward is sparse and `done` is terminal-only. Neither result
supplies the user-intent-aligned, fixed-option probability target required to
measure Omni Decision quality. Keep this cohort as robot-control research data;
do not treat it as cross-modal Decision validation or promote a multi-head
architecture from these checks.
