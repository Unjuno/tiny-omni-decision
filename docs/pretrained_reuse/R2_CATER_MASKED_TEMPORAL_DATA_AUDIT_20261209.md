# CATER-with-masks temporal data audit — 2026-12-09

## Decision

`DATA_SAMPLE_AUDIT_ONLY_NOT_ADMITTED_FOR_FIT`. This sample shows that the
DeepMind CATER-with-masks representation has useful dense temporal mask
targets, but it does not yet establish a license grant covering the data, a
group-disjoint validation split, or reliable position labels for every visible
mask slot. No model fitting or GPU work is justified by this sample.

This is a synthetic video temporal diagnostic only. It cannot test speech,
audio/video fusion, drawing, real-world action, or general Omni Decision
quality.

## Pinned source and bounded access

- Dataset source: `google-deepmind/multi_object_datasets` revision
  `a32c3bcbb4c75cb7243894d45fb6f226cd906f65`.
- Reader source: `cater_with_masks.py` at that revision; it defines 33 frames,
  64×64 RGB frames, 11 mask channels, per-frame camera matrices, and an
  `[entity, time, xyz]` position tensor.
- Original CATER source revision: `rohitgirdhar/CATER@13a19643f1a2fb24e931df25abd74353e4f2fdcb`.
  Its README states Apache-2.0 for CATER. The DeepMind repository and reader
  also carry Apache-2.0 code terms. The inspected materials do not explicitly
  settle the license scope for the mirrored data payload, so data rights remain
  `REVIEW`; do not fit until that scope is resolved.
- Streamed only pinned TRAIN shards 0, 50, and 99: 1,197 records and
  267,177,054 compressed bytes. Each shard had 399 records, matched its pinned
  GCS generation, size and MD5, and ended with a valid zlib stream. No raw shard
  was written to disk. The published TEST prefix was not accessed.
- TFRecord per-frame CRC was not checked in this bounded run. The whole-object
  GCS MD5 and zlib checksum passed; the parser's CRC32C behavior is covered by
  unit tests. This does not replace full record-level validation.
- Initial-frame RGB/mask/camera/position signatures had no duplicate rows
  within each sampled shard. Cross-shard equality was not tested; these hashes
  are only a duplicate heuristic and do not prove independent scenes.

The immutable metadata inventory is
`C:/CodexArtifacts/pretrained-reuse-r2-local/cater-with-masks-gcs-audit-20261209-attempt-03/inventory.json`
(SHA-256 `c896696ea24b9a679814b96b36df757789e1794cc4a268aede4d0ad09544673c`).
The sampled receipt is `train-shard-sample.json` (SHA-256
`a147844b2039eb8c57d823066c9fd5aaafc85c025823986224c0d959354e51d6`). Both
remain outside Git; the receipt contains no raw image or mask bytes.

## Data quality findings

| Measure across the 1,197 sampled records | Count |
|---|---:|
| Visible entity/frame mask slots | 328,836 |
| Entity/frame slots with non-finite XYZ | 140,151 |
| Visible mask slots whose aligned XYZ is non-finite | 38,829 |
| Duplicate initial-state signatures within sampled shards | 0 |

The non-finite position values cluster in later entity slots, including
visible masks. That blocks treating `object_positions` as a complete,
mask-aligned trajectory target. The masks themselves are a possible target,
but a correct object identity mapping and scene grouping must be verified
before defining a tracking or future-occupancy label.

The mirrored prefix has TRAIN and TEST shards but no validation shard. A
candidate split must be created from TRAIN only, grouping by an audited scene
identity. Shard IDs alone are not proof of scene independence. This sample did
not establish source/scene/media/content overlap against any existing project
corpus.

## Implication for the shared-latent, multiple-loss proposal

The proposal is technically testable, but separate output heads only create
useful specialization when each target is valid, synchronized, and adds
information that the primary Decision target does not already encode. The
current CATER sample could eventually support a narrow video-only test such as
future-mask prediction plus a supplied-option temporal Decision, after the
identity, split, and license gates pass. It does not support speech or audio
losses.

The repository already contains a more directly relevant measured prototype:
the frozen RoboCasa video/state representation used a shared temporal latent
with separate future-subtask and future-gripper-transition heads, individual
cross-entropy losses, and bidirectional cross-attention. On its small,
selection-exposed validation, the auxiliary head raised subtask Accuracy by
2.49 percentage points versus stage-only cross-attention, but worsened ECE
from 0.024 to 0.070; the group-bootstrap interval included zero. On the
expanded four-family fit, multitask action error was 0.3249 versus 0.3189 for
the matched action-only head, and future-video prediction was worse than the
persistence baseline. These results show that auxiliary objectives can help
one output while failing to improve the main decision; they do not establish a
general gain. See
[`R2_ROBOCASA_STEAM_IN_MICROWAVE_FRESH_SPLIT_20261206.md`](R2_ROBOCASA_STEAM_IN_MICROWAVE_FRESH_SPLIT_20261206.md)
and
[`R2_ROBOCASA_EXPANDED_DATA_QUALITY_AUDIT_20261207.md`](R2_ROBOCASA_EXPANDED_DATA_QUALITY_AUDIT_20261207.md).

For the next admitted dataset, compare the following with the same frozen
feature cache and the same group-disjoint examples:

1. Decision-only readout.
2. One shared temporal latent with separate, task-specific heads and
   predeclared, per-target normalized losses.
3. Cross-attention between task/option queries and that latent only if the
   simpler readout leaves a measured information bottleneck.
4. Fixed ensembling only as a separate resource-costed inference comparison;
   do not ensemble outputs with different label semantics.

Record each head's labeled support and shared-latent gradient cosine, alongside
per-task Accuracy, NLL, Brier, ECE, group-level uncertainty, and primary-task
change. Do not introduce output-to-input feedback until synchronized
action/observation sequences support an actual closed-loop evaluation.

## Reproduction and checks

- Audit script: `scripts/pretrained_reuse/audit_cater_mask_tfrecord.py`.
- CPU tests: `tests/test_audit_cater_mask_tfrecord.py` — 6 passed.
- Ruff on the audit and its tests — passed.
- GPU, model, training, validation, sealed audit, and TEST payloads — not used.
- Legacy worktrees, datasets, runs, and checkpoints — unchanged.

Primary source links: [pinned DeepMind reader](https://github.com/google-deepmind/multi_object_datasets/blob/a32c3bcbb4c75cb7243894d45fb6f226cd906f65/cater_with_masks.py),
[pinned multi-object dataset README](https://github.com/google-deepmind/multi_object_datasets/blob/a32c3bcbb4c75cb7243894d45fb6f226cd906f65/README.md),
and [pinned original CATER README](https://github.com/rohitgirdhar/CATER/blob/13a19643f1a2fb24e931df25abd74353e4f2fdcb/README.md).
