# CATER-with-masks temporal data audit — 2026-12-09

## Decision

The initial sample-only decision below is superseded by the complete TRAIN
follow-up later in this report. The initial same-index mask/position comparison was wrong and is corrected
below. CATER passes the full TRAIN mask-to-position validity gate under the
documented background/object offset. The tested binary motion-window target
was later rejected because its positive rate varies sharply with temporal
position; see the [label support audit](R2_CATER_MOTION_LABEL_SUPPORT_20261209.md).
No fit has started, and this does not admit CATER for product-quality claims.

`FULL_TRAIN_ALIGNMENT_PASS; TESTED_BINARY_MOTION_TASK_REJECTED; NO_FIT`.
The initial sample-only data decision is retained below as history and was
superseded after the full TRAIN scan and corrected channel alignment. No model
fitting or GPU work has started.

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
  Its README states Apache-2.0 for CATER. The pinned DeepMind README includes
  CATER with masks among the datasets it provides. Payload coverage appears to
  follow that grant, but this is an evidence-based inference rather than a
  separate payload-specific license record.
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
| Visible entity/frame mask slots (old same-index comparison; withdrawn) | 328,836 |
| Visible mask slots reported with non-finite XYZ (old same-index comparison; withdrawn) | 38,829 |
| Duplicate initial-state signatures within sampled shards | 0 |

The original calculation incorrectly treated mask channel 0 as an object and
compared mask and position slots with the same index. The visual/data-schema
review below establishes the foreground/object offset; the withdrawn counts
above must not be used as evidence of noisy labels.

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
- CPU tests: `tests/test_audit_cater_mask_tfrecord.py` — 10 passed after the
  follow-up; full suite — 3,319 passed, 11 skipped.
- Ruff on the audit and its tests — passed.
- GPU, model, training, validation, sealed audit, and TEST payloads — not used.
- Legacy worktrees, datasets, runs, and checkpoints — unchanged.

Primary source links: [pinned DeepMind reader](https://github.com/google-deepmind/multi_object_datasets/blob/a32c3bcbb4c75cb7243894d45fb6f226cd906f65/cater_with_masks.py),
[pinned multi-object dataset README](https://github.com/google-deepmind/multi_object_datasets/blob/a32c3bcbb4c75cb7243894d45fb6f226cd906f65/README.md),
the [SIMONe supplementary description of CATER masks](https://proceedings.neurips.cc/paper_files/paper/2021/file/a860a7886d7c7e2a8d3eaac96f76dc0d-Supplemental.pdf),
and [pinned original CATER README](https://github.com/rohitgirdhar/CATER/blob/13a19643f1a2fb24e931df25abd74353e4f2fdcb/README.md).

## Follow-up: complete TRAIN integrity scan and target-quality recheck

The three-shard sample above was extended on 2026-12-09 with all 100 pinned
TRAIN shards. This supersedes the earlier sample-only counts, but does not
turn the derived 10% holdout into a blind audit: every TRAIN example was read
for structural and mask/position consistency. No task labels, model loss,
validation or TEST payload, GPU, or raw shard file was used.

- Source: the same pinned DeepMind mirror and immutable inventory above.
- Streamed 8,823,864,571 compressed bytes; all 100 object generations, lengths,
  GCS MD5 values, and zlib streams passed. TFRecord per-frame CRC was disabled
  for throughput, so the record CRC itself is not asserted as verified.
- Parsed 39,364 TRAIN examples. The SHA256 of each complete rendered video and
  the first RGB+mask state were unique in this corpus. A deterministic seed-17
  80/10/10 grouping yielded 31,446 train, 4,004 validation, and 3,914
  `reserved_train_holdout` rows. Cross-fold exact video and initial-state hash
  overlap is zero. These content hashes do not establish canonical physical
  scene identity or cross-corpus independence. The reserved partition is not
  sealed because the full TRAIN source was scanned.
- Ordered sample-ID hashes: train
  `6f1ae6e3896d27be27fe1fd57da70d68b49add0773dc584bdba1ec8cd2d5ffdd`,
  validation
  `8736a73103e7472cc79a5aaaa4701f6374985c48ed83d332bb017e58d939532c`,
  reserved
  `5004d6edacd1763633768814e01bcb30dee71b94474f84661323083f5b3a9f81`.
- With channel 0 excluded as background and foreground mask channel `m`
  aligned to object-position row `m-1`, all 9,584,229 visible object/frame
  masks have finite XYZ (0 mismatches, across 39,364 videos). Another 3,237,234
  mapped object/frame position rows are non-finite but have no visible mask;
  do not impute those rows as observed trajectories. Position row 10 is unused
  padding. The old 11.72% mismatch claim is withdrawn.
- A checksum-verified first TRAIN example was visualized in memory-derived form.
  Channel 0 is white for the background and dark at foreground objects; channels
  1–10 contain individual foreground masks. This agrees with the official
  multi-object mask description and explains the one-slot offset. The data
  are uint8 antialiased masks, not binary flags. Foreground mask overlap is
  retained as a property of independently rasterized object masks; do not
  force them into a mutually exclusive semantic map.
- Camera matrices are finite and temporally changing in all 399 records of
  sample shard 0; total unique per-frame poses were 12,369 across those clips.
  This supports a camera-state prediction target for a narrow diagnostic, but
  does not establish a useful Decision label or generalization.

The original CATER README explicitly states “CATER is Apache 2.0 licensed”; the pinned DeepMind README includes CATER-with-masks among its datasets, and the SIMONe supplement describes those augmented masks as ground-truth object masks on the original CATER settings. I assess the source as apparently Apache-2.0 with attribution/license retention. Coverage of the exact mirrored payload is still an evidence-based inference, not a separate payload-specific license record.

Full audit outputs remain outside Git:

- normalized receipt: `C:/CodexArtifacts/pretrained-reuse-r2-local/cater-with-masks-gcs-audit-20261209-attempt-04/train-only-audit.json`, SHA-256
  `d2096e80a576953e96456c14b7f3465d9a89a16561b8d4d58fc7ee245a202726`;
- preserved original raw receipt: `.../train-only-audit-raw-v1.json`, SHA-256
  `6389387a9708b733ea323efe3cc5e3db49245e297899a5a1a74141f5b3fe2445`;
- current sample camera receipt: `C:/CodexArtifacts/pretrained-reuse-r2-local/cater-with-masks-gcs-audit-20261209-attempt-07/camera-shard0.json`, SHA-256
  `5189a815a908a28c626aa67139a0ccB738ccbab3e5629f0c6d3e0a769ef35591`.

**Updated data decision:** CATER has a documented Apache-2.0 source grant,
39,364 content-unique synthetic videos, group-disjoint train/validation hashes,
and complete foreground mask-to-position validity after applying the correct
background offset. It is admitted only as a candidate for a narrow synthetic
video temporal Decision preflight. Before fitting, still verify overlap against
existing project media and freeze an objective derived-label/task contract.
No learned score from this data can establish real-world video, audio, text,
image, or broad Omni Decision quality.

## Correction: foreground channels are offset from position rows

A verified TRAIN example montage showed that mask channel 0 is the background
(white across the floor/background, dark over objects), while channels 1–10
are foreground-object masks. The official loader declares 11 mask channels and
11 position rows, but the position rows encode up to ten objects plus an unused
padding row. The correct relation is foreground mask channel `m` -> position
row `m-1`; row 10 is padding. This matches the source's `mask for all objects`
semantics and the CATER-with-masks supplement, which describes ground-truth
object masks with the original CATER settings.

A three-offset check over all 399 records in pinned TRAIN shard 0 found:

| Alignment rule | Visible foreground slots | With finite mapped XYZ | Fraction |
|---|---:|---:|---:|
| Correct: mask channel `m` -> position row `m-1` | 95,097 | 95,097 | 100.00% |
| Incorrect: same slot number | 95,097 | 82,079 | 86.31% |
| Incorrect: position row `m+1` | 95,097 | 69,069 | 72.63% |

The entire 100-shard TRAIN scan was then rerun with background excluded and the
correct mapping. It parsed the same 39,364 records and the split ID hashes were
unchanged. Across all records, 9,584,229 visible foreground mask/frame slots
map to finite XYZ; visible/non-finite mismatches are **zero**. The 3,237,234
non-finite mapped position/frame rows have empty foreground masks. The earlier
sample's 38,829 and full-scan 1,274,729 “visible mask with non-finite XYZ”
counts were produced by the wrong same-index comparison and are withdrawn.

The diagnostic mask montage is derived from one checksum-verified TRAIN record
and lives outside Git at
`C:/CodexArtifacts/pretrained-reuse-r2-local/cater-with-masks-gcs-audit-20261209-attempt-08/first-train-example-mask-channels.png`
(SHA-256 `768470fba4169b71521da0023d25cac5d11df0135fccfdded780b99373350fe6`).
The 399-video offset receipt is at
`.../cater-with-masks-gcs-audit-20261209-attempt-09/mask-position-offset-diagnostic.json`
(SHA-256 `1d234824081dded2750492548d65f9ef5d3d9adb9e10aefa57d47a91adfc0afa`).
Corrected full TRAIN receipt:
`C:/CodexArtifacts/pretrained-reuse-r2-local/cater-with-masks-gcs-audit-20261209-attempt-10/full-train-audit.json`
(SHA-256 `d34a0850f2d785ce44931c08461cf3ccb080ca700f84fa1164b4ad99e0afd047`),
produced with audit code SHA-256
`b1a5c7c9edbeb7aacc5fd725a1d8063d25f24846bcebbbe4e3145209394c5a4a`.
No raw shard was persisted; official validation/TEST and any sealed audit remain
unopened.
