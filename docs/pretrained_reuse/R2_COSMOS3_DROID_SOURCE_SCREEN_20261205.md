# Cosmos3-DROID source screen — 2026-12-05

## Decision

`NOT_ADMITTED_FOR_FIT`. This is a promising multimodal robotics source for a
narrow world-state/action Decision task, but not yet an eligible training
corpus. The pinned conversion has synchronized video, state, and action
features at large scale. Its episode metadata schema does not expose a
collector, scene, building, lab, session, or other group key in any of the six
episode-metadata shards. The unique `episode_id` is not evidence of independent
collection groups. Without group identity, a leakage-resistant train and
validation split cannot be established. The card also describes a 707 GB
conversion, which is not practical for the current local-storage constraint.

The conversion lists success and failure collections, but this source screen
does not establish that those labels are reliable ground truth for a generic
Decision objective. It contains no audio, speech, or drawing task. Do not fit a
model or claim an Omni result from this source.

## Pinned source and terms

- Dataset: [NVIDIA Cosmos3-DROID](https://huggingface.co/datasets/nvidia/Cosmos3-DROID)
- Repository revision: `5c11a20accb11497270a5247a7f1e66ad04c956c`
- Card terms: OpenMDW-1.1; the card says commercial and non-commercial use is
  allowed for covered materials. OpenMDW does not itself clear third-party
  rights. The original DROID project reports CC BY 4.0, so attribution and
  origin notices must be preserved, and the relationship between source and
  converted materials must be reviewed before later use.
- The card reports 71,907 episodes, 22,412,712 frames, 53,138 tasks, and about
  707 GB. It describes three synchronized video streams, state, and actions.
  These are publisher claims, not counts independently reconstructed from all
  video/media payloads.

## Metadata-only inspection

At the pinned revision, the HF tree contains one failure episode-metadata
Parquet shard and five success shards. Their Parquet footers were read by HTTP
byte ranges only; no media, action/state column values, or episode rows were
downloaded. The six footers all report the same 222-field schema and 71,907 total
episode rows as reported below by per-shard row counts. None contains a field
whose name identifies a user, collector, scene, building, site, session, group,
outcome, operator, or success/failure status. The first success shard has
14,904 rows, the other success shards have 11,382, 10,867, 13,118, and 7,368;
the failure shard has 14,268. These sum to 71,907 rows. `episode_id`,
`episode_index`, `length`, and task references are present, but they do not
provide the missing collection-group identity.

The success task table has 53,086 task rows and the failure task table has 52.
Task identity is not a substitute for a scene/collector split: the same task
may occur across independent and non-independent recordings.

## Implication for the proposed architecture

The user's idea of task-specific output losses connected through a shared
latent is technically testable, but it must be evaluated on tasks with valid
labels and grouped held-out collection sources. Existing bounded RoboCasa
experiments already tested action output plus auxiliary future-state and
representation-prediction losses, and a fixed ensemble. They did not establish
a broad benefit: the multi-task action gain was small with worse NLL and an
uncertainty interval including zero; the fixed ensemble did not improve action
error. Those results do not test speech, drawing, or human-action losses.

For a next eligible dataset, the smallest justified comparison is:

1. frozen pretrained representations with one action/choice Decision head;
2. the same inputs, split, seed, and initialization with a shared latent and
   one additional task-specific prediction loss;
3. only if that controlled comparison shows complementary gains, test
   cross-attention or a fixed ensemble.

Keep per-task and per-modality metrics, held-out-group confidence intervals,
input ablations, and input-swap sensitivity. Different losses alone do not
guarantee distinct useful branches; gradient conflict and branch collapse
must be measured. Do not reuse the exposed RoboCasa validation set to select a
new architecture.

## Scope and limits

No download of dataset rows or media, model load, fit, GPU use, sealed-audit
access, or change to legacy worktrees/artifacts occurred. The full raw DROID
source may have richer grouping metadata, but its multi-terabyte source is not
feasible under current local constraints; that possibility remains unverified.
Reconsider only if a pinned, rights-cleared small subset exposes trustworthy
collection-group IDs and fits the local storage budget.
