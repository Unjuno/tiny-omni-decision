# DINOv2-small pretraining overlap recheck for Snapshot Serengeti — 2026-12-06

## Decision

**Checkpoint rights and runtime remain passed; exact Snapshot Serengeti
pretraining non-overlap is UNKNOWN.** DINOv2-small may be used for exploratory
frozen-feature work with that limitation recorded, but its metrics cannot be
presented as evidence from an encoder known to be independent of Snapshot
Serengeti. Do not claim a blind or uncontaminated test from the public
publisher validation split, which prior audits already exposed.

The exact model remains `facebook/dinov2-small@ed25f3a31f01632728cabb09d1542f84ab7b0056`,
22,056,576 parameters, weight SHA-256
`ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1`. The pinned
model card declares Apache-2.0; the local strict-load/CPU forward audit is
preserved in `R1_DINOV2_SMALL_20261012.md` and its adjacent JSON.

## Data provenance evidence

The official DINOv2 model card identifies LVD-142M as training data. The
DINOv2 paper describes retrieving images near curated datasets from a large
uncurated collection built from publicly crawled web pages. Its curated seeds
include ImageNet-22k, ImageNet-1k train, Google Landmarks, and fine-grained
datasets. The paper reports self-deduplication of the uncurated collection
and removal of near-duplicates against test/validation splits of benchmarks
used in that work. That is not a documented overlap check for Snapshot
Serengeti. The paper and model card do not publish a complete file-level
LVD-142M manifest that can be joined against Snapshot media paths or pixels.

Snapshot Serengeti LILA images are publicly hosted and use a different source
crosswalk. The current local sample verifies path and bytes for 44 images, but
it cannot establish whether the same pixels or close derivatives entered
LVD-142M through web crawling. The contact sheet also shows in-image camera/time
stamps, which may permit shortcut features unrelated to animal appearance.
These are risks to measure or disclose, not proof that pretraining overlap or
shortcut learning occurred.

## Gate and next use

- Checkpoint identifier, exact revision, weight hash, declared license, and
  local runtime are already pinned and passed by the previous audit.
- LVD-142M exact overlap with Snapshot is uncheckable from published data
  inventories available here; mark `UNKNOWN`, not `zero`.
- Dataset crosswalk and sampled media availability pass narrowly; per-frame
  labels, broad media quality, and source-specific downstream obligations are
  not fully validated.
- If the team proceeds with a site-held-out event-level Path A probe, report it
  as exploratory development using an encoder with unknown source overlap.
  Exclude image overlays where feasible, keep every event/site in one fold,
  and do not use the already-exposed official validation as an untouched audit.
- A clean 95–98% claim requires a task-specific, independently sourced
  held-out cohort with a defensible no-overlap basis, or a checkpoint whose
  pretraining data can be audited against those assets.

No model was downloaded or run for this recheck. No data, checkpoint, or GPU
artifact was modified.

## Official primary sources

- [Pinned DINOv2-small model card](https://huggingface.co/facebook/dinov2-small/blob/ed25f3a31f01632728cabb09d1542f84ab7b0056/README.md)
- [DINOv2 paper](https://arxiv.org/abs/2304.07193), especially the LVD-142M data construction section
- [Official DINOv2 repository model card](https://github.com/facebookresearch/dinov2/blob/main/MODEL_CARD.md)
