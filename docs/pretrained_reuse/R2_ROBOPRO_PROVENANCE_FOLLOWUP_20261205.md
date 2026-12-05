# RoboPRO provenance follow-up — 2026-12-05

## Decision

`NOT_ADMITTED_FOR_FIT_OR_QUALITY_SELECTION`. This follow-up preserves the
prior Hoshipu source screen and records a newly verified discrepancy between
the official RoboPRO benchmark materials and the separately hosted
`Hoshipu/RoboPro` repository. No claim is made that these repositories contain
the same underlying episodes.

## Pinned metadata findings

At `RoboPRO/RoboPRO_data` revision
`d91d1ea679316bd498b6f144f810186a03a3c5aa`, the Hugging Face API reports
11,999 repository files and 228,343,358 bytes of repository storage. The exact
file inventory is 11,997 Parquet files, one README, and one `.gitattributes`;
the Parquet episode IDs are contiguous from 0 through 11,996. There are no
MP4 files, no `meta/` files, no task/prompt mapping files, and no split
metadata in this pinned revision. The README SHA-256 is
`5daded7c1d2701ffa977550a7fcf45a09da1e040392f6f287740e02b97ce9e22`.
The card declares CC BY 4.0, but that declaration does not establish rights
for a different uploader's copy or resolve provenance.

The separate `Hoshipu/RoboPro` revision
`90ec789bf4018eb9c0f75da9f69aab5c185f0fd0` has 64,007 files and reports
43,545,131,315 bytes: 16,000 Parquet episodes, 48,000 MP4 camera streams,
three JSONL files, two JSON files, README, and `.gitattributes`. Its README
SHA-256 is `4839860a9f4a1c074a0127303f29f22783047982937c8c3eb719e432610b8d54`.
That README describes physical Aloha-Agilex teleoperation recordings. Its
metadata and split limitations remain as recorded in
[`R2_ROBOPRO_SOURCE_SCREEN_20261205.md`](R2_ROBOPRO_SOURCE_SCREEN_20261205.md).

The official project page describes 80 tasks, four furnished scenes, and
16,000 demonstrations. The official code README identifies the benchmark
runtime as SAPIEN + CuRobo based on RoboTwin 2.0. Those official materials do
not reconcile the separate Hoshipu card's physical-recording claim with the
official simulation-based benchmark description. The official published
baseline results are public; they are not a blind evaluation set.

## Data-quality and rights disposition

The official Hugging Face release, as pinned, is not a video/multimodal corpus
and lacks the task metadata needed to turn its state/action Parquet files into
a verified decision dataset. The Hoshipu release has synchronized modalities
but its physical-versus-simulation provenance, task mapping, collection-group
independence, and uploader authority remain unresolved. Neither source has a
usable independent validation split established by this audit. We therefore
do not infer source equivalence, make a split from episode indices, or fit a
model on either copy.

Reconsider only after the publisher establishes which underlying data the
Hoshipu copy contains, supplies auditable task and collection-group identities,
clarifies the exact license scope, and provides a defensible train/validation
partition. Otherwise choose a different source whose provenance, labels, and
grouped split can be verified before training.

## Method and limits

Read-only metadata audit at pinned revisions: Hugging Face repository API
inventories, README bytes, and the public official project/code descriptions.
No Parquet row values, video frames, action/state values, public benchmark
labels, sealed audit, model, feature cache, or GPU was accessed. No data was
downloaded; no fit, split construction, or artifact modification occurred.
The inventory describes what each repository publishes at its pinned
revision; it does not prove the two repositories share or do not share source
recordings.

## Sources

- [Official RoboPRO project page](https://robopro-bench.github.io/RoboPRO/)
- [Official RoboPRO code at pinned commit `b3cd13ae80e87328dbc9bb454f95d8e8a1d6561c`](https://github.com/robopro-bench/RoboPRO/tree/b3cd13ae80e87328dbc9bb454f95d8e8a1d6561c)
- [Official RoboPRO dataset at pinned revision](https://huggingface.co/datasets/RoboPRO/RoboPRO_data/tree/d91d1ea679316bd498b6f144f810186a03a3c5aa)
- [Separate Hoshipu copy at pinned revision](https://huggingface.co/datasets/Hoshipu/RoboPro/tree/90ec789bf4018eb9c0f75da9f69aab5c185f0fd0)
