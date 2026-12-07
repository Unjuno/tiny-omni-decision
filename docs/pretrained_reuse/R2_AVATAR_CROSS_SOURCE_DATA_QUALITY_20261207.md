# AVATAR cross-source choice data quality audit — 2026-12-07

## Scope

Read-only CPU audit of the already frozen AVATAR `cross-source-option-choices-02`
inputs and audio/video feature caches. No labels, examples, caches, splits, model
weights, checkpoints, or GPU state were changed. The existing development
validation has already been used for model selection and remains exposed; this
audit is not a new blind evaluation.

## Data-integrity results

| Check | Train | Validation | Result |
|---|---:|---:|---|
| Choice rows | 11,995 | 1,655 | fixed |
| Unique query audio assets | 11,995 | 1,655 | no repeated query asset within split |
| Unique query source groups | 2,268 | 296 | disjoint across splits |
| Unique positive target source groups | 2,214 | 291 | disjoint across splits |
| Target option positions 0/1/2/3 | 2,994/3,068/2,964/2,969 | 414/403/439/399 | near balanced |
| Rows with nonzero audio-window padding | 2,230 (18.59%) | 295 (17.82%) | present in both splits |

Cross-split query audio-asset overlap is zero. Cross-split query source-group
and positive-target source-group overlaps are zero. Every row has four distinct
candidate categories and four distinct candidate source groups; no candidate
uses the query audio's source group. Every validation target category occurs in
train, but validation has only 62 target categories, versus 80 in the source
label space. Validation support is as low as 3 and 4 examples for two
categories (`Double bass`, `Nose blowing`).

Feature-cache coverage is exact for the referenced assets: the audio cache has
13,650 keys, matching all 13,650 query assets; the video cache has 13,129 keys,
matching all candidate assets. Neither cache has missing or unexpected keys.
All feature values are finite. Cache SHA-256 values are the frozen hashes
`5736e2c7e094a93aea81fa13f517799292e790197dda6f6282140e3882636a58` (audio)
and `6ab47dcc0f9c8fe691425fa45a6f1394c8520677829a419c51b93a45da068b6e`
(video).

## Data limitations that affect interpretation

- This is a constructed four-choice **cross-source sound-category match** task.
  It is not open-ended audio/video understanding or calibrated decisions over
  arbitrary user-supplied choices.
- The 38 validation queries without an eligible cross-source positive were
  excluded by the frozen corpus builder. No replacement or relabeling was done.
- Validation target-category support is sparse and incomplete (62 of 80 source
  categories; two categories have fewer than five rows). Aggregate accuracy can
  conceal category-specific failures.
- The 1,655 validation queries come from 296 source groups; five largest groups
  contribute 129 rows (7.8%). The video candidate pool has 13,129 assets, but
  11,555 assets recur across rows and the most reused candidate appears 66
  times. Query-group bootstrap intervals do not fully capture dependence caused
  by reused candidate assets.
- Audio windows crossing clip boundaries are zero-padded in roughly 18% of
  rows. This is documented, but its effect has not been isolated.
- The prior validation readout reached 89.79% joint accuracy, but video-only
  was 31.18%, and the audio-category oracle used category labels unavailable to
  a deployable model. Those results support only this narrow task and do not
  establish independent audio-only or general multimodal quality.

## Decision for the next data stage

Keep this AVATAR corpus as a reproducible diagnostic, not as the quality anchor
for a general-purpose Decision model. Before using it to justify architecture
growth, add a predeclared, group-disjoint evaluation with (1) balanced coverage
over categories, (2) hard distractors chosen by acoustic/semantic similarity,
not only unrelated categories, (3) candidate-asset-aware uncertainty
estimation, and (4) an independently sourced task where the correct decision
requires both modalities. Any new data source must first pass pinned revision,
license, annotation, identity/split, and feasible-storage checks. No source
should be admitted just to increase row count.

## Provenance

The frozen input and feature-cache digests are recorded in
[`R2_AVATAR_CROSS_SOURCE_READOUT_20261102.md`](R2_AVATAR_CROSS_SOURCE_READOUT_20261102.md).
Local files inspected:
`C:\CodexArtifacts\pretrained-reuse-r2\avatar-av-decision-20261102-attempt-01\cross-source-option-choices-02\`.
The corpus `report.json` is an audit receipt, not a substitute for the source
annotations or a claim that the labels are independently verified.
