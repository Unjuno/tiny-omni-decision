# DROID semantic-repair release recheck — 2026-12-06

## Decision

`NOT_ADMITTED_FOR_PATH_A; SOURCE_BACKED_100_EPISODE_REPAIR_IS_NOT_A_DATASET`.

This is a read-only recheck of a pinned third-party audit of the LeRobot DROID
1.0.1 conversion. It adds a useful source-backed repair lead, but not enough
validated, group-independent examples to admit a model fit. No DROID data,
media, model, feature cache, or held-out evaluation was downloaded or opened.

## Pinned evidence

- Audited LeRobot data revision: `0eabc778f959c54b8c5aa3626cc1128d2d2e54d4`.
- Audit repository release: [`droid-semantic-repair` v0.1.0](https://github.com/sawhney17/droid-semantic-repair/releases/tag/v0.1.0), annotated tag object `6203117acfe46aac13bd555f3547da52a01f0575`, target commit `c4fdea959cbde17e4415056ce63dfae53687ac19`.
- The audit reports 27,630,375 referenced frame rows across 95,658 episodes. At the pinned LeRobot revision, `task_category` equals `building` on all rows, and `date` equals `collector_id` on all rows; no `date` value matches the documented date shape.
- In the same audit, success labels agree with terminal rewards and frame/timestamp continuity passes. This is evidence about those checks only; it does not certify all DROID targets or episode independence.
- The immutable release reports 36,298 unique annotation-plus-collector matches and 28,167 one-to-one raw-manifest paths. A fixed 200-object attempt had 133 available metadata objects and 67 missing; all 133 available objects passed the source identity checks. A 100-episode sidecar was emitted. There were 105 nonunique source-object groups spanning 212 episode links, which were quarantined.
- The release itself states that it measures no downstream policy-quality effect. Its linked episode indices and source provenance are not claimed to be anonymous or PII-free.

The upstream [DROID dataset documentation](https://github.com/droid-dataset/droid/blob/main/docs/the-droid-dataset.md)
describes per-episode raw metadata and RLDS camera, state, language-instruction,
and action fields. A 100-row sidecar does not repair or certify the full release.
The project has not independently reproduced the third-party audit against
the full dataset in this work.

## Data decision and model implication

Keep DROID as a narrow *temporal robot-observation/action* lead. It may later
support action prediction or future-state prediction from aligned video, state,
and instruction streams. It has no audio and does not by itself evaluate the
four-modality supplied-option Decision objective. Collector-recorded success
is not an independently adjudicated task-quality label.

Do not fit on the 100 repaired episodes, treat 95,658 trajectories as 95,658
independent task groups, or use the corrupted `date` / `task_category` fields
for grouping. Before any fit, require a current complete source index, define
the real group unit (collector, scene, building, or task) from source-backed
metadata, reconcile split and model pretraining exposure, and measure per-task
and per-class support. If an auxiliary prediction branch is later tested, use
the same source-grouped sequences and compare its effect against a
decision-only baseline; task count alone does not establish useful shared
representations.

This recheck does not relax the 200-independent-group screening threshold or
promote DROID. It only narrows the next data question: whether a complete,
current, source-verifiable episode/group index exists beyond the pinned
100-episode repair slice. Do not acquire multi-terabyte media to answer that
metadata question.

## Reproduction and limits

Evidence was read from the immutable GitHub release at commit
`c4fdea959cbde17e4415056ce63dfae53687ac19`; the tag object is unsigned. The
machine-readable repository responses and `artifacts/SHA256SUMS` are recorded
in `manifests/pretrained_reuse/droid-semantic-repair-release-recheck-20261206.json`.
No local copy of DROID or the repair sidecar was created. No GPU, training,
evaluation, or sealed-audit data was used.
