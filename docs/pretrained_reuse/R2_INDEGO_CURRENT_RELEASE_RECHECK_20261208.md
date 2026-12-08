# IndEgo current-release metadata recheck — 2026-12-08

## Result

`STILL_NOT_ADMITTED_FOR_FIT`. This read-only check confirms that the public
repository has not advanced beyond the revision used in the earlier source
screen, and the publisher's restructuring warning remains. The public dataset
viewer also currently reports a schema-casting failure while attempting to
render its split. This is a release-readiness signal, not an independent
inspection or rejection of the underlying labels.

## Pinned current state

- Hub API `FraunhoferIPK/IndEgo` current revision:
  `c822468b5e0c9c42ebbf2939d3be936c2b203704`, identical to the earlier audit.
- Hub metadata declares the repository public, ungated, and `cc-by-4.0`.
- Current README SHA-256:
  `d48ff031570fbcb58eb944a7d885fc3c7ced55e01c676c20f2998b2a6d76232c`
  (6,763 UTF-8 bytes).
- The README still says the paths/folders are being reorganized and retains
  its 14 March 2026 ETA. The repository page still reports 18.9 TB.
- The dataset viewer currently fails while trying to render its listed split:
  `ArrowInvalid: Float value 99.999931 was truncated converting to int64`.
  No rows, labels, annotation files, or media were inspected or used. The error
  value is recorded only to identify the visible schema issue; it is not a
  target or quality observation.
- The prior pinned path-list receipt remains the applicable metadata inventory:
  22,890 paths, SHA-256
  `4b180a1ab8ea78d4921540e459f9315c50b7d14309a2137d9fadc2491cbc393f`.
  This recheck did not refetch or recalculate the path inventory because the
  current revision hash is unchanged.

## Decision for the multi-output proposal

IndEgo remains the strongest identified source lead for synchronized video,
audio/narration, gaze, hand pose, motion, and separate task outputs. It still
cannot enter fitting: exact per-file sizes and a bounded subset are unknown;
the release structure remains under reorganization; participant identity in
the mistake subset is only filename-derived; and aligned output coverage and
mistake-label reliability remain unknown. Do not add output heads or tune
losses on this source yet.

Reconsider only after the publisher clears the reorganization notice and a
metadata-only audit establishes current paths, exact candidate file sizes,
participant/source identities, synchronized per-target coverage, and a
group-first train/validation split. Keep any published benchmark split sealed.

## Scope and machine state

This check read public Hub API metadata, the pinned README, and the public
repository page only. It did not download dataset payloads or annotations,
open model weights, inspect evaluation labels, train/evaluate a model, use the
GPU, or modify existing data/artifacts.

## Sources

- [Current dataset card](https://huggingface.co/datasets/FraunhoferIPK/IndEgo)
- [Current repository tree](https://huggingface.co/datasets/FraunhoferIPK/IndEgo/tree/main)
- [Pinned NeurIPS paper](https://papers.nips.cc/paper_files/paper/2025/file/8e5dc5969a6174fcaaececd890c7f59b-Paper-Datasets_and_Benchmarks_Track.pdf)
