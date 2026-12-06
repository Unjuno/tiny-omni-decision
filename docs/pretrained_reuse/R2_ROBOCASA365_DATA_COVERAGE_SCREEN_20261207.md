# RoboCasa365 data-coverage source screen — 2026-12-07

## Decision

`PROMISING_FOR_DATA_COVERAGE_SCREEN; NOT_ADMITTED_FOR_NEW_FIT`. RoboCasa365
materially expands the potential task and scene coverage beyond the four-family
RoboCasa development corpus already measured in this branch. It is a sensible
data-first source to investigate before another architecture search. It is
still simulated manipulation data, with no audio, and does not by itself
measure the product's general calibrated Decision quality.

Do not acquire a new archive or start another fit from this metadata screen.
The official distribution uses per-task Box archives whose byte sizes were
not available through the unauthenticated metadata checks performed here.
Local C: free space was 2,718,728,192 bytes (~2.53 GiB), only modestly above
the project's 2 GiB reserve; the exact transfer plus extraction footprint is
therefore unknown. The RTX 3080 concurrently had 8,259 MiB allocated and 65%
utilization, with an Orbitune training process present. No GPU work or process
intervention was performed.

## Pinned official inventory

- Upstream: [`robocasa/robocasa` at `8471065f52d088a0070d310c0d6ed599d099089e`](https://github.com/robocasa/robocasa/tree/8471065f52d088a0070d310c0d6ed599d099089e)
- Upstream commit time: `2026-12-03T19:44:04Z`.
- The pinned README states code is MIT and assets/datasets are CC BY 4.0. This
  is the publisher's dataset-level terms statement; asset-specific notices and
  attribution requirements still need to be retained.
- Official overview describes 300 pretraining tasks across 2,500 kitchens:
  65 atomic plus 235 composite human-data tasks, with 100 demonstrations per
  task; MimicGen covers 60 atomic tasks with about 10,000 demonstrations per
  task. The target collection is separately described as 50 tasks across ten
  target scenes, with 500 demonstrations per task. The overview reports 482
  hours human pretraining, 1,615 hours synthetic pretraining, and 193 hours
  target data.
- At the pinned code revision, the public Box-link registry has 410 task
  archive entries: 360 pretraining and 50 target. The code registry contains
  task paths and task horizons. The official dataset documentation describes
  LeRobot metadata, per-episode parquet, multi-view video, and per-episode
  `extras/ep_meta.json` with scene/model metadata.
- Official documentation identifies a kitchen scene by a `(layout, style)`
  pair. The previous RoboCasa archive used by this project exposed these IDs;
  the same fields and uniqueness must be verified in any newly selected 365
  archive before creating a split.

## Why this improves the data plan

The previously measured expanded RoboCasa corpus contains 814 episodes in
four high-level families and 695 raw scene groups. Its action-option screen
found that NavigateKitchen's proposed three-way Y-axis target was neutral for
all 1,698 training rows, and the four-loss readout did not improve the shared
action score. That evidence says the next comparison needs broader, valid
targets and task-by-task label accounting before another loss or fusion
variant is selected. See
[`R2_ROBOCASA_EXPANDED_DATA_QUALITY_AUDIT_20261207.md`](R2_ROBOCASA_EXPANDED_DATA_QUALITY_AUDIT_20261207.md).

RoboCasa365 may provide a materially larger source pool for a carefully
limited, multi-task temporal probe. It does not justify pooling every task or
assuming that heterogeneous heads will specialize. Before a new archive is
admitted, choose a small set of previously unexposed pretraining tasks, then
verify for each task:

1. Exact archive revision, per-task byte size, and extraction footprint.
2. Episode counts, label fields, missingness, class/option support, and
   whether labels describe observed state or privileged simulator state.
3. Scene `(layout, style)` identity availability and a deterministic,
   group-disjoint split across all selected tasks.
4. Overlap with prior training, validation, media, and feature artifacts.
5. A fixed temporal target and valid option semantics before fitting.
6. Frozen feature/checkpoint pin, runtime and storage preflight, plus
   vision-only, state-only, language-only, and joint-input controls where the
   target contract makes those comparisons meaningful.

Any result would remain a narrow simulated temporal Decision result. It would
not establish audio, natural-video, cross-domain, or 95–98% product quality.

## Work performed and limits

This was a read-only metadata audit of the official README, dataset overview,
dataset-use documentation, dataset registry, and public Box-link registry at
the pinned commit. The 410 registry entries were counted; no archive URL was
opened as a media download, no data or label payload was accessed, and no
split was made. A Box shared-item metadata request required authentication,
so archive byte sizes are `UNKNOWN`; a `HEAD` request to the public share page
returned HTTP 404 and is not treated as proof that the archive is unavailable.
No model, cache, checkpoint, run, or existing corpus was changed. No GPU,
training, or paid compute was used.

## Sources

- [Pinned official RoboCasa README and dataset terms](https://github.com/robocasa/robocasa/blob/8471065f52d088a0070d310c0d6ed599d099089e/README.md)
- [Official RoboCasa365 dataset overview](https://robocasa.ai/docs/build/html/datasets/datasets_overview.html)
- [Official RoboCasa LeRobot format and metadata documentation](https://robocasa.ai/docs/build/html/datasets/using_datasets.html)
- [Pinned dataset registry](https://github.com/robocasa/robocasa/blob/8471065f52d088a0070d310c0d6ed599d099089e/robocasa/utils/dataset_registry.py)
- [Pinned public Box archive registry](https://github.com/robocasa/robocasa/blob/8471065f52d088a0070d310c0d6ed599d099089e/robocasa/models/assets/box_links/box_links_ds.json)
