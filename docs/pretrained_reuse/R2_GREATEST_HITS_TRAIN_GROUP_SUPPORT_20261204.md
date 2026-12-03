# Greatest Hits TRAIN class support by parent video (2026-12-04)

## Scope and method

This is a TRAIN-only accounting pass over the frozen
`greatest-hits-development-tasks-01/train.jsonl`. The file SHA-256 is
`aa1a1e19d555be19455f422396b9f1fc0ec240208354359148b15659eff0cada`; its
source task-build receipt SHA-256 is
`7ef21536a84904df946f96cd774df9694b99027b1f36d6c8221b8b164fe7a831`. The
task builder records source commit
`09f2f6b6785a31973dde9619d5a8ed5600b73d5f`, annotation hash
`24e8df777bee34102591e7b15901b931034ee2df3b549d632fb5b7094322e3dd`, and
partition hash
`6c9ac8eb8e12bd5dc0af77c8d162a40c753d5a215d07eb85dc3a69c3973d9f98`.

Every parsed row was asserted to have `split=train`. Rows were grouped by task,
target class, and source `parent` video ID. `Top-5 parent share` is the fraction
of that class's rows contributed by its five most represented parent videos.
This is support/concentration accounting, not a model score or an independence
estimate. Actor and site identity across dates remain unknown. No validation,
test, quarantine, or sealed-audit labels were read; no model or GPU was used.

## Observed training support

### Material (7,928 labeled rows; 307 parent videos; 21 date groups)

| Label | Rows | Parent videos | Date groups | Top-5 parent share |
|---|---:|---:|---:|---:|
| carpet | 105 | 12 | 5 | 56.2% |
| ceramic | 213 | 19 | 7 | 41.3% |
| cloth | 925 | 58 | 13 | 18.9% |
| dirt | 58 | 7 | 6 | 94.8% |
| drywall | 381 | 36 | 13 | 34.1% |
| glass | 171 | 14 | 7 | 62.6% |
| grass | 89 | 4 | 1 | 100.0% |
| gravel | 49 | 3 | 3 | 100.0% |
| leaf | 160 | 13 | 6 | 61.2% |
| metal | 1,734 | 109 | 16 | 11.9% |
| paper | 734 | 45 | 11 | 26.0% |
| plastic | 933 | 80 | 12 | 17.0% |
| plastic-bag | 157 | 14 | 6 | 66.2% |
| rock | 592 | 40 | 14 | 29.2% |
| tile | 87 | 9 | 3 | 71.3% |
| water | 109 | 2 | 1 | 100.0% |
| wood | 1,431 | 97 | 18 | 11.7% |

### Action (7,946 labeled rows; 308 parent videos; 21 date groups)

| Label | Rows | Parent videos | Date groups | Top-5 parent share |
|---|---:|---:|---:|---:|
| hit | 5,389 | 307 | 21 | 5.0% |
| scratch | 2,557 | 293 | 21 | 6.5% |

### Reaction (7,833 labeled rows; 308 parent videos; 21 date groups)

| Label | Rows | Parent videos | Date groups | Top-5 parent share |
|---|---:|---:|---:|---:|
| deform | 821 | 110 | 19 | 17.1% |
| rigid-motion | 853 | 189 | 20 | 12.8% |
| scatter | 272 | 57 | 19 | 43.8% |
| splash | 112 | 8 | 3 | 97.3% |
| static | 5,775 | 289 | 21 | 5.2% |

The exact aggregate is in the
[machine-readable receipt](../../manifests/pretrained_reuse/greatest-hits-train-group-support-20261204.json).

## Data implications

- The row count materially overstates support for several material labels:
  water has 109 rows but only two parent videos, grass 89 rows/four parents,
  gravel 49 rows/three parents, and splash 112 rows/eight parents.
- The two material and one reaction classes with the strongest concentration
  also span few date groups. A random row split would make the support look
  larger while leaking repeated events from the same source video.
- Action has substantially broader parent-video support in this TRAIN corpus,
  but that does not establish independent actors/sites, label correctness, or
  validation quality. It may be a better scoped data-quality diagnostic than
  rare material/reaction labels; it is not admitted as a product benchmark.
- The six-reviewer, 21-event packet is a fixed small sample of complete-label
  events. It cannot validate rare-class support or represent the all/partial
  missing-label strata. Its answers are still pending.

Keep all examples and labels. Do not rebalance or oversample rare groups to
create the appearance of evidence. Before any fitting or task-selection claim,
complete the blinded TRAIN review and preserve parent/date grouping; keep the
existing development validation and official test out of this accounting pass.

## Reproducibility

Input root was read-only. The aggregation used the Python 3.11 standard library
and the exact algorithm described above; the full per-class counts and hashes
are recorded in the receipt. No source files, media, model artifacts, runs, or
legacy worktrees were modified.
