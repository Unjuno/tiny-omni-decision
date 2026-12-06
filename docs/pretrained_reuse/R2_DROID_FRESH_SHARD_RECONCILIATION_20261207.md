# DROID fresh-shard results reconciliation — 2026-12-07

## Disposition

Do not repeat the DROID shard acquisition, feature extraction, seed, or
validation readouts. An existing read-only worktree already contains a
group-held-out study on nine fresh official train shards, plus earlier
DROID video/sensor and early-outcome probes. The worktree is clean at
`codex/r2-droid-fresh-holdout-20261026`, commit `eba81806`; no files in that
worktree were changed.

These are task-specific development results, not an Omni quality pass. They
show no reliable video benefit over proprioception on the tested next-action
target and do not establish that both inputs are needed. The target is
mechanically well-defined, but severe class imbalance leaves several classes
with only 7–11 validation examples; this does not support precise per-class
quality claims. Keep DROID as completed negative/mixed evidence for this task
family rather than escalating fusion architecture.

## Evidence from the fresh-shard task

The selected-shard manifest specifies nine official DROID train shards,
seed 17, excluding 12 previously used shards: `580, 1635, 1018, 717, 577,
1634, 487, 748, 1768`. They contain 428 episodes before filtering and total
8,567,985,357 bytes. Three episodes were too short for the predeclared early
window, leaving 425 unique recording groups: 275 train and 150 validation,
with no recording or normalized-instruction overlap. The frozen source and
protocol artifacts are in the pre-existing worktree's
`manifests/pretrained_reuse/droid-selected-shards-seed17-20261026.json` and
`docs/pretrained_reuse/R2_DROID_FRESH_NEXT_ACTION_RESULTS_20261026.md`.

The task predicts the dominant signed Cartesian-velocity direction (or stop)
at the sample immediately following eight early observations. It is a
mechanically derived next-action target, not an independently adjudicated
Decision label. Validation is class-imbalanced: `x+` has 58/150 examples and
`x-` and `z+` have seven and eight. The train-prior class baseline is 38.67%
Accuracy.

| Readout, train-only regularization | Validation Accuracy | Macro Accuracy | NLL | Macro NLL |
|---|---:|---:|---:|---:|
| Train-prior baseline | 38.67% | 14.29% | 1.6424 | 2.2542 |
| Video only | 38.67% | 15.51% | 1.6272 | 2.1681 |
| Sensor only | 40.67% | 15.59% | 1.6083 | 2.1950 |
| Video + sensor | 40.00% | 16.19% | 1.6065 | 2.1461 |

The paired recording-group bootstrap for fused minus sensor spans zero for
Accuracy (`[-7.35, +6.00]` percentage points) and NLL (`[-0.0724, +0.0711]`).
The difference is not evidence of a fusion benefit. Weaker regularization
severely overfit video and fusion features; stronger train-only regularization
reduced the gap but left all conditions near the train prior. The readout has
11,543 trainable parameters; VideoPrism is frozen at 114,365,184 parameters.
No encoder was trained and no sealed audit was used.

An earlier DROID video+sensor next-action result on a separate held-out sample
also favored sensor-only: fused Accuracy was 36.5% versus 44.0% sensor-only.
The source-folder success/failure task used a retrospective path label, so it
is weak metadata supervision and should not be counted as independent task
success. These records and limitations are summarized in the
[existing roadmap entry](https://github.com/Unjuno/tiny-omni-decision/blob/docs/pretrained-reuse-roadmap-20261010/ROADMAP.md)
and preserved experiment reports; do not merge or rewrite their artifacts.

## Relationship to the 2026-12-07 debug-subset screen

The separate 100-episode `droid_100` metadata screen found that the small
RLDS episode schema does not directly expose scene/building/collector IDs or
the nullable raw success label. This is a limitation of that debugging subset
schema and does not invalidate the earlier selected-shard task, which joined
episode paths to source metadata and audited recording-level grouping.
Conversely, the earlier action-target results do not certify the debug subset's
labels, source-group split, privacy status, or a new task. The 8.57 GB selected
shards and their feature/readout artifacts are already present in the local
artifact store; current free C: space is only about 2.32 GiB. Do not reacquire
them or fetch the separate 2.19 GB debug bundle.

Two later metadata-only audits further narrow any new-task claim. A 10,000-row
sample from the `droid_raw/1.0.1` prefix counted 1,586 `building + scene_id`
tuples, but the official paper says raw IDs require manual consolidation to
physical scenes; the number of independent scenes is therefore unknown. No
payload was fetched and that sample was not cross-walked to the 1.0.0 exposure.
A separate 520-record stratified sample (20 per lab × path status) found a
frequent “move object into/out of container” task wording with 58 success / 53
failure records across 47 / 39 raw scene groups and 28 / 24 users. These are
sample counts, not independent validation support: raw scene IDs do not equal
verified physical scenes, the sample was deliberately balanced by outcome, and
the status target follows the source success/failure path. Neither audit
admits that task for fitting.

The local metadata-screen artifact hashes were rechecked read-only on
2026-12-07. They identify the exact summary inputs; they do not establish
physical-scene independence or turn the stratified sample into a population
estimate:

| Artifact | SHA-256 |
|---|---|
| `metadata-audit-summary.json` | `0832F3906602DBA3B53A8352ED7FD2C638DB2380813DFE0F6036AEB1E215E446` |
| `task-semantics-shortlist.txt` | `55731791F935213D8D9CBD0BF652C1413D5E43EF36E153E4C6C0C65BFC423794` |
| `aggregated-annotations-030724.json` | `42ED672EE974BFCB15752DC0768DD66A47E01EA3EEBFDB74D8D5E468B37B2B6D` |
| `manifest.json` | `F540F0A86E791D11588670F82E8045B54AE79959A8104AA6781087486F65A5D2` |

The summary records metadata-index inventory SHA-256
`573cd498b74cefb3a07e73878a49abea9230768f52dd9621030e1eb4d5ff1a58` and
sample-record content SHA-256
`30a664430503dc3b3a9e5d6692da2de7faf2f60926c81ffee7ffebf3c785fa45`.
These are provenance checksums for metadata only; no media payload was read.

## Next data decision

The next useful DROID work, if any, must improve the evidence rather than
relabel this negative result as a capacity issue. First establish a different
target with a meaningful decision contract, adequate minority-class support,
publisher-backed physical-scene groups, privacy clearance, and an explicit
reason video should help beyond sensor and instruction priors. If no such
target can be supported without another costly shard acquisition, move to
another rights-cleared source. Do not add cross-attention, gating, LSTM, or
extra branches based on the current results.
