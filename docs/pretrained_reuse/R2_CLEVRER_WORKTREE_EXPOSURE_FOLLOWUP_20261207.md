# CLEVRER R2 selected-worktree exposure follow-up — 2026-12-07

## Result

A corrected metadata-only scan of nine selected local R2 worktrees found 256
unique CLEVRER TRAIN scene IDs. All 256 exactly match the CLEVRER scene IDs in
the pinned native common training corpus (`train.jsonl`, SHA-256
`d279ca44c6ff8e619529805be21675a8b4088fdcc476c7bb04649abdb5e60ebb`). The
scan found zero IDs beyond the corrected artifact inventory. This is evidence
that these selected worktrees contain no additional recognized train scene
identities; it is not proof that the remaining official IDs are unused.

| Measure | Result |
|---|---:|
| Selected worktrees | 9 |
| Safe metadata files | 10,051 |
| Bytes read | 343,094,887 |
| JSONL rows parsed | 702 |
| Malformed JSONL lines | 0 |
| Unique TRAIN scene IDs | 256 |
| New IDs vs corrected artifact scan | 0 |
| Native-corpus scene-ID intersection | 256 |
| Optimizer updates / GPU use | 0 / No |

## Scope and integrity correction

The scanner excludes `test(s)`, `sealed`, `audit(s)`, `holdout(s)`, `heldout`,
`eval(s)`, `evaluation(s)`, `blind`, and `testdata` path components, as well as
virtual-environment and package directories. It did not open media, weights,
metrics, protected split files, or sealed audit data.

The first worktree attempt is preserved but invalidated because it scanned
`tests/fixtures`. Its small fixture metadata is not used as evidence. The earlier
artifact attempt-03 is also invalidated for missing `tests/` and environment
package exclusions; it is superseded by corrected attempt-04. These scans did not
read benchmark scores or protected evaluation labels.

Corrected scan receipt: `C:\CodexArtifacts\pretrained-reuse-r2\clevrer-r2-worktree-exposure-inventory-20261207-attempt-03\summary.json`; SHA-256 `640df53983194b2364bf17fb72a553649ccb51fb29aa1d02a858b26763b4b14b`.
The receipt records each selected worktree revision and dirty status. Reproduction
script SHA-256: `ed9df28fc199a1d0a0330f90e06fa5adff269a80879b405ef298af19587a14f2`.
See the [machine-readable manifest](../../manifests/pretrained_reuse/clevrer-r2-worktree-exposure-inventory-20261207.json).

## Limits

Only nine selected worktrees were scanned, not all 242 registered worktrees or
all external artifact/source history. The artifact-tree complement of 2,837
scene IDs remains an upper bound only. This is not a fresh data pool, and
CLEVRER remains closed to new fitting pending broader exposure reconciliation
and a defensible group-disjoint split. No GPU or model was used.
