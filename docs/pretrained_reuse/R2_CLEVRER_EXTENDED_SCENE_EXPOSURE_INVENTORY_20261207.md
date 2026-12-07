# CLEVRER extended safe-metadata scene exposure inventory — 2026-12-07

## Decision

The corrected scan finds no CLEVRER TRAIN scene IDs beyond the 2026-11-04
receipt. This does not prove that the remaining `2,837` IDs are unused. Do not
treat them as a fresh training, validation, or sealed-audit pool.

## Scope and method

- Source identity reference: `MIT-IBM/CLEVRER@98b842082ba4f7c18b6b9e3f39145871782a65ef`.
- Scanned JSONL/JSON/CSV/TSV/TXT metadata under CLEVRER-named top-level
  directories in `C:\CodexArtifacts\pretrained-reuse-r2`. Validation paths
  were retained as prior exposure. Inventory receipt directories were excluded.
- Excluded path tokens `test(s)`, `sealed`, `audit(s)`, `holdout(s)`,
  `heldout`, `eval(s)`, `evaluation(s)`, `blind`, `testdata`, and environment or
  package paths; pruned `.git`, virtual environments, `site-packages`,
  `node_modules`, and `__pycache__`. No media payload or metric values were read.
- Parsed JSONL only for scene identity. Baseline summary SHA-256:
  `13434a06917f52a3d118e8d84c1cc7d627d51ded6362fcbc0d4a35382d35d575`.
- Reproduction script SHA-256: `475a432874fc3251220866a51287b79e26c11f310b0dd6cdd8686a167ca25f91`.
- Corrected external receipt: `C:\CodexArtifacts\pretrained-reuse-r2\clevrer-train-exposure-inventory-20261207-attempt-04\summary.json`; SHA-256 `2326178df15ac42e48d8e5f81cfaf173bdef03e3a7982bcfca16a3da16e359f8`; metadata inventory SHA-256 `5134e44b3c183b9e147a0a2824805e8bfcbe80230d8708b1fc434a4d4cf97f89`.

## Result

| Measure | Result |
|---|---:|
| Safe metadata files inventoried | 1,449 |
| Bytes read | 564,127,424 |
| Parsed JSONL rows | 230,944 |
| Malformed JSONL lines | 0 |
| Unique recognized TRAIN scene IDs | 7,163 |
| New IDs versus 2026-11-04 inventory | 0 |
| Baseline IDs missing | 0 |
| Remaining official TRAIN IDs, upper bound only | 2,837 |

## Invalidated scans

The earlier attempt-01 and attempt-02 receipts remain preserved but were already
superseded for self-inclusion/receipt-directory issues. Attempt-03 is also
preserved but invalidated: its path filter missed `tests/` and environment
package test files. Those files were read as metadata; no benchmark metrics,
evaluation labels, or sealed-audit data were used. The corrected attempt-04
excludes those paths and is the only evidence used here.

## Limits and next step

This inventory covers only the named artifact tree, not complete project or
source history. A separate corrected scan of nine selected R2 worktrees found
256 train scene IDs, all matching the pinned native common corpus, and no new
IDs beyond attempt-04; see the [worktree follow-up](R2_CLEVRER_WORKTREE_EXPOSURE_FOLLOWUP_20261207.md).
This does not reconcile all 242 registered worktrees, external storage, or
upstream use. Keep CLEVRER closed to new fitting until complete exposure
reconciliation identifies an independent group-disjoint pool. No training,
inference, checkpoint, model, or sealed/test evaluation occurred; GPU was not
used.
