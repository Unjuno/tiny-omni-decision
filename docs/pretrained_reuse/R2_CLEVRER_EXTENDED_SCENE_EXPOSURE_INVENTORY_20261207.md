# CLEVRER extended safe-metadata scene exposure inventory — 2026-12-07

## Decision

This expanded scan finds no new CLEVRER TRAIN scene IDs beyond the
2026-11-04 receipt. It strengthens the prior inventory but does **not** prove
that the remaining `2,837` IDs are unused. Do not sample them as a fresh
training, validation, or sealed-audit pool on this evidence alone.

## Scope and method

- Source identity reference:
  `MIT-IBM/CLEVRER@98b842082ba4f7c18b6b9e3f39145871782a65ef`.
- Read metadata text files (`.jsonl`, `.json`, `.csv`, `.tsv`, `.txt`) under
  top-level directories whose names contain `clevrer` inside
  `C:\CodexArtifacts\pretrained-reuse-r2`.
- Excluded top-level inventory receipt directories named
  `clevrer-train-exposure-inventory-*` so the baseline and earlier outputs
  cannot count themselves as source exposure. The prior 2026-11-04 summary was
  read separately only as the comparison set, after recording its hash.
- Excluded any path with a `test`, `sealed`, `audit`, `holdout`, `eval`, or
  `evaluation` path-component token. Validation paths were retained as prior
  exposure. No media payload was opened.
- JSONL rows were parsed to extract scene identity fields only. No label metric
  was calculated; the scan did not inspect predictions or make quality claims.
- The exact script is [`audit_clevrer_exposure_inventory_extended.py`](../../scripts/audit_clevrer_exposure_inventory_extended.py);
  SHA-256 `2b81deee66e8db92c5421ef2cd7356d532b5468496a04a5cc62b445c0a564c81`;
  focused tests are in
  [`test_audit_clevrer_exposure_inventory_extended.py`](../../tests/test_audit_clevrer_exposure_inventory_extended.py).

## Result

| Measure | Result |
|---|---:|
| Metadata text files inventoried | 1,785 |
| Bytes read | 569,635,117 |
| Parsed JSONL rows | 231,346 |
| Malformed JSONL lines | 0 |
| Unique recognized TRAIN scene IDs | 7,163 |
| New IDs versus 2026-11-04 inventory | 0 |
| Baseline IDs missing from the expanded source scan | 0 |
| Remaining official TRAIN IDs, upper bound only | 2,837 |

The external receipt is
`C:\CodexArtifacts\pretrained-reuse-r2\clevrer-train-exposure-inventory-20261207-attempt-03\summary.json`,
SHA-256
`538e87abdfb2410f7b0060fd58a657854bf5e4eb63e796a44857a731934a85b0`.
Its metadata-inventory hash is
`0791ce22f4d8b3d3c7ea39fcfa9640340e87b0e24ee88280157ae0e79c39244d`.

The preserved `attempt-01` and `attempt-02` receipts were not used as evidence:
attempt-01's source scan included the baseline summary itself, and attempt-02
included earlier inventory receipt directories. The final script excludes all
such directories and the attempt-03 run independently re-identified all
baseline IDs.

## Limits and next step

This is broader than the earlier 118-JSONL scan, but its scope remains the
named `pretrained-reuse-r2` artifact tree. It cannot prove complete project
history coverage, and absence from this inventory does not establish no prior
label exposure, model fit, or evaluation. The `2,837` number is only the
complement of recognized IDs in this scan. Keep CLEVRER closed to new fitting
until a complete receipt reconciliation establishes an independent pool and a
group-disjoint split with a separately reserved audit. No training, inference,
checkpoint, artifact, or sealed/test access occurred. RTX 3080 remained
occupied by another process; no GPU was used.
