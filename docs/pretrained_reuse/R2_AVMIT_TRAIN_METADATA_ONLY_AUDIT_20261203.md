# AVMIT TRAIN-only metadata audit and sealed-label guard — 2026-12-03

## Disposition

`TRAIN_METADATA_AUDITED; SOURCE_GROUP_COVERAGE_INCOMPLETE; NOT_ADMITTED_FOR_FIT`.

The former AVMIT annotation audit accepted a mixed `video_ratings.csv` and
re-aggregated 54,559 rows, including labels for 5,534 IDs previously assigned
to a `sealed_audit` partition. The December 1 corrigendum already establishes
that exposure. This change retires the mixed-CSV path and audits only the
separately retained, pinned `split-v1/train.jsonl`. It does not restore the
blind status of any AVMIT partition or make AVMIT a new independent evaluation
source.

## Input and isolation

The only source file opened by the new command was:

`D:\CodexArtifacts\pretrained-reuse-r2\avmit-metadata-gate-20261110-attempt-01\split-v1\train.jsonl`

| Evidence | Result |
|---|---:|
| Exact size | 7,442,774 bytes |
| SHA-256 | `a22632b9dfbb4b42cc1bb9fc0860f2ef9081aee9434786f8415264b27b79fab8` |
| TRAIN rows | 38,231 |
| Unique `feature_record` values | 38,231 |
| Unique `asset_id_sha256` values | 38,231 |
| Target classes | 41 |
| Mixed source ratings CSV opened | No |
| Prior sealed IDs/labels opened | No |
| Calibration, validation or test artifact opened | No |
| Feature/media payload, model or GPU used | No |

The file hash is checked over the same byte buffer that is then decoded. The
command has no `--ratings` or `--test-manifest` arguments. An invocation using
the retired mixed-CSV interface fails argument parsing before opening inputs.
The output is an external report at
`D:\CodexArtifacts\pretrained-reuse-r2-local\avmit-train-metadata-audit-20261203-attempt-04\report.json`.

## Data findings

The approved metadata schema contains `asset_id_sha256`, `feature_record`,
`split`, and `target_label`; it does not contain the three human rating votes.
The audit therefore reports class counts and source identity coverage only; it
does not claim to remeasure rater agreement or label correctness.

The filename-derived YouTube source-ID parser matched 23,415 rows into 21,625
groups and left 14,816 rows without a parsed source ID. Among the parsed
groups, 1,470 contain multiple clips and 61 contain more than one target class.
These are descriptive TRAIN-only counts. The parsed YouTube ID is a source-group proxy, not a
publisher-certified recording identity. All records sharing a parsed ID must
be kept together in any future split; the unparsed rows require a stronger
identity key before an independent-group quality claim. No other split was
opened, so train/validation or train/test overlap was not assessed here.

This metadata-only audit does not validate the labels against audio/video.
The original paper's three-rater labels are not present in this pinned
artifact, the source media rights remain separate, and the earlier mixed-pool
audit's aggregate statistics remain exposed. AVMIT is not admitted for fitting
or for a new quality claim by this audit.

## Code and verification

Updated code: `scripts/pretrained_reuse/audit_avmit_annotations.py`.
The executable now opens only the fixed, hash-pinned TRAIN artifact and
refuses to overwrite an existing report. It validates byte count and SHA-256
before JSON decoding, then checks row schema, split value, relative feature
paths, record uniqueness, and source-ID coverage. No user-supplied path or
hash can redirect the production audit to sealed or mixed data.

Regression tests in `tests/test_audit_avmit_annotations.py` prove that:

- the old mixed-CSV invocation is rejected before any input file is opened;
- an alternate path is rejected before reading it;
- size and digest mismatches fail before JSON decoding;
- non-TRAIN, duplicate, malformed and unsafe-path records fail closed; and
- source grouping and class counts use only the pinned TRAIN schema.

Verification: `python -m pytest tests/test_audit_avmit_annotations.py -q`
reported **10 passed**; Ruff passed for the modified script and test. The
result is a data-isolation correction, not a model-quality result.

SHA-256: audit script
`f2284f7170af4a47522b6a55e8c2ba396915b3596b406e084864c34cc4179d0e`; test
`d2c2c714ba05db002506f996abb8a7883357a37d04bdd5167cd8ebd387d46d7e`;
external result JSON
`ee4c975275b63f90cf4f7c585cd2e5a7b840914ad99a5222b8ac8e593c2bac9e`.
An independent second invocation wrote to
`D:\CodexArtifacts\pretrained-reuse-r2-local\avmit-train-metadata-audit-20261203-attempt-05\report.json`
and produced byte-identical JSON with the same SHA-256.

## Reproduction

```powershell
python scripts/pretrained_reuse/audit_avmit_annotations.py `
  --output D:\CodexArtifacts\pretrained-reuse-r2-local\avmit-train-metadata-audit-20261203-attempt-04\report.json
```

The command is intentionally bound to the pinned local TRAIN artifact. If it
is unavailable or its bytes change, the audit fails closed; do not substitute
another split or the mixed source CSV.
