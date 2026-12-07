# CAP train metadata screen — 2026-12-07

**Decision: `REVIEW_NOT_ADMITTED_FOR_FIT`.** CAP has large video-classification
label coverage, but the released classification media do not fit the currently
available local storage, its UUID grouping is not a verified person-held-out
split, and the publisher's consent language merits product-use review. This is
a metadata-only source screen, not model-quality evidence.

## Pinned source and scope

- Official repository: <https://github.com/visym/cap>
- Official dataset page: <https://visym.github.io/cap/>
- Repository commit: `8a04fd865667cd80c661e552e260ea0de8ab41d5`
- The source metadata, split, and train/validation truth file hashes are
  recorded in the machine-readable aggregate at
  `D:\CodexArtifacts\pretrained-reuse-r2-local\cap-source-screen-20261207-attempt-01\train-metadata-audit.json`.
- Only TRAIN labels were aggregated. The publisher validation reference file
  was opened once for schema inspection (one row); no validation metrics,
  labels, model predictions, media, or sealed-audit data were used. This source
  must not be described as having a completely unopened validation reference.
- The published classification TRAIN/validation media were not downloaded.
  No model or GPU was used.

## Data evidence

| Measure | Observed |
|---|---:|
| TRAIN list rows / unique instance IDs | 828,436 / 826,876 |
| TRAIN repeated-ID rows | 1,560 |
| Validation list rows / unique instance IDs | 104,677 / 104,560 |
| Validation repeated-ID rows | 117 |
| Exact instance ID overlap | 0 |
| UUID-prefix recording-group overlap | 0 |
| TRAIN label rows / unique labeled instances | 828,436 / 826,876 |
| Missing TRAIN labels / conflicting labels | 0 / 0 |
| Observed TRAIN classes / declared classes | 490 / 512 |
| Per-class TRAIN row support, min / median / max | 9 / 1,316.5 / 13,166 |
| Classes with at least 1,000 TRAIN rows | 338 |
| Classes with at least 200 UUID-prefix groups | 369 |

The UUID prefix is only a structural recording-group proxy. The inspected
metadata does not identify collectors, people, or sessions, so zero prefix
overlap does not establish person-held-out generalization. The row-level
truth file contains both publisher splits; the audit aggregates only IDs in
the pinned TRAIN list and emits aggregate counts, not IDs or per-class labels.

## Why the source is not admitted

The official classification archive is reported as approximately 288 GB. The
available D: free space at screening was approximately 44.4 GiB, so a complete
local copy is not feasible. The smaller 0.9 GB archive is a publisher validation
asset and cannot replace TRAIN data. The publisher describes the dataset as
CC BY 4.0 and states participants consented to public sharing to advance
computer-vision research; whether that consent covers product-directed use is
not established here. No license acceptance or data access was initiated.

CAP is also video-only atomic activity classification, not evidence for
audio/video fusion or the four-modality Decision objective. Its class balance
and clip/task semantics would need their own task-specific protocol even if
storage and rights were resolved.

## Reproduction

Run the CPU-only aggregate against the pinned sparse checkout:

```powershell
python scripts/pretrained_reuse/audit_cap_train_metadata.py `
  --source-dir D:\CodexArtifacts\pretrained-reuse-r2-local\cap-source-screen-20261207-attempt-01 `
  --output D:\CodexArtifacts\pretrained-reuse-r2-local\cap-source-screen-20261207-attempt-01\train-metadata-audit.json
```

The script verifies repository revision and pinned source hashes before
aggregating TRAIN-only labels. It refuses to overwrite its output file.

## Data-quality conclusion

This audit reinforces that data volume alone is not enough: rights scope,
target meaning, source identity, split unit, and feasible access all matter.
CAP offers broad label support but presently fails the product-use and
person-level split evidence gates. Keep it out of fitting; pursue a smaller,
rights-cleared source whose intended Decision targets and source-held-out
validation can be inspected before any training.
