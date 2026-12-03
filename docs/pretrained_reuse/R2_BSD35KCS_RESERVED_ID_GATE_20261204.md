# BSD35k-CS reserved blind-review ID filter — 2026-12-04

## Why this change is needed

The frozen BSD35k-CS blind-review sample contains 457 sound IDs. A read-only
snapshot of the live acquisition found 291 of those IDs among the 18,033
completed files. The complete acquisition was still running at that snapshot.
Those review items must stay out of any fitting, validation, checkpoint
selection, and model comparison that could influence a candidate.

The acquisition process and its output were left unchanged. This change is a
separate CPU-only metadata-audit safeguard; it neither edits the in-progress
run nor makes BSD35k-CS eligible for model development.

## Filter behavior

`audit_bsd35kcs_metadata.py` accepts an optional newline-separated ID file
through `--exclude-sound-ids`. When provided, the caller must also provide the
expected raw file SHA-256 through `--exclude-sound-ids-sha256`. The utility
rejects a hash mismatch, empty or duplicate lines, and a non-intersecting
reserved set. Its report includes the raw file hash, canonical sorted-ID hash,
number of reserved IDs, number that overlapped otherwise eligible train
candidates, and post-exclusion candidate counts and hashes.

Example invocation after the source archives and reserved-ID artifact are
available:

```powershell
python scripts/pretrained_reuse/audit_bsd35kcs_metadata.py `
  <bsd35k-metadata.zip> <bsd10k-metadata.zip> `
  --output <new-output-directory>/audit.json `
  --exclude-sound-ids <reserved-review-ids.txt> `
  --exclude-sound-ids-sha256 5202df1207df6db1efa7100302541ce034e0cb048c20da68096038a8ab6a0d3c
```

Do not run this against the live media manifest. After acquisition is terminal,
first create a new immutable snapshot of the complete acquired IDs, then audit
final media integrity and source-group split support. Before any future fit,
the actual fit manifest must independently prove zero overlap with all 457
reserved IDs; the metadata report alone does not prove that a downstream
loader applied the exclusion.

## Current status and limits

- Reserved review-ID count: 457; list SHA-256:
  `5202df1207df6db1efa7100302541ce034e0cb048c20da68096038a8ab6a0d3c`.
- Acquired-prefix overlap at the preserved snapshot: 291 IDs. The snapshot is
  not a final corpus count.
- Acquisition: in progress at last read; no changes made to its PID, code,
  files, or settings.
- Human review: still pending. This filter does not verify audio labels,
  license attributions, duplicate media, or uploader-group independence.
- BSD35k-CS remains unadmitted. No model, feature extraction, GPU, or sealed
  audit was used for this change.

## Validation

The new reader verified the real external ID artifacts without opening media:
457 reserved IDs matched the pinned file hash, the acquired-prefix snapshot had
18,033 unique IDs, and their intersection was exactly 291 IDs. The metadata
filter and the existing acquisition-resume tests passed: 22 tests total. Ruff
passed for the changed code and tests, and `git diff --check` reported no
whitespace errors. These tests establish ID-list parsing and candidate-filter
behavior only; they do not validate the live acquisition's final contents.
