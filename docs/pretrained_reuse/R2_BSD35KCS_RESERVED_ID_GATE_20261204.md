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

## Pre-acquisition metadata balance diagnostic

The pinned metadata-only audit from attempt 11
(`bsd35kcs-metadata-audit-20261202-attempt-11-uploader-group-fold/audit.json`,
SHA-256 `dd4c7b917eebfc182d9a7e1d568171465d919fb7d189a39893df5fe9e8c95dcd`)
used the BSD35k-CS metadata archive SHA-256
`b595129c00e65f098bee06aaf442ed454cb30430fadd28461bcdd6628b235a51`. The
license/class-allowlisted pool has 29,681 records across 23 classes and 2,236
uploaders. After excluding the reference BSD10k validation uploader
identities, the selected train-only candidate has 28,590 records and 2,218
uploaders. Its class counts are long-tailed: `is-w` has 33 candidates,
`sp-p` has 57, and `fx-o` has 4,353 (`ss-n` has 4,302). A seed-17
uploader-presence five-fold diagnostic placed 443–444 unique uploaders in
each fold and had at least one uploader group for every class in every fold.
This is metadata-only split feasibility, not media integrity or model
evidence; clip counts per fold were unequal (4,955–6,640), and rare-class
test support remains small.

This attempt-11 diagnostic predates the frozen reserved-review IDs and exact
media-identity closure. Do not reuse its fold assignment as the final split.
After the live acquisition completes, rerun the class/uploader coverage
diagnostic on the review-excluded, exact-media-deduplicated roster, then
predeclare which rare classes have enough independent source groups for
evaluation. Preserve the full class set in training and report unsupported
evaluation strata explicitly; do not drop rare classes to improve a score.

## Validation

The new reader verified the real external ID artifacts without opening media:
457 reserved IDs matched the pinned file hash, the acquired-prefix snapshot had
18,033 unique IDs, and their intersection was exactly 291 IDs. The metadata
filter and the existing acquisition-resume tests passed: 22 tests total. Ruff
passed for the changed code and tests, and `git diff --check` reported no
whitespace errors. These tests establish ID-list parsing and candidate-filter
behavior only; they do not validate the live acquisition's final contents.

## Completed-corpus candidate export

The metadata-only filter was not enough to protect the media-backed candidate
path, so `validate_bsd35kcs_audio_corpus.py` now accepts the same pinned
reserved-ID file. The validator still verifies the **entire** completed
acquisition against pinned metadata, all media hashes/WAV constraints,
duplicate-media grouping, and acquisition receipts first. Only after those
checks pass does it write a separate JSONL candidate roster. That roster
contains only completed audio rows, omits duration-excluded items, all reserved
review IDs, and any other IDs with an exact media hash matching a review item.
It records sound ID, relative media path, uploader group, class, license, media
SHA-256, and diagnostic grouped fold. The output path must be new and
outside the read-only acquisition directory. It never modifies the source
manifest or WAV files.

After acquisition is terminal and full validation prerequisites are met, the
command shape is:

```powershell
python scripts/pretrained_reuse/validate_bsd35kcs_audio_corpus.py `
  <completed-acquisition-directory> <bsd35k-metadata.zip> <bsd10k-metadata.zip> `
  --reserved-review-ids <reserved-review-ids.txt> `
  --reserved-review-ids-sha256 5202df1207df6db1efa7100302541ce034e0cb048c20da68096038a8ab6a0d3c `
  --fit-candidate-manifest-output <new-output-directory>/review-excluded-candidates.jsonl `
  --output <new-output-directory>/validation-report.json
```

This output is an eligible-candidate roster with an identity-grouping
diagnostic, **not** the final train/validation/sealed-audit split and not an
admission decision. Future fit preparation must create and hash those final
splits from this roster and independently verify that no reserved review ID
appears in any model-fitting or selection partition.

The expanded targeted suite now passes 30 tests, including source acquisition
resume, full media validation, non-overwrite behavior, reserved-ID and exact
media-identity exclusion, and fail-closed behavior when IDs do not match. Ruff
passes on the changed scripts and tests. The live acquisition has not been
validated or modified.
