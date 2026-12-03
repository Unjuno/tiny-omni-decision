# BSD35k-CS blind-review exclusion snapshot — 2026-12-04

## Purpose and status

This snapshot prevents the frozen blind label-review sample from silently
entering a future fit. It is an exclusion safeguard only:
`CORPUS_NOT_ADMITTED_FOR_FIT; ACQUISITION_IN_PROGRESS; LABEL_REVIEW_PENDING`.
It does not verify source labels, complete media identity closure, define the
final train/validation split, admit BSD35k-CS, or support a model-quality claim.

## Frozen identifiers and acquired-prefix overlap

- Source review selection: `D:\\CodexArtifacts\\pretrained-reuse-r2-local\\bsd35kcs-blind-label-review-plan-20261202-attempt-02\\selection.json`
- Selection SHA-256: `40beab12d6478d3925837104ee34a4e9e82a3027f849c46825c1db8a6a393029`
- Frozen review IDs: 457 unique `sound_id` values; sorted ID-list SHA-256:
  `5202df1207df6db1efa7100302541ce034e0cb048c20da68096038a8ab6a0d3c`.
- Main candidate acquisition: `bsd35kcs-audio-allowlisted-train-20261203-attempt-08`,
  still `IN_PROGRESS`; candidate-ID set SHA-256:
  `49fe387534754a61ece6713bedd4af9965c820de984fec6194231bcb97fd80cf`.
- At 2026-12-04 00:33:38 JST, 18,033 completed audio files were present and
  291 of the 457 frozen review IDs were among them. File count and the
  run-metadata completed count matched before the snapshot was written.
- The sorted acquired-audio ID list SHA-256 is
  `cf1e8ea01f13af5ad8f429b17849546bd9e25fa6113db9d54c6509f42083c19c`.
- 59 records were explicitly excluded by the source's duration cap; 28,590
  candidate records were selected in total.

The 457 IDs are reserved from **every future fitting or model-selection use**,
including rows that are present in the main acquisition. Keep the full
selection and its labels restricted; the new exclusion file contains only IDs.

## New local artifacts

All files are outside Git, under the new non-overwriting directory
`D:\\CodexArtifacts\\pretrained-reuse-r2-local\\bsd35kcs-review-exclusion-20261204-attempt-01\\`:

- `reserved-review-ids.txt` — 457 sorted IDs, SHA-256
  `5202df1207df6db1efa7100302541ce034e0cb048c20da68096038a8ab6a0d3c`.
- `acquired-audio-ids-snapshot.txt` — 18,033 sorted IDs from the main
  acquisition snapshot, SHA-256
  `cf1e8ea01f13af5ad8f429b17849546bd9e25fa6113db9d54c6509f42083c19c`.
- `receipt.json` and `acquired-snapshot-receipt.json` bind the selection,
  candidate selection hash, snapshot counts, overlap, and file hashes.

No source labels, audio payloads, or reviewer answers were copied. The live
acquisition process and its output were not modified. The acquired-ID list is
a point-in-time snapshot; regenerate a new snapshot after acquisition closes
and before any future split or fit.

## Next gate

Wait for full acquisition, run final byte/media-identity and uploader-group
split checks, obtain the independent blind label reviews and duplicate
adjudications, and verify exclusion of all 457 IDs from the fit manifest.
Only then reconsider whether any task is suitable for a narrowly scoped
frozen-feature Path A experiment. Do not use this snapshot as a substitute for
those gates.
