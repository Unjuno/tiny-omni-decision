# BSD35k-CS review audio metadata leak and replacement packages — 2026-12-03

## Finding

The previously prepared, still-unanswered blind label and duplicate review
packages copied original WAV files byte-for-byte. A read-only RIFF chunk audit
found descriptive metadata in every reviewed WAV. In the 453-item label pack,
all files contained `LIST` and `ISFT` chunks; 78 files had at least one
nonempty INFO field among `INAM`, `ICMT`, `IART`, or `IGNR`. In the separate
8-item duplicate pack, all files contained `LIST` and `ISFT`; two had
technician/creation-date fields. Metadata values were not read or copied into
this report. Both original packages and their restricted keys remain intact,
but must not be used for human review because a player may display source clues.

## Replacement

`sanitize_bsd35kcs_blind_review_package.py` created distinct attempt-02
package/key pairs. It fails if reviewer response fields are populated, copies
only allowlisted package files, and rewrites WAV containers to retain exactly
one `fmt ` and one `data` chunk. PCM bytes and the WAV format payload are
preserved; other RIFF chunks are dropped. It records original and sanitized
hashes separately in the restricted key and binds the sanitized audio set in
the reviewer manifest.

The exact output roots are under
`D:\CodexArtifacts\pretrained-reuse-r2-local`:

- `bsd35kcs-blind-review-package-20261203-attempt-02`
- `bsd35kcs-blind-review-restricted-20261203-attempt-02\restricted-key.json`
- `bsd35kcs-duplicate-review-package-20261203-attempt-02`
- `bsd35kcs-duplicate-review-restricted-20261203-attempt-02\restricted-key.json`

All 453 label-review files and all 8 duplicate-review files were checked for
only `fmt `/`data` chunks and matched their new restricted-key hashes. The four
duplicate groups still have identical sanitized hashes within each group.
Both reviewer pairs remain unanswered (0 submitted rows). New package and key
hashes are in the machine receipt. Both scorers now pin the attempt-02 package
and require the metadata-removal policy field, which rejects the old unsafe
packages. The output audio and restricted keys are local artifacts, not Git
contents.

## Scope and status

The live acquisition process PID 1644 was observed running and was not
interrupted, readied for restart, or modified. No training, GPU, model, sealed
evaluation, or fitting corpus was accessed. The sanitizer was tested on
synthetic RIFF files containing private INFO metadata before processing the
review packages. Focused review-package tests: 22 passed; Ruff passed.

This fixes blinding of the human-review material; it does not resolve labels,
duplicate adjudication, acquisition completion, or dataset admission.
BSD35k-CS remains `NOT_ADMITTED_FOR_FIT` until human review/adjudication and
the remaining R2 data gates are complete. Reviewers should use only the
attempt-02 package directories above.
