# BSD35k-CS duplicate-prefix recheck — attempt 02 — 2026-12-03

## Stable snapshot

The in-progress attempt-07 metadata and media manifest were read without
changing the acquisition. The metadata bytes were identical before and after
reading the manifest; the manifest SHA-256 matched `run-metadata.json`, and
the line count matched `completed_examples`.

- Processed: 5,420 records
- Completed media rows: 5,408
- Explicit duration exclusions: 12
- Selected records: 28,590
- Manifest SHA-256: `c1510460c111cb971d4cc5625fa8ed3274ac0b97b0304c7a089952790221cc27`

Compared with the preceding frozen prefix snapshot, 176 additional media rows
were present. Declared exact file hashes still form four duplicate groups with
four excess rows: two cross-class groups and one cross-uploader group. All four
hashes are represented by the separate existing blinded duplicate addendum;
there are no newly observed groups in this prefix.

## Scope and remaining data gates

This is metadata-only identity evidence based on acquisition-declared hashes;
audio payloads were not opened or rehashed. It does not establish that the
audio files match those hashes, that labels are correct, or that groups are
independent. The full acquisition is still live. Keep the corpus unadmitted and
do not fit from it yet.

After completion, verify every selected audio file against its declared hash,
run the media-identity grouped split over the complete frozen set, complete the
independent blinded label review and duplicate adjudication, and verify that
the resulting train/validation groups do not overlap. No model or GPU was used,
and no sealed evaluation data was accessed.
