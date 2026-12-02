# BSD35k-CS in-progress duplicate-prefix recheck — attempt 03 — 2026-12-03

## Stable snapshot

The live attempt-07 metadata and media manifest were captured read-only. The
metadata file stayed byte-identical across the manifest read, its declared
manifest SHA-256 matched the bytes, and the line count matched
`completed_examples`.

- Status: `IN_PROGRESS`
- Processed / completed / duration-excluded: 9,236 / 9,220 / 16
- Selected training candidates: 28,590
- Manifest SHA-256: `add99b147d2c412c43e2c8ca3ac4c8db4363614476ed990171ca27c0726f2637`
- Declared file-hash groups: five exact duplicate groups, five excess rows;
  two groups cross publisher classes and one crosses uploader identities.
- Four duplicate groups are represented in the existing blinded addendum.
  One newly observed group is not; it is same-class in the publisher metadata.

The acquisition process remained live; no input, output, package, or process
was modified. The duplicate counts use SHA-256 values declared by the
acquisition manifest; this recheck did not reread all 9,220 audio files.
Independent file rehashing has so far been performed only for the separate
69-file integrity sample recorded in
[`R2_BSD35KCS_ACQUIRED_AUDIO_INTEGRITY_SAMPLE_20261203.md`](R2_BSD35KCS_ACQUIRED_AUDIO_INTEGRITY_SAMPLE_20261203.md).

## Interpretation and next gate

The newly observed same-class duplicate does not add an inter-class label
conflict, but its copies must still be grouped as one media identity in any
train/validation split. The current duplicate addendum is tied to its older
manifest and must not be described as covering the new group. Do not create
another interim review package while acquisition continues; after the run
finishes, freeze one final manifest, rehash the full selected payload, close
all media-identity groups, and build an addendum for any remaining relevant
duplicates. The independent audio-only label review and cross-class duplicate
adjudication remain pending, so the dataset is still **not admitted for
fitting**.

No BSD10k evaluation content, DCASE evaluation media/labels, model, features,
GPU, or paid compute were used. No records were relabeled or removed.
