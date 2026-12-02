# BSD35k-CS in-progress duplicate-prefix recheck — 2026-12-03

## Frozen metadata snapshot

The live attempt-07 run metadata and media manifest were read as one stable
snapshot: the SHA-256 of the manifest bytes matched `run-metadata.json` before
and after the read, and the manifest row count matched `completed_examples`.
The run was `IN_PROGRESS`, with 5,244 processed examples: 5,232 manifest media
rows and 12 explicit duration exclusions. Manifest SHA-256:
`28c35572af78f8f17b5cfcaa05d64f33467ddf28a76e6421ea1b9364e77c4446`.

According to the manifest's declared file hashes, the prefix contains four
exact-duplicate groups (four excess rows): two groups have conflicting
publisher classes, one crosses uploader identities, and one crosses the
preliminary uploader-only fold assignment. All four declared duplicate hashes
are represented in the existing blinded eight-row addendum; no additional
duplicate group was found at this snapshot.

## Scope and limitations

This is an acquisition-prefix metadata audit, not a representative corpus
sample or final closure. The audio files were not opened or rehashed during this
check, so duplicate identities are based on file hashes recorded in the
acquisition manifest. The live acquisition, existing review packages and all
source records were left unchanged. No labels were verified, no records were
removed, no model or GPU was used, and BSD35k-CS remains unadmitted for fitting.

After acquisition completes, independently verify every included audio file
against its manifest hash, rerun duplicate closure and media-identity grouping
over the entire frozen candidate, and finish the independent label review and
cross-class duplicate adjudication.
