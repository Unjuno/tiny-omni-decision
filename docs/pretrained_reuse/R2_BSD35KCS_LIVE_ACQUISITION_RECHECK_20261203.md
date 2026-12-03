# BSD35k-CS live acquisition recheck — 2026-12-03

## Snapshot

At 2026-12-03 13:36 JST, the existing acquisition process (PID 1644, started
2026-12-02 22:32:36 JST) was present and its CPU time increased between two
read-only polls. It is downloading only the preselected CC0 / CC BY 4.0
training records from the pinned Zenodo archive. No process control, GPU use,
model fit, or DCASE evaluation access occurred.

The read-only prefix auditor obtained a stable, hash-matched snapshot while the
writer was live. It reports `IN_PROGRESS`: 12,798 completed, 12,828 processed,
and 30 duration exclusions out of 28,590 selected records (44.77% completed).
The pinned 23 classes currently have 11 / 518 / 2,462 min / median / max rows;
the weakest class has eight uploader groups. There are 988 uploader groups;
the top ten account for 61.23% of this acquisition prefix. Six duplicate-hash
groups are declared, including two cross-class groups and one cross-uploader
group. These counts identify group concentration and duplicate-adjudication
risks; they are not a final split or label-quality finding.

For this paired snapshot, `run-metadata.json` SHA-256 is
`6df4305581cd23deef1cb35f03fd908e03bff618d481c7cd2d988d756f537136` and
`media-manifest.jsonl` SHA-256 is
`0c12d7a331ee8930a4ec9404a352994b651939ac2044bde8f31f1fd9b7a2b77b`. The
external machine audit is
`D:\\CodexArtifacts\\pretrained-reuse-r2-local\\bsd35kcs-prefix-current-recheck-20261203-1336JST\\prefix-audit.json`
(SHA-256 `ff22ed85dc88bd217d483425049989a2e9853098ea2a794c0715e2b6a24d55d5`).
It read only metadata and the manifest; it did not hash or decode the audio.
The metadata is mutable and the run remains active, so this is a point-in-time
receipt, not a terminal acquisition manifest.

## Follow-up snapshot — 2026-12-03 13:55 JST

PID 1644 was still active. A second stable, hash-matched metadata snapshot
reached **13,122 / 28,590 completed rows** (45.90%), with 42 duration
exclusions. It covered the same 23 classes, 1,010 uploaders, class row support
of 13 / 571 / 2,521 min / median / max, and class uploader support of 8 / 61 /
215. The top ten uploaders accounted for 60.94% of the prefix. Six duplicate
hash groups remain declared, including two cross-class groups and one
cross-uploader group. Compared with 13:36, the prefix added 324 completed rows
and 22 uploaders; minimum class uploader support did not change.

The external snapshot is
`D:\\CodexArtifacts\\pretrained-reuse-r2-local\\bsd35kcs-prefix-current-recheck-20261203-1355JST\\prefix-audit.json`
(SHA-256 `410babf3868bb871b1f4e5d456147192abdde97c0535489feb7fc9f2136d0500`).
PID 1644 remained alive at the next read. All four blinded review/adjudication
worksheets were still unanswered: 0/453 judgments from each label reviewer
and 0/8 duplicate judgments from each duplicate reviewer. The audit read the
stable run metadata and manifest only; it did not open or hash media. The
source remains not admitted for fitting.

## Data-quality gate remains closed

The separate blind label-review package contains 453 examples for each of two
reviewers; both `judgment` columns are empty. The duplicate-audio review
package contains eight examples for each of two reviewers; both judgment
columns are empty. These CSV checks read only review-sheet metadata and did not
open the audio files. Acquisition completeness does not establish label
correctness, duplicate resolution, or eligibility for fitting.

Keep the candidate `NOT_ADMITTED_FOR_FIT` until the predeclared independent
audio-only label reviews and duplicate adjudication are completed and their
results are reconciled against the frozen sampling manifest. Do not start
feature extraction, model fitting, or validation selection just because more
audio has arrived. This remains a narrow environmental-audio source, not
evidence for text, image, video, or broad multimodal quality.

The existing acquisition directory, source metadata, selected IDs, review
packages, and prior checkpoints were not modified. The previously documented
rights, uploader-group exclusions, and creator-label caveats remain in force.
