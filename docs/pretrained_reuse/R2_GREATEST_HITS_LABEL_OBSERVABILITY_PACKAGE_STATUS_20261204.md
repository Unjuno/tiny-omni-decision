# Greatest Hits label-observability package status (2026-12-04)

## Current state

The existing counterbalanced review packet is present at
`D:/CodexArtifacts/pretrained-reuse-r2-local/greatest-hits-label-observability-counterbalanced-20261203-attempt-01`.
Its public package manifest reports `BLINDED_COUNTERBALANCED_REVIEW_PACKAGE_READY`.
An independent SHA-256 pass matched every media item in the manifest, and all
six reviewer ZIPs were present. No answer JSON was present inside this packet
directory at the time of the check. Submission status outside that directory is
unknown; no external inbox or user download folder was inspected.

## What the review can establish

- The fixed cohort has 21 events from the existing TRAIN-only source-review
  sample. It is small and nonrepresentative.
- Six reviewers each receive all 21 events, with one modality condition per
  event. Each reviewer gets seven audio-only, seven video-only, and seven
  audio-video items. Each event/modality cell has two independent judgments.
- Reviewers judge the evidence available in their assigned input, including
  uncertainty/observability. The public package contains no released label or
  answer key.
- After independently completed answers are received, the planned analysis can
  measure observability and reviewer agreement for this cohort. It cannot
  establish whole-corpus label accuracy, that both modalities are necessary,
  model accuracy, unseen-source generalization, or product quality.

The source labels, restricted answer key, validation/test data, sealed audit,
and model outputs were not opened for this status check. No fitting or GPU job
was run. The packet is ready for human review; it is not a completed label
audit, dataset admission, or model-quality result.

## Reviewer package integrity

The local packet has 126 media files and six reviewer archives. The independent
media SHA-256 check found zero missing or mismatched entries. Archive hashes:

| Archive | Bytes | SHA-256 |
|---|---:|---|
| `reviewer-a.zip` | 17,275,081 | `3a445f466c78cf3cc7711d062a229baa6a81d2567f7868be30e5e63555b35dc6` |
| `reviewer-b.zip` | 15,512,174 | `f93ce14fb193e7f0b4bb26d907ecf9013413852d780b0a1317c60e4f98915fab` |
| `reviewer-c.zip` | 14,443,867 | `67fca26e1b72284ff2fd8d81700f3caad300f0d097c01da2320309007823e1c6` |
| `reviewer-d.zip` | 17,275,087 | `765327fbb02e5ca0bddf2b36952e4d63c42a34c6b08723e635be45865bc45922` |
| `reviewer-e.zip` | 15,512,167 | `1e412128e939ff146053b8e6a2f48a32877d9eea7b7e48aa3e0238d6f0506a44` |
| `reviewer-f.zip` | 14,443,843 | `e7f2e1550b53201621b80b35d6e98de32d213ea69fa5ff7897e2879b2c2d4db7` |

The machine-readable receipt is
[`greatest-hits-label-observability-package-status-20261204.json`](../../manifests/pretrained_reuse/greatest-hits-label-observability-package-status-20261204.json).

## Next gate

Do not resample this cohort or build a duplicate packet. First locate any
responses that may have been submitted outside the packet directory. Only
independent reviewers may complete the six assigned forms; do not substitute a
model or one person reviewing multiple blinded identities. Once completed
responses are available, verify their hashes and assignment order before
opening the restricted key or scoring. If no independent reviewers are
available, keep this review pending and do not treat the packet's existence as
label-quality evidence.
