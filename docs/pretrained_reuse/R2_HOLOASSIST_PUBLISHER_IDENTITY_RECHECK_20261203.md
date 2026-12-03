# HoloAssist publisher identity and split recheck — 2026-12-03

## Decision

Keep HoloAssist `CANDIDATE_NOT_ADMITTED_SPLIT_IDENTITY_AND_RELEASE_MISMATCH`.
The current official public data README documents CDLA-Permissive 2.0, the
annotation schema and train/validation/test splits, but does not publish a
corrected annotation-to-split crosswalk or a performer/instructor/pair key.
The previously observed mismatch is therefore unresolved. No files or media
were downloaded in this recheck; no third-party repack was used as a
replacement data source.

## What was checked

- The current publisher data README says the release contains synchronized
  modalities and provides raw/processed annotations and train/validation/test
  splits. Its documented event fields are event id, category, times and
  annotation attributes. It does not document a participant or pair identity
  field.
- The official trainval audit already pinned the available v1_1 annotation
  JSON and v1_2 split ZIP. Those split lists contain 1,466/207/438 sessions,
  while the paper reports 1,545/213/463, and 85 annotation session names do
  not match any listed split. The current official README does not explain or
  resolve these discrepancies.
- A third-party compressed-data card is discoverable and describes the same
  1,466/207/438 v1_2 session split. It retains `session_id` but does not claim
  participant/pair identifiers; it also omits audio. This cannot establish a
  corrected publisher split or make the source suitable for a new AV+sensor
  comparison.

## Consequence

Do not use HoloAssist for a new selected model-quality result or claim
participant-independent generalization. Existing validation results remain
historical and exposed. Reconsider this source only if the publisher provides
an authoritative corrected annotation/split crosswalk and a permitted,
privacy-safe mapping from sessions to independent performer/instructor
groups. Session IDs alone are not participant IDs. No external contact was
made.

## Sources

- Publisher data README: <https://holoassist.github.io/data_links/README.html>
- HoloAssist paper: <https://arxiv.org/abs/2309.17024>
- Existing pinned split-integrity audit: [R2_HOLOASSIST_TRAINVAL_INTEGRITY_20261202.md](R2_HOLOASSIST_TRAINVAL_INTEGRITY_20261202.md)
- Third-party compressed-data card (metadata only): <https://huggingface.co/datasets/jeffhong98/holoassist-compressed>

This is a source metadata recheck, not legal advice, identity inference, data
admission, or a model-quality result.
