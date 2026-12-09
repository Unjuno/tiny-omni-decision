# LibriSpeech train-other-500 grouped source support — 2026-12-09

## Finding

A CPU-only metadata audit of the local OpenSLR SLR12 `CHAPTERS.TXT` found
2,784 `train-other-500` chapters. After quarantining the complete
`train-clean-100`, `train-clean-360`, `dev-clean`, and `dev-other` chapter
identities, 962 candidate chapters remained disjoint from all four prior
subsets on reader ID, LibriVox project ID, Gutenberg book ID, and normalized
project title. A deterministic seed-17 greedy selection found 359 chapters
with no reused value for any of those four keys across selected rows. This
exceeds the provisional 200-independent-group screening floor at the chapter
metadata level.

The selected chapters total 3,688.49 publisher-reported minutes (61.47 hours;
median 9.65 minutes). Pro-rating OpenSLR's approximately 30 GB archive by
duration gives about 3.69 GB for this subset, but that is only a rough
planning estimate; compressed size and extraction overhead have not been
measured.

The selected IDs and row metadata are stored outside the repository. This is
not yet an admitted evaluation cohort: it does not establish that the chapters
contain enough usable utterances for four-choice construction, that distractor
labels are well supported, or that the task is sufficiently difficult. No
transcript or audio payload was read, no source archive was downloaded, and no
model was run.

## Provenance and method

- Official source: [OpenSLR SLR12](https://www.openslr.org/12/), which states
  LibriSpeech is licensed CC BY 4.0 and lists `train-other-500.tar.gz` at about
  30 GB.
- Local `CHAPTERS.TXT` SHA-256:
  `2e9db25c250a143b031ca003180acfce84b364e31fbc79250e306303e6f25306`.
- Local `LICENSE.TXT` SHA-256:
  `908b0b565ae9bf61b7b41447cb0b83564f320375723bcc884ec30e5537a0d5dc`.
- Grouping metadata source is the complete public subset inventory in
  `CHAPTERS.TXT`; only TRAIN rows from train-clean-100/360 and train-other-500
  plus previously exposed dev-clean/dev-other identity fields were used.
- Candidate rank is SHA-256 of seed, chapter ID and all four identity keys.
  Greedy selection rejects reuse of any key. The selected chapter order hash
  is `d1be6afc9b3b6eaa9f111ca48b898d89c8cc4b0581550aa2e5c30d4ccb0df199`.
- Reproduction: `scripts/pretrained_reuse/audit_librispeech_other500_group_support.py`.

## Important limits and next data gate

The prior LibriSpeech task-adapted readout uses frozen Whisper Tiny and MiniLM
features. The pinned model card reports 680,000 hours of web-collected speech,
but does not enumerate the component corpora. Whisper's LibriSpeech exposure
is therefore UNKNOWN; do not describe this as known pretraining overlap or as a
never-seen-audio test. The separate DistilHuBERT candidate is explicitly
reported as LibriSpeech-ASR-pretrained and is not suitable for a novel-source
claim on this corpus.

The follow-up metadata-only hard-choice support audit now finds 352 usable
target chapters with one target utterance each and three globally unique,
cross-speaker/cross-chapter transcript distractors. See
[`R2_LIBRISPEECH_OTHER500_CHOICE_SUPPORT_20261209.md`](R2_LIBRISPEECH_OTHER500_CHOICE_SUPPORT_20261209.md).
Audio has not been acquired or evaluated. The pinned Hugging Face derivative
stores the 30.6 GB audio shard as one Parquet file in 38 row groups, with no
page index for the audio byte column; all 352 selected utterances are spread
across all 38 groups. A bounded single-clip read therefore is not currently
established. Any next media step must preserve the official CC BY attribution
and verify selected audio against the pinned source; do not treat the metadata
mirror alone as proof of byte-level equivalence.

## Reproduction artifacts

- Aggregate: `D:/CodexArtifacts/librispeech-other500-group-support-20261209-attempt-02/group-support.json`, SHA-256 `5d9f3f590bb6f02b0d3ae81a76d9955b3c4b5914bfa31a949eaed85af35bd2f4`.
- Selected rows (external only): `D:/CodexArtifacts/librispeech-other500-group-support-20261209-attempt-02/selected-candidate-rows.json`, SHA-256 `c7ceed9f7214ddd3711abe73f01f9088812f9b1d4fbaae29c699cb3999295371`.
- Machine-readable receipt: `manifests/pretrained_reuse/librispeech-other500-group-support-20261209.json`.
