# BSD35k-CS live acquisition recheck — 2026-12-03 14:37 JST

## Scope and safety

Read-only status check of the pre-existing allowlisted training-audio
acquisition. PID 1644 remained responsive; it was not stopped, restarted, or
modified. No GPU, model, validation/test media, DCASE evaluation data, or
non-allowlisted audio was accessed by this check. This acquisition is not a
training run and does not admit the source for fitting.

## Snapshot

At 14:37:24 JST, `run-metadata.json` reported:

- 13,712 / 28,590 selected records completed (47.96%).
- 13,756 processed, with 44 explicit duration exclusions.
- 18,400,946,868 decoded bytes.
- Source archive publisher pin MD5: `d47968c99ad4e93a081f380b2d273acd`;
  selected-ID SHA-256:
  `49fe387534754a61ece6713bedd4af9965c820de984fec6194231bcb97fd80cf`.
- Metadata reports `model_or_gpu_used=false`,
  `non_allowlisted_audio_payload_accessed=false`, and
  `dcase_evaluation_media_or_labels_accessed=false`.
- The active process command is the existing
  `scripts/pretrained_reuse/acquire_bsd35kcs_licensed_audio.py` attempt 07,
  resumed from attempt 06. Its original process start was 2026-12-02 22:32:36.

The active writer held `media-manifest.jsonl` open with an exclusive lock, so
the declared manifest SHA-256 (`81744d22d6ad47373c7cd52cf4ed95c301bdb194d3e9585fa07c35c34a26e564`)
could not be independently recomputed at this snapshot. It is recorded as the
writer-reported hash, not an integrity pass. Recompute it after the writer
terminates and the file is stable.

## Label and duplicate adjudication

The separate blinded review sheets remain empty: two reviewers each have 0 of
453 label judgments and 0 of 8 duplicate-group judgments. No audio in those
review packages was opened during this check. Source label quality, uploader
independence after complete acquisition, duplicate resolution, and a frozen
grouped split therefore remain open. The source stays `NOT_ADMITTED_FOR_FIT`.

## Next safe gate

Wait for the existing acquisition to finish without intervention. Then verify
the complete media manifest and every file hash/decode, recompute source and
uploader support and exact duplicate groups, and obtain the two independent
blinded label reviews plus duplicate adjudication before considering any fit.
Do not interpret more downloaded rows as stronger label evidence.
