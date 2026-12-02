# BSD35k-CS acquired-audio integrity sample — 2026-12-03

## Result

At `2026-12-03 07:50:50 +09:00`, the active allowlisted acquisition run had
9,172 completed WAVs, 16 duration exclusions, and 9,188 processed records out
of 28,590 selected training candidates. The acquisition process (PID 1644)
was alive and had an established HTTPS connection. It was not stopped or
modified.

A deterministic seed-17 sample selected three distinct uploader groups from
each of the 23 labels (69 files total). All 69 files existed; their byte sizes
and SHA-256 values matched the acquisition manifest; Python's WAV decoder read
all frames successfully; and channel count, sample rate, sample width, and
frame count matched manifest metadata. The sampled 117,048,340 bytes produced
zero integrity or decode failures.

This is an ingest-integrity check only. It does not establish that the
creator-selected class labels are acoustically correct, that the source is
balanced, or that a model will generalize. The two-reviewer blind label audit
remains outstanding; do not fit a model or treat this sample as that audit.

## Reproduction record

- Output directory: `D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-audio-allowlisted-train-20261202-attempt-07`.
- Run-metadata completed / excluded / processed / selected: 9,172 / 16 / 9,188 / 28,590.
- Manifest SHA-256: `41d0c0f0fb85a04dd737a09a460e68ea2d7848b753c169b332f9a410fb49fa6c`.
- Deterministic sampled-ID set SHA-256: `c3a28f782d9f07a0bca7aed267cdce084b786137f44b693e1abb53c46acf231c`.
- Sample selection: seed 17; sorted sound IDs within each class; three sampled
  uploader groups per class; no uploader field or sound ID retained in this
  report.
- Verification: compare each file's size and SHA-256 to its manifest row; open
  with Python's standard-library `wave` reader; read all frames; compare WAV
  parameters with manifest metadata.
- The source archive, complete audio set, BSD10k evaluation data, and DCASE
  evaluation media/labels were not used by this check. No model or GPU was
  used.

The acquisition implementation validates ZIP CRC and fully decodes each WAV
before adding it to the manifest; this independent sample re-read checks the
written local files against those recorded hashes. See
[`acquire_bsd35kcs_licensed_audio.py`](../../scripts/pretrained_reuse/acquire_bsd35kcs_licensed_audio.py)
and the [source preflight](R2_BSD35KCS_AUDIO_TRAIN_DATA_PREFLIGHT_20261202.md).
