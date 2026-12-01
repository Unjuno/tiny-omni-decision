# BSD35k-CS duration exclusion and acquisition resume correction — 2026-12-02

## Change and evidence

The previous authorized attempt reached 744 verified allowlisted recordings, then stopped when sound ID `799289` exceeded the publisher's 30-second audio limit. That record's exact duration was not saved. The prior output remains read-only.

The acquisition code now handles only this known source-contract failure as a named exclusion. It fully decodes the allowlisted WAV, records its class/uploader/license, exact duration, byte length, SHA-256 and ZIP CRC in `duration-exclusions.jsonl`, and continues. Other decode, transport, license or integrity failures still stop the run. Resume validation accepts only a contiguous prefix of selected IDs split between verified media and explicitly verified duration exclusions. The final validator requires media IDs plus exclusions to account for every selected metadata row and never includes an excluded WAV under `audio/`.

The original stopped attempt was revalidated without modification against the pinned BSD35k-CS and BSD10k metadata archives: 744 media records, 0 exclusions, first ID `796088`, last ID `799288`, out of 28,590 selected candidates. The run is still not representative and is not admitted for fitting.

## Checks

- `ruff check` on acquisition, validation, and their tests: pass.
- `pytest` on `test_acquire_bsd35kcs_licensed_audio.py` and `test_validate_bsd35kcs_audio_corpus.py`: 13 passed.
- Tests cover over-cap duration handling, explicit exclusion integrity, verified-prefix resume, and completed-corpus accounting with exclusions.
- No new remote audio payload was fetched in this code stage; no model, feature extraction, GPU, DCASE evaluation data, or paid compute was used.

## Next execution

The full selected allowlist remains 28,590 IDs and about 39.8 GB uncompressed before duration exclusions. A new attempt must use a new D: output directory and `--resume-from` the stopped attempt. It will retain the CC0/CC-BY-only selection, 1 GiB free-space reserve, hash/CRC/decode checks, and no-evaluation-data gate. After acquisition, exact and perceptual duplicate checks, uploader-fold validation, label-quality controls and encoder provenance remain prerequisites to any fit.
