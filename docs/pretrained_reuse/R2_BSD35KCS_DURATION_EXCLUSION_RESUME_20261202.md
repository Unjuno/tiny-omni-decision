# BSD35k-CS duration exclusion and acquisition resume correction — 2026-12-02

## Change and evidence

The previous authorized attempt reached 744 verified allowlisted recordings, then stopped when sound ID `799289` exceeded the publisher's 30-second audio limit. That record's exact duration was not saved. The prior output remains read-only.

The acquisition code now handles only this known source-contract failure as a named exclusion. It fully decodes the allowlisted WAV, records its class/uploader/license, exact duration, byte length, SHA-256 and ZIP CRC in `duration-exclusions.jsonl`, and continues. Other decode, transport, license or integrity failures still stop the run. Resume validation accepts only a contiguous prefix of selected IDs split between verified media and explicitly verified duration exclusions. The final validator requires media IDs plus exclusions to account for every selected metadata row and never includes an excluded WAV under `audio/`.

The original stopped attempt was revalidated without modification against the pinned BSD35k-CS and BSD10k metadata archives: 744 media records, 0 exclusions, first ID `796088`, last ID `799288`, out of 28,590 selected candidates. The run is still not representative and is not admitted for fitting.

## Attempt 05 transport failure and retry handling

The later attempt-05 resumed from the verified attempt-04 prefix and advanced
to 831 verified media records plus one explicit over-duration exclusion
(832 processed IDs total; last ID `799394`). Its manifest SHA-256 is
`fb6540fef3f292036fb2ab58fbc0bdccf3996f263524872d6db3ae8623742870`.
It then stopped on `http.client.IncompleteRead` while reading a ranged archive
response (3,065,472 bytes received, 27,202 still expected). This is a truncated
transport response, not evidence of a corrupt WAV or a failed content hash.
Attempt-05 remains preserved and is not modified in place.

The acquisition client now retries transient HTTP protocol/connection/timeout
errors with bounded exponential backoff (5, 10, 20… seconds, capped at 60s),
while retaining strict Content-Range, ZIP CRC, decode, license, and hash checks.
Integrity/protocol validation failures are still fatal. A regression test
injects a truncated first response and verifies a valid second response is
accepted after one 5-second backoff. Ruff and the focused acquisition tests
pass.

Three direct 1 MiB Range probes against the pinned Zenodo archive measured
0.18783, 0.18711, and 0.17552 MiB/s (mean 0.18349 MiB/s). At that measured
rate, transferring the selected 39.76 GB of uncompressed audio is projected
at about 57.4 hours; this is a rough projection, not a completion estimate.
The probes read ranges into memory and discarded them; no media was extracted.

## Checks

- `ruff check` on acquisition, validation, and their tests: pass.
- `pytest` on `test_acquire_bsd35kcs_licensed_audio.py` and `test_validate_bsd35kcs_audio_corpus.py`: 13 passed.
- Tests cover over-cap duration handling, explicit exclusion integrity, verified-prefix resume, and completed-corpus accounting with exclusions.
- No new remote audio payload was fetched in this code stage; no model, feature extraction, GPU, DCASE evaluation data, or paid compute was used.

## Next execution

The full selected allowlist remains 28,590 IDs and about 39.8 GB uncompressed before duration exclusions. A new attempt must use a new D: output directory and `--resume-from` the stopped attempt. It will retain the CC0/CC-BY-only selection, 1 GiB free-space reserve, hash/CRC/decode checks, and no-evaluation-data gate. After acquisition, exact and perceptual duplicate checks, uploader-fold validation, label-quality controls and encoder provenance remain prerequisites to any fit.

## Live acquisition status (2026-12-02 22:39 JST)

Attempt-06 resumed the exact verified prefix and was stopped after a short
throughput check at 851 verified media plus one exclusion. Its output is
retained. Attempt-07 resumed from its verified manifest in a separate
directory and uses the original batch size of 8. At the timestamp above it
was live at 907 verified media plus one exclusion (908 processed), decoded
bytes `1266453266`, last ID `799557`, status `IN_PROGRESS`. Three consecutive
progress intervals (94s, 70s, 130s) measured decoded-payload rates of 0.116,
0.171, and 0.384 MiB/s (mean 0.224 MiB/s). With 38.49 GB remaining by the
selected uncompressed-byte estimate, the rough projection is 45.5 hours.
This estimate remains noisy and will be recalculated from later progress.
The GPU was idle (0 MiB used); no paid compute is involved.
