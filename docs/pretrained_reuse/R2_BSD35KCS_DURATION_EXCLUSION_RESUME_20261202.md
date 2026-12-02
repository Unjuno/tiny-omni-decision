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

## Partial signal-quality audit

The reusable CPU-only content audit is `scripts/pretrained_reuse/audit_bsd35kcs_audio_content.py`; two tests cover signal statistics and a fail-closed manifest-size mismatch. It reports, but does not remove or relabel, quiet, zero-heavy, or near-full-scale examples. Ruff and the focused acquisition/content tests pass (12 total).

Snapshot receipt: `D:\\CodexArtifacts\\pretrained-reuse-r2-local\\bsd35kcs-audio-content-qc-attempt-07-snapshot-01.json`, SHA-256 `19968a40f1c9e503a183b061eaf029b0543d2651f1ed1980385773d2f59f3d07`. The snapshot covers manifest SHA-256 `aa12c3987ff89d2a868d4018e5068c12bbc8881efef5795cd808ec564e5eb8cd` and 1,283 acquired rows: all WAVs decoded in mono/44.1 kHz/16-bit format; exact declared-hash duplicate excess was zero; duration median 4.89s (p05 0.41s; p95 30s); normalized-RMS median 0.0591; five files exceeded 10% near-full-scale samples. The five strongest are short `is-e` kick samples whose pinned metadata titles/tags describe bass/kick drums and synthesized/electronic samples, so the waveform amplitude alone is not grounds for exclusion. The lowest-RMS examples are described as quiet bees/rain ambience, also consistent with their broad environmental labels.

The snapshot contains 22 classes and 132 uploaders; the largest uploader contributes 683 rows. Because this is an acquisition-order prefix, these counts are not representative of the complete corpus and cannot be used to set training weights or exclusions. At 22:51 JST the live run had advanced to 1,379 verified media plus one explicit duration exclusion (1,380 processed); the snapshot intentionally retains its earlier manifest hash. The full corpus still needs exact/near-duplicate and uploader-fold validation, followed by a blinded-to-train-fields label-quality audit before any model fit.

The shape-consistent, portable content-audit implementation was then applied
to a second live snapshot. Receipt:
`D:\\CodexArtifacts\\pretrained-reuse-r2-local\\bsd35kcs-audio-content-qc-attempt-07-snapshot-02.json`, SHA-256 `9ec195555c95071580a16f9bd63591bc85e3081b3b70f2bbc567d893ee6eff33`.
It covers 1,467 manifest rows (manifest SHA-256
`cf307820f66fe0ba2160624bba29c74f3ab5ed2f0d97d9cb1c4cb2211b7c81ec`): all
decoded, 22 classes, 132 uploaders, largest prefix uploader group 867, and
zero duplicate declared-hash excess. The same five `is-e` kick samples account
for the >10% near-full-scale flag; the acquisition-order prefix still omits
one of the 23 classes. This confirms the code is reusable and the amplitude
tails are stable for those clips, but the prefix cannot establish global data
quality or class/group balance. At 22:55 JST the run was at 1,515 verified
media plus one explicit duration exclusion (1,516 processed); it remains live.

## Data-integrity follow-up (2026-12-02 23:14 JST)

The content-audit tool previously trusted each manifest's declared media SHA
while checking file size and decoding the WAV. It now hashes each actual WAV
and fails closed if the payload differs from the manifest; its receipt reports
the count of payload hashes verified. A regression test covers same-size
payload corruption. The four focused BSD35k-CS acquisition, metadata, content,
and completed-corpus validator test modules pass (23 tests), and Ruff passes.
This code-only check was not run on the active acquisition directory because
that media manifest is still changing. At 23:14 JST, attempt-07 was live at
1,923 completed media plus one explicit duration exclusion (1,924 processed
of 28,590); its manifest SHA-256 was
`e9f555e4fca105aca5332853e605d0221aae7b2dd301929e632ae587edf7d5e7`.

Payload hash integrity is not perceptual deduplication or semantic label
validation. Those remain full-corpus gates after acquisition; the current
sorted prefix is still not representative and is not admitted for fitting.

## Blinded label-review sample frozen (2026-12-02)

Before any fit, a deterministic seed-17 selector now reserves 457 clips from
the pinned metadata-filtered candidate: 20 per class for 22 classes and all
17 uploader groups for `is-w`. It selects one clip per uploader within each
class and excludes the BSD10k development-validation uploader identities.
The selected records are reserved from fitting. This is a preregistered
sampling design only; the audio has not been independently reviewed. The
selection rule, sample hash, tests and reviewer blinding protocol are in
`docs/pretrained_reuse/R2_BSD35KCS_LABEL_AUDIT_SAMPLING_20261202.md`.

## Latest live acquisition sample (2026-12-02 23:56 JST)

PID 1644 remained live in attempt-07. At 23:56:51 it had completed 2,723
media records and recorded one explicit duration exclusion (2,724 processed
IDs total); decoded bytes were 2,527,282,768 and status was `IN_PROGRESS`.
Four observations 20 seconds apart measured completed-record increments of
8, 8, and 0, averaging about 0.266 records/second over the 60-second span.
That short, bursty sample implies roughly 27 hours for the remaining selected
IDs at a constant row rate, but this is only a rough estimate: file sizes,
network stalls and retries vary. The process was left running. No checkpoint,
model, feature extraction, or paid compute was used. The full-corpus
duplicate, group-split, and audio-only label gates remain open.
