# BSD35k-CS full-corpus acquisition continuation — 2026-12-05

## Launch record

The previous full-corpus output, `bsd35kcs-audio-allowlisted-train-20261202-attempt-07`, was found with `status: IN_PROGRESS`, 15,508 processed rows, 15,455 audio files, and 53 duration exclusions. Its acquisition process was absent at the time of this check; the reason it stopped is unknown. The previous output was preserved unchanged.

The repository's resume verifier checks that the source is an incomplete deterministic prefix, then verifies every included record's metadata, file size, SHA-256, decoded WAV shape, exclusion membership, and exact audio-directory membership. Attempt 08 was launched from that verified prefix into a new output directory. Its `resumed_from_manifest_sha256` matches attempt 07's manifest hash.

| Field | Value |
|---|---|
| Source code commit | `2def3ff0d1b2fe4cc0b6601fd9072625a35ad680` |
| Command | `python scripts/pretrained_reuse/acquire_bsd35kcs_licensed_audio.py <bsd35k metadata.zip> <bsd10k metadata.zip> --output <attempt-08> --resume-from <attempt-07>` |
| New output | `D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-audio-allowlisted-train-20261202-attempt-08` |
| Preserved resume source | `D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-audio-allowlisted-train-20261202-attempt-07` |
| Process start | 2026-12-05 09:35:16 Asia/Tokyo |
| PID at launch | `11472` |
| Selected eligible rows | 28,590 |
| Selected uncompressed media bytes | 39,759,953,682 |
| Selected-ID-set SHA-256 | `49fe387534754a61ece6713bedd4af9965c820de984fec6194231bcb97fd80cf` |
| Resume manifest SHA-256 | `d84a26161ab82ffbb6241d8c243cfccbffb23df3fd602596280343c233464b4f` |
| D: free before launch | 77,380,104,192 bytes |
| GPU / paid compute | Not used |

The exact source archive remains the pinned Zenodo BSD35k-CS audio archive (`MD5 d47968c99ad4e93a081f380b2d273acd`). The selection remains the existing allowlisted training-only set. This is an acquisition task, not model training, validation selection, or sealed evaluation.

## Observed state

At 2026-12-05 09:54:49 Asia/Tokyo, PID `11472` was running and attempt 08 reported `IN_PROGRESS`, 15,548 of 28,590 processed rows, 15,495 included audio files, and 53 duration exclusions. D: had 72,057,180,160 bytes free at that observation. Progress metadata is written by the acquisition process as records are handled; the run is not complete or validated yet.

Three short follow-up intervals were sampled from 09:59:34 to 10:02:47: progress moved from 15,604 to 15,636 rows (32 rows / 193 seconds, about 9.95 rows per minute). At the last observation the process was live, `IN_PROGRESS`, with 15,583 included files and 53 duration exclusions. A constant-rate extrapolation for the remaining 12,954 rows is about 21.7 hours; this is a rough planning estimate from a short and variable interval, not a completion promise. Do not restart or intervene based on this estimate.

The initial resume phase verified and copied all 15,455 existing audio files (21,623,994,846 bytes) into the new output. New rows then began arriving from the pinned archive. No files in attempt 07, the frozen review subset, or any model/checkpoint directory were changed.

## Next gates

1. Confirm attempt 08 reaches terminal `COMPLETE`; if its process disappears, preserve the output and inspect its logs and manifest before any further resume.
2. Run `validate_bsd35kcs_audio_corpus.py` against the pinned metadata archives and the full selected-ID set. Keep every duration exclusion explicit.
3. Recheck media identities, uploader/source grouping, duplicate hashes, class support, and train/validation separation before admitting any fitting data.
4. The 453-item blind label package is still awaiting two independent human reviewers. Its four duration exclusions are documented; do not call its label audit complete or admit the corpus from package creation alone.
5. Even a passed audio gate does not establish the synchronized multi-output data needed for modality-specific speech, vision, movement, or latent-prediction losses. Keep the proposed multi-head/shared-latent design as a later, separately controlled experiment until those task labels and independent groups pass R2.

