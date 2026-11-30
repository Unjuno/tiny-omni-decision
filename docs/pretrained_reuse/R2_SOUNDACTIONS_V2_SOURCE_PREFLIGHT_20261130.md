# SoundActions v2 source and label preflight — 2026-11-30

## Disposition

`VERIFIED_METADATA_AND_LABELS; NARROW_AV_DEVELOPMENT_CANDIDATE; NOT_ADMITTED_FOR_PRODUCT_QUALITY`.
This is the strongest new synchronized audio/video label source found in this
refresh: it is openly licensed, has 365 real sound-action recordings and three
independent human ratings per item. It remains a single-recordist collection
with moderate annotator agreement, and the audio/video modalities' separate
contributions are not established by this preflight. Official media transfers
returned HTTP 403, so no audio or video was acquired and no model was run.

## Pinned official source and rights

- [Zenodo record, version 2](https://zenodo.org/records/23971067), DOI
  `10.5281/zenodo.23971067`, publisher record ID `23971067`, published
  2026-11-05.
- The publisher's version-2 README and `LICENSE.txt` declare CC BY 4.0 for the
  dataset. Preserve creator attribution and indicate adaptations. This screen
  does not extend that grant to unrelated copies of source media.
- The publisher states that one author recorded one action each day throughout
  2022, with the same phone/microphone setup. This gives 365 distinct
  recording-level items, but only one recordist and recording viewpoint; it
  cannot establish generalization across people or recording setups.
- The revised v2 video archive retains the phone's roughly 60 fps timing
  rather than the v1 25 fps resampling. The publisher identifies one damaged
  camera take (item 030) for which v1's 25 fps file is retained.
- [The associated peer-reviewed paper](https://doi.org/10.5334/tismir.223)
  reports five-fold experiments on this same public set and a modality-imbalance
  effect. Any new results on these records are therefore development evidence,
  not blind evaluation.

## Data and label integrity

Only `README.md`, `overview.csv`, `statistics.json`, `SHA256SUMS.txt`,
`LICENSE.txt`, and the 58 KB labels ZIP were downloaded. All six Zenodo MD5
checksums matched. The archive paths were inspected before extraction; only
the seven annotation/correction files were extracted outside Git. The audit
never opened the publisher's media archives.

The local CPU audit reads the three raw annotator files directly and
reconstructs the majority label and largest agreement count for every item.
It verifies 365 contiguous item IDs, unique audio/video/still filenames,
positive durations, and exact agreement between raw votes, the corrected
master file, the overview, and publisher aggregate statistics:

| Label/agreement result | Items |
|---|---:|
| Impulsive majority | 126 |
| Iterative majority | 125 |
| Sustained majority | 83 |
| No majority (`unknown`) | 31 |
| Three raters agree | 158 |
| Two raters agree | 176 |
| Three distinct votes | 31 |
| Items with 3 / 2 non-abstaining votes | 359 / 6 |

The publisher reports free-marginal multi-rater kappa `0.46`. In the raw files,
pairwise agreement is 51.8% (186/359 comparable votes), 64.1% (234/365), and
64.1% (230/359), excluding each rater's abstentions from the relevant
denominator. The no-majority value means
disagreement; it is not a fourth perceptual sound category. A future option
scorer should retain the three vote counts as a soft target over the three
perception categories and record abstentions separately, rather than turn
disagreement into a supposedly true `unknown` class.

The version-2 `label-corrections.csv` documents 39 corrected cells across 35
items. Reconstructed raw-rater majorities match the corrected master and
overview on all 365 items (zero mismatches). This is an important reason to
pin v2 and avoid the pre-August-2026 OSF consensus copies the publisher flags
as erroneous.

## Task fit and remaining data risks

The primary target is a human-rated descriptor of sound form (impulsive,
sustained, iterative). The raters watched/listened to audiovisual clips, so
the target is not guaranteed to be audio-only or to require video. The paper's
reported modality imbalance makes matched audio-only, video-only, fused,
shuffled-video and missing-input controls essential. A positive fused score
alone would not prove that both streams are useful.

The 365 distinct recordings can support an internal clip-held-out diagnostic,
but one recordist is not 365 independent people. Repeated actions/objects and
the fixed capture setup may also carry across any clip split. There is no
publisher test partition, and the authors already ran five-fold model
selection on the full set. It cannot support a blind or high-confidence
product-quality claim. Its 31/365 no-majority labels and moderate agreement
also make 95–98% agreement accuracy an unjustified target for this task.

## Media transfer attempt

The official API advertises `sound-actions-audio.zip` (325,905,634 bytes,
MD5 `61a43a32e1ea8a69399a82ef7e25bcec`) and `sound-actions-video.zip`
(1,877,548,445 bytes, MD5 `300fd4c64d367482bbbff59ab6b1d1ca`). Three bounded
4 MiB Range probes at the start, middle and end of each archive each returned
HTTP 403 with a 763-byte body and no `Content-Range`. No throughput estimate is
valid. No media bytes were retained, no alternate mirror was tried, and no
access gate was bypassed. Probe receipts remain outside Git at:

- `D:\CodexArtifacts\pretrained-reuse-r2\soundactions-transfer-20261130-attempt-01\range-speed-probes.json`
  (video probe SHA-256
  `71aa0d00f25e7e7c7cc17b9d5af5d788b46866108b483132adb4537ddf12e24e`).
- `D:\CodexArtifacts\pretrained-reuse-r2\soundactions-transfer-20261130-attempt-02\range-speed-probes.json`
  (audio probe SHA-256
  `9e3d6482fdeede203bf32176e445a299360b78e4f4366d55afcfce0ad4f1bde43`).

## Reproduction artifacts and conclusion

- Audit code: `scripts/pretrained_reuse/audit_soundactions_source.py`.
- Regression tests: `tests/test_audit_soundactions_source.py` (6 passed).
- Local input and receipt directory:
  `D:\CodexArtifacts\pretrained-reuse-r2\soundactions-source-screen-20261130-attempt-01\`.
- Authoritative attempt-03 machine audit SHA-256:
  `D:\CodexArtifacts\pretrained-reuse-r2\soundactions-source-screen-20261130-attempt-03\label-audit-attempt-03.json`
  — `572ae477867aca920aa14cba423b3dc5bd39b68c487fab6d7e8e1d1197080f78`.
- No training, media decoding, GPU use, test selection, or sealed-audit access
  occurred.

Decision: retain SoundActions v2 as a promising, narrow AV research candidate;
do not use it to claim general multimodal Decision quality. Revisit model work
only after an ordinary official transfer path is available and a clip-grouped
protocol with soft human-vote targets and input-necessity controls is frozen.
