# STAIRS26 / DCASE 2026 audiovisual task source screen — 2026-12-04

## Decision

**Do not use STAIRS26 for new architecture selection or quality claims.** It is a promising audio/video auxiliary-supervision task, but it reuses STARSS23 recordings and split identities already used in this repository's development experiments. Its DCASE development test partition is not a new blind set for this project. The release can be reconsidered as training-only auxiliary supervision only if a separate, genuinely independent evaluation cohort is admitted first.

## Pinned source and rights

- Official Zenodo record: [STAIRS26, record 18171005](https://zenodo.org/records/18171005), DOI `10.5281/zenodo.18171005`, published 2026-04-01.
- Official DCASE 2026 Task 3 description: [Semantic Acoustic Imaging for Sound Event Localization and Detection](https://dcase.community/challenge2026/task-semantic-acoustic-imaging-for-sound-event-localization-and-detection-from-spatial-audio-and-audiovisual-scenes).
- Zenodo API metadata SHA-256: `934851d20445ac5f52a954f3bdebe80b2c12f972be06c63aaff3f005f8a9801e`.
- The Zenodo record and its `LICENSE` file identify MIT. The exact publisher file sizes and MD5s are in the machine-readable receipt.
- The release comprises 25,040,345,245 bytes of 32-channel development audio and 3,643,241,017 bytes of derived acoustic-map labels. It does not include the corresponding video; the DCASE task instructs users to pair it with STARSS23 video.

No audio, video, label archive, pretrained checkpoint, or model output was downloaded or opened for this screen. Only the small Zenodo API metadata response was saved outside Git. No model, feature extraction, fitting, GPU, or evaluation was used.

## Task and target quality

STAIRS26 defines dense semantic acoustic imaging: for each frame, predict class-aware spatial acoustic maps. The official record states that its maps are generated from 32-channel audio using proximal-gradient estimation; frame indices and the 13 event classes inherit STARSS23 metadata. This is algorithmically derived spatial supervision, not a new set of human-adjudicated object boxes or option labels.

DCASE Track B expects 4-channel audio plus matching video at inference. This could supervise a small spatial/temporal auxiliary head in a future shared-latent model. It does not directly measure calibrated probabilities over supplied Decision options, so it cannot replace the product Decision task battery.

## Exposure and split integrity

The DCASE page states that STAIRS26 retains STARSS23 filenames and splits and requires pairing with the original STARSS23 audio/video. Its development set has 168 recordings; 12 training recordings have no 360-degree video. The DCASE evaluation set consists of 79 clips reused from the previous task and is released without labels or 32-channel audio.

This repository already used the STARSS23 development media: 78 paired recordings were assigned to 49 train, 8 calibration, and 21 validation recordings across six rooms. The 21-recording validation contains only two rooms and has been exposed. The fixed audio/video readout scored audio-only `0.89969` versus joint AV `0.86180` Accuracy; NLL was `0.27039` versus `0.32901`. The exact protocol and result are in [the STARSS23 split report](R2_STARSS23_SPLITS_20261011.md) and [comparison report](R2_STARSS23_COMPARISON_20261011.md).

Because the 2026 source reuses these recording identities, the new label format does not restore independence. Frame counts, acoustic-map pixels, or event instances must not be treated as independent validation groups. The DCASE development test is not an untouched audit for this project.

## Disposition

Keep STAIRS26 as a possible **training-only auxiliary task**, not a quality-selection dataset. Before using it, freeze a new held-out recording/source cohort with independent room/site groups, verify the exact audio/video join and missing-video pattern, and evaluate against both audio-only and video-only controls plus mismatched-video and timing-offset controls. Retain a separate option-probability task to test the actual Decision product. Until that exists, do not download the 28.7 GB release or start a model run.

Machine-readable receipt: `manifests/pretrained_reuse/stairs26-source-screen-20261204.json`.
