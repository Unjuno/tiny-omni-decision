# EMMA / Delfys data-first source audit — 2026-12-07

## Decision

`REVIEW_NOT_ADMITTED_FOR_PATH_A_FIT`. EMMA is a strong conceptual example of
the proposed time-aware shared representation with distinct physical-output
losses. Its current public data evidence is too small and insufficiently
reconciled to support a Path A fit intended to make reliable quality claims.
Do not use an architecture result on this source as evidence of broad
multimodal Decision capability.

This was a public metadata and paper/code screen. No dataset payload,
`parameters.json`, annotations, media, model weights, hidden labels, or sealed
audit were opened or downloaded. No model, GPU, or training run was used.

## Pinned source facts

- Official EMMA code repository: `ImpactLabASU/EMMA-CVPR2026`, main revision
  `06971b6d948b75f2f404a58a917385a1bf8375f9` as observed on 2026-12-07.
- Code declares MIT in its `LICENSE`; that license does not by itself establish
  rights to every referenced dataset or third-party video.
- Kaggle canonical source: `jaswar/physical-parameter-prediction`, current
  version 11 in the public search API, last updated 2024-11-13. Kaggle lists
  the dataset as MIT. Keep attribution and verify the source-level scope before
  any downstream redistribution.
- A deterministic SHA-256 over sorted `(path, bytes)` rows from the public
  Kaggle file-list API is
  `80d04fb5df8956477a08e28d9ae0c5381b1afac8f910f9a3be76f6214655687a`.
  The rows were sorted by path, serialized as compact UTF-8 JSON without a
  byte-order mark, and hashed. This pins the metadata inventory, not media
  bytes.

## Data coverage and inconsistencies

The paginated public file-list API returned 181 entries: 180 MP4 files and one
5,302-byte `output_selected/parameters.json`. The MP4 inventory contains 90
`video.mp4` recordings and 90 `masks.mp4` recordings. It has six experiment
folders (`dropped_ball`, `free_fall`, `led`, `pendulum`, `sliding_block`,
`torricelli`) with 15 recordings per folder. Each folder subdivides into three
parameter/configuration settings with five numbered recordings per setting.
The inventory totals 916,207,881 bytes.

This does not reconcile with the EMMA paper/README's stated 75 Delfys videos
across five standard systems. The Kaggle search API reports 739,921,248 bytes
for the same source, 176,286,633 fewer bytes than the sum of the paginated
file-list entries. The dataset description calls the label file parameter
“estimation”; the paper describes manual physical parameter estimates as
ground truth. The exact mapping between these counts, recording repeats, and
parameter labels is not established by public metadata alone. Do not resolve
these differences by assuming that the extra folder or five repeats are
independent.

Only five recorded repeats exist in each observed system/configuration cell.
No official split IDs, subject/recording-session identity, or split-generation
code was established in this screen. Randomly splitting individual videos
could put repeats from the same physical setup in both train and evaluation.
A usable pilot would first need a group key and a split at least by
system/configuration/setup, then disclose that the number of held-out groups
is small. Metadata does not let us determine whether numbered repeats are
independent acquisitions or near-duplicates.

## Fit to the requested objective

EMMA's official README describes video/audio/chart signals feeding a
continuous-time Liquid Time-Constant network and a physics-constrained ODE
loss. This is relevant precedent for temporal latent-state modeling and
different physical prediction targets. The published benchmark includes
parameter estimation on video. The README's rover/drone video and audio samples
are separate externally hosted examples; the pinned Kaggle inventory contains
only MP4 video/mask files and one parameter JSON. It is not a synchronized
audio/video dataset. The source therefore cannot test audio-video complement,
speech, image understanding, text-conditioned decisions, or calibrated
probabilities over supplied options.

Its most defensible future use is a narrow physical-parameter regression
diagnostic after the count, group, target, and lineage issues are resolved. It
may compare frozen pretrained temporal features with a small task readout and
multiple physical targets, but it cannot serve as the project's multi-task
quality benchmark or justify a general claim. Because the data gate is not
passed, no branch/ensemble/cross-attention expansion is justified from this
source yet.

## API snapshot

- Official code repository: <https://github.com/ImpactLabASU/EMMA-CVPR2026>
- Official CVPR paper: <https://openaccess.thecvf.com/content/CVPR2026/html/Shaikh_EMMA_Extracting_Multiple_physical_parameters_from_Multimodal_Data_CVPR_2026_paper.html>
- Kaggle dataset page: <https://www.kaggle.com/datasets/jaswar/physical-parameter-prediction>
- Kaggle public file inventory endpoint:
  `https://www.kaggle.com/api/v1/datasets/list/jaswar/physical-parameter-prediction`
- Kaggle public search endpoint:
  `https://www.kaggle.com/api/v1/datasets/list?search=Physical%20Parameter%20Prediction`

No data was transferred. The smaller metadata inventory indicates a payload
under 1 GB, but storage fit is not a quality or split-integrity pass.
