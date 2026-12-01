# MUSIC-AVQA source/task gate — 2026-12-01

## Decision

**`REVIEW_NOT_ADMITTED_FOR_PRODUCT_DIRECTED_FIT_OR_EVALUATION`.** MUSIC-AVQA
has a useful audiovisual task shape and substantial question volume, but the
available source record does not establish product-compatible rights for the
dataset and its third-party video assets. No annotation archive, video, audio,
feature file, train/validation/test label, or model output was downloaded or
opened. Do not use it on the product-directed path unless rights for both the
annotations and underlying media are clarified.

## Pinned metadata inspected

- Official code repository: `GeWu-Lab/MUSIC-AVQA`, observed `HEAD`
  `cc8809514a2ee3d7ae81a3021c15e7c0679170d7`.
- Pinned `README.md` Git blob: `d9e23c16ce0ac3cec9ace9dd0c0683f424c3d871`
  (9,469 bytes).
- Pinned `LICENSE` Git blob: `725be984065c163d26416d73149449c765be3692`
  (1,065 bytes).
- Official project page was fetched 2026-12-01; captured response body was
  70,578 UTF-8 bytes, SHA-256
  `b424c209cfdd6c8097cbdce87abd9f25cb8bd1417ead7eff36a332316ea04e4d`.
- Official paper: Li et al., *Learning to Answer Questions in Dynamic
  Audio-Visual Scenarios*, CVPR 2022, arXiv:2203.14072.

The repository README's license section says GPL-3.0, while the root `LICENSE`
file is MIT. Neither document clearly grants commercial rights to the
annotation collection or the referenced audiovisual recordings. The official
project page describes the dataset as publicly available **for research
purposes** and offers raw video through third-party drives. A later scholarly
dataset description identifies the dataset materials as CC BY-NC 4.0. This
conflict and scope ambiguity are enough to keep the candidate out of the
product path; the GitHub code license cannot be treated as a dataset or media
license.

## Task and data-quality promise

The official README reports 45,867 question-answer pairs over 9,288 videos,
150+ hours, 9 question types, 33 question templates, 42 answer values, and
three modality scenarios. The homepage describes audio, visual, and
audio-visual questions focused on sounds produced by visible objects. It says
annotators choose video/performance attributes and question templates, the
system generates a question, and annotators judge and answer it. This gives a
promising route to bounded option decisions, but template construction creates
a need for text-only/answer-prior controls and content-group splits.

The three modality categories do not establish that every AV question needs
both inputs. If rights are clarified, inspect the pinned annotations first,
retain only predeclared AV-linked task types, group every question by the
underlying `video_id`, check cross-video source duplicates, and freeze
audio-only, video-only, text-only, shuffled/mismatched-input and both-input
controls before fitting. The source mixes real and synthetic videos; their
provenance and any split/source identity relation must be audited separately.

The current metadata-only screen did not inspect question rows, answer
distributions, exact split files, per-video source IDs, annotator agreements,
or identity/near-duplicate overlap. Therefore it makes no claim about label
quality, group independence, or achieved Decision accuracy.

## Reproduction receipt

The machine-readable receipt is
[`music-avqa-source-gate-20261201.json`](../../manifests/pretrained_reuse/music-avqa-source-gate-20261201.json).
No model, feature extraction, training, GPU, paid compute, or protected split
was used. This candidate does not close the R2-M both-input-required data gate.

## Sources

- [Official project page](https://gewu-lab.github.io/MUSIC-AVQA/)
- [Pinned official repository README](https://github.com/GeWu-Lab/MUSIC-AVQA/blob/cc8809514a2ee3d7ae81a3021c15e7c0679170d7/README.md)
- [Pinned repository LICENSE file](https://github.com/GeWu-Lab/MUSIC-AVQA/blob/cc8809514a2ee3d7ae81a3021c15e7c0679170d7/LICENSE)
- [Original CVPR 2022 paper](https://arxiv.org/abs/2203.14072)
- [Later scholarly source identifying CC BY-NC 4.0 for MUSIC-AVQA](https://aclanthology.org/2026.eacl-long.94.pdf)
