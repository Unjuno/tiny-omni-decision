# MotorSense source and data-quality screen — 2026-12-07

## Disposition

`REVIEW_NOT_ADMITTED_FOR_PATH_A_FIT`. MotorSense is a promising narrow
video + EMG/IMU source for temporal action recognition and hand-contact
prediction, but it does not currently pass the rights, independent-group, or
evaluation-leakage gates for this product-directed study. Do not fit on it or
load its released MotorSense checkpoints until the exact dataset and model
terms are available and the group/split contract is resolved.

This is a metadata and documentation screen. The hub's small public TRAIN
preview rendered example rows in the browser; no validation rows were read and
no labels were analyzed. No annotation file, split file, media, signal stream,
checkpoint payload, or model was downloaded or opened; no features, training,
or evaluation were run.

## Pinned sources and scope

- Hugging Face dataset revision: `3fec7844694f692a11d2818735aec535a001b7f7`.
- Dataset card SHA-256: `c91d2cd304d6861576bb688f567c84820951857fd278fa3d8df005e099425f2e` (4,269 bytes).
- Official code repository revision: `536180c611834ae81a8dea14716896284057da77`.
- `docs/DATA.md` SHA-256: `932ba7d47a95a9721f96318ef75ea1bd0889ae081cde3e26d942e049512925bc` (7,226 bytes).
- The entire paginated Hub tree was enumerated by metadata only: 45 pages,
  1,864 files, 376 directories, 370 recording directories, and
  885,215,118,517 declared file bytes. This resolves the apparent 122-recording
  / 491.6 GB discrepancy from a single unpaginated listing: the complete tree
  is consistent with the project's 370 recordings and roughly 0.9 TB claim.
- Two checkpoint entries are listed by metadata only: Hiera-B
  `5917ce8ae33ca8fd8d17db4883069a9673a76b80c908196b23268703c56a63d3`
  (216,323,988 bytes) and ResNet-50
  `e70e1db8d9c90ab65464a65e4a2219128882b26093671d08a3523e3264dae39e`
  (112,674,294 bytes). These are advertised payload SHA-256 values, not local
  verification; neither checkpoint was downloaded or loaded.

## Data shape and target provenance

The pinned card and `docs/DATA.md` describe 370 recordings (18 Aria Gen 1, 19
Aria Gen 2, and 333 head-mounted smartphone) totaling 70.4 hours. The project
page and paper instead claim 100 hours; the paper assigns 68 hours to
smartphone recordings while `docs/DATA.md` says 38.4 hours. The recording
counts agree, but 29.6 hours remain unexplained. The project/paper description
also mentions audio; the dataset card's released-file schema lists video,
EMG/IMU, timestamps, hand boxes, annotations, and checkpoints, but no audio
payload. Audio therefore is not admitted as a usable input modality from this
release.

There are two distinct downstream target families:

- Verb/noun action segments on 85 recordings. The pinned `docs/DATA.md` says
  the train split has 3,584 segments across 65 recordings and validation has
  1,625 across 20 recordings. The publisher says Aria participants may have
  one or two recordings held out while those same participants also occur in
  training; smartphone sessions are split by recording, but participant
  identities are not attributed. This supports at most recording-held-out
  evaluation, not verified participant-held-out generalization.
- Per-hand contact intervals on 57 smartphone recordings: 45 train recordings
  (2,424 contact and 1,367 no-contact intervals) and 12 validation recordings
  (564 contact and 345 no-contact intervals). Those validation recordings are
  described as the smartphone validation recordings of the action split. The
  labels are dense hand-mesh contacts, not supplied-option Decision targets.

The project page reports 10,418 action segments and 9,400 contact intervals,
while the pinned card/paper/data documentation reports 5,209 and 4,700. The
counts differ by exactly a factor of two and may reflect per-hand expansion,
but the counting unit has not been reconciled from annotation rows. Keep both
published counts distinct until a permitted TRAIN-only annotation audit can
verify the convention.

Most critically, the pinned data documentation says the released MotorSense
pretraining uses **all recordings**, including action/contact validation
recordings, without their labels. A MotorSense-pretrained checkpoint therefore
has already seen validation media/signals. It cannot support a clean held-out
generalization claim on those same recordings. Any future screen would need a
separately licensed encoder with documented non-overlap, or a train-only
pretraining recipe and a genuinely independent group split.

## Rights and privacy

The dataset card declares `license: other`; it does not provide the exact
license text. The paper says the release has research-use terms in its
appendix and alongside the assets, but those terms were not present in the
pinned public card or the inspected `docs/DATA.md`. The paper reports written
consent for research use and public release, IRB coverage, and de-identification;
these are valuable provenance safeguards, but do not supply the missing
redistribution, commercial-use, or model-weight terms. The repository's MIT
license applies to code, not automatically to dataset records or checkpoint
weights. Keep all three scopes separate and unresolved.

The project page/paper claim audio is recorded, while the released card's file
layout does not enumerate an audio stream. The card also warns that frames are
not face-blurred, whereas the paper describes a de-identification protocol.
These differences, together with the unresolved 100 h versus 70.4 h total,
require release-level clarification before handling media.

## Fit decision

The data are conceptually useful for testing separate action and contact
objectives over video and sensor inputs, but the present evidence does not
justify implementing the proposed multi-head/shared-latent fit. The current
gates are:

1. Obtain the exact dataset and checkpoint terms; confirm they permit the
   intended model training and resulting model distribution.
2. Establish an identity-safe split. Aria participants cross action train/val;
   smartphone participant identities are unavailable, so recording-disjoint
   must not be relabeled subject-disjoint.
3. Resolve the per-hand versus per-segment count convention and verify labels
   on an authorized TRAIN-only sample, including annotation consistency,
   support, duplicates, and missing/invalid intervals.
4. Avoid validation media exposure from the supplied MotorSense-pretrained
   checkpoints, and freeze a separate group-held-out audit before model
   selection.
5. If admitted, compare video-only, sensor-only, and paired-input baselines
   on the same recordings before testing task-specific heads or cross-attention.

No conclusion about 95–98% product quality follows from the paper's reported
downstream benchmarks. The dataset is a narrow activity/contact research
source, not a general text/image/audio/video Decision benchmark.

## Sources

- [Official project page](https://www.cs.umd.edu/~edessale/motorsense/)
- [NeurIPS 2026 paper](https://arxiv.org/html/2610.41127v1)
- [Pinned Hugging Face dataset revision](https://huggingface.co/datasets/edessa/motorsense/tree/3fec7844694f692a11d2818735aec535a001b7f7)
- [Pinned data documentation](https://github.com/edess442/MotorSense/blob/536180c611834ae81a8dea14716896284057da77/docs/DATA.md)
- [Pinned code repository](https://github.com/edess442/MotorSense/tree/536180c611834ae81a8dea14716896284057da77)
