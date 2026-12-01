# AV-Skills source and task screen — 2026-12-01

## Disposition

`REVIEW_NOT_ADMITTED_FOR_PRODUCT_DIRECTED_FIT`. AV-Skills is unusually close
to the proposed multi-branch, temporal audio-video direction: its release
describes captioning and QA tasks, time-grounded AV reasoning, and multiple
task labels. However, the pinned dataset card explicitly places the release
under NVIDIA's OneWay Noncommercial License, and the source media retain
separate upstream terms. It is not eligible for this product-directed path.
No data shards, captions, media, checkpoints, or task examples were opened or
downloaded. No access terms were accepted; no model or GPU was used.

## Pinned metadata reviewed

- Hugging Face dataset: `nvidia/av-skills`, revision
  `4429e34ee80f4fe13de31b5c8def4d86c4f0daa2` (2026-12-01).
- Official dataset card: <https://huggingface.co/datasets/nvidia/av-skills/tree/4429e34ee80f4fe13de31b5c8def4d86c4f0daa2>.
- Associated paper: [Audio-Visual Flamingo: Open Audio-Visual Intelligence
  for Long and Complex Videos](https://arxiv.org/abs/2607.16107), submitted
  2026-07-17.
- Card reports 2,862,653 conversation rows: 2,839,035 AV-Skills rows and
  23,618 AV-Think rows, with 29 original task labels. It lists only a `train`
  split in the normalized release. The row count is not a count of independent
  source videos or groups.
- The card names heterogeneous sources including Ego4D, MiraData, MMTrail,
  MovieClips, and open-internet videos; it says media are not necessarily
  redistributed and users must obey each source's terms. A unified source
  revision/license/group manifest, independent group counts, and a clean
  held-out split were not established by this metadata-only screen.

## Relevance to the proposed architecture

The source is structurally useful for studying task-specific output branches
and temporal audio-video supervision. The paper/card describe captions, QA,
temporal reasoning and audio-video alignment objectives. This could inform
separate losses over a shared representation, but it does not by itself define
our required typed-option probability output or prove that both modalities are
needed for each item. The tasks are largely language-generation records, while
the product Decision contract does not require a generative decoder. A high row
count cannot substitute for source-group integrity, label validity, or rights.

The governing card states that the release is subject to NVIDIA's
`OneWay Noncommercial License`; therefore it cannot be used for the current
product-directed fit without a separately authorized rights change. The card
also flags that original videos/audio and source datasets may be governed by
their own terms. Do not fetch the payload or treat the paper's research result
as permission to use the data.

## Decision and next gate

Do not fit or evaluate AV-Skills under the current goal. Continue looking for a
rights-compatible source with (1) synchronized audio and video, (2) valid
Decision labels or option targets, (3) source/scene/person group identities,
(4) a usable independent split, and (5) examples for which both modalities
contribute under matched unimodal and shuffled controls. If future permission
or license terms change, first re-audit the exact source and media rights,
split/group structure, label provenance, and source overlap before opening any
examples.

This screen is metadata-only; it is not a model-quality result and does not
close R2-M or the overall product goal.
