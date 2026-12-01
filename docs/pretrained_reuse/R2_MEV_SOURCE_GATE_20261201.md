# MEV source/task gate — 2026-12-01

## Result

`MultiEventVideo/MEV` is **not admitted** for this product-directed Decision
path. The source has substantial video/event annotation, but the exact pinned
release is video plus generated text/metadata rather than synchronized audio
and video Decision labels. More importantly, the authors license their own
annotations and metadata under CC BY 4.0 while explicitly leaving original
Mixkit, YouTube, and other third-party video rights under source-specific
terms. The repo is labeled `mixed-third-party-licenses`; a general permission
to use all video assets for this product cannot be inferred from the annotation
license.

The release documents 8,016 original videos and 25,262 event segments. Its
sample set contains 226 original videos and 721 events with saved human-review
records, but the card cautions that this does not mean every annotation field
was individually reviewed and that the sample is not random or the experiment
split. Full archives plus extracted media are reported at roughly 450 GB.
Those counts do not establish a clean Decision benchmark: the main task is
long-take multi-event video generation and event-level annotation, with no
audio input path or supplied-option answer contract.

## Protocol and disposition

- Pinned dataset repository `MultiEventVideo/MEV` at commit
  `cae7b543ace360d2ce9cca7a21ff799230abd3b1`.
- Read only the pinned dataset README and LICENSE, plus the official project
  page and NeurIPS paper. No data archive, event labels, video, test split, or
  sealed audit was downloaded or read.
- Do not fetch the 76.3 GB full release or extract the approximately 450 GB
  media package. No training, model inference, or GPU work was performed.
- Reconsider only if each intended video source has compatible documented
  rights, and a non-generative decision task with independent source groups and
  verified labels is established before media access.

## Pinned primary sources

- [Pinned dataset README](https://huggingface.co/datasets/MultiEventVideo/MEV/blob/cae7b543ace360d2ce9cca7a21ff799230abd3b1/README.md)
- [Pinned dataset LICENSE](https://huggingface.co/datasets/MultiEventVideo/MEV/blob/cae7b543ace360d2ce9cca7a21ff799230abd3b1/LICENSE)
- [Official MEV project page](https://mev-dataset.github.io/)
- [NeurIPS 2026 paper](https://arxiv.org/abs/2610.38241)

Machine-readable disposition: [`mev-source-gate-20261201.json`](../../manifests/pretrained_reuse/mev-source-gate-20261201.json).
