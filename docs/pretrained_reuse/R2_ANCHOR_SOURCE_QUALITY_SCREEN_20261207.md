# R2 ANCHOR source and data-quality screen — 2026-12-07

## Disposition

`QUALITY_PROMISING; NOT_ADMITTED_FOR_PRODUCT_TRAINING_OR_EVALUATION`.

ANCHOR is worth tracking as a research benchmark because it links audio-visual
answers to temporal and spatial evidence. The project reports 2,319 videos and
8,272 QA pairs, including a 975-pair human-refined subset over 224 videos.
However, this is not evidence that all 975 answer labels were independently
re-adjudicated: the described human process corrects evidence spans, boxes,
and reasoning, while the page says some evaluation uses model judges. The
release aggregates nine upstream datasets, has no declared train/validation/
test assignment in its data card, and does not include all spatial annotations.
No annotation payload, media, model, or evaluation split was accessed.

## Pinned source metadata

Read-only Hugging Face dataset metadata reported revision
`09dd505db4d620bca4b5e1a404330dd0ebf6094c`, last modified 2026-10-26, public
and not gated, with `cc-by-nc-nd-4.0` in its machine-readable card metadata.
This pins the release metadata reviewed; no large or example payload files
were fetched. The project page and card below are linked at that revision.

## Quality and task evidence

- The benchmark's core aim is to connect answers with audio, time spans and
  visual evidence, which aligns well with testing whether a model uses the
  right cues rather than only matching answer text.
- Its 975 human-refined QA pairs are the strongest quality signal found in
  this screen, but they cover only 224 videos. The published workflow starts
  from curated upstream QA, generates reasoning/evidence proposals with
  models, then uses 26 participants to refine evidence spans, boxes and
  reasoning. The available description does not establish independent
  correctness annotation for every answer or inter-annotator agreement.
- Questions mix multiple-choice and open-ended formats. The release does not
  provide a frozen source-grouped split, and its 2,319 records come from nine
  source datasets. Source-level deduplication and group-disjoint split
  construction would be mandatory before any permitted research evaluation.
- The authors report audio-only cue removal causes the largest accuracy drop
  in their evaluated systems, but these are benchmark paper results, not
  evidence for our model or its exact task subset.
- The dataset card says machine-assisted traces may be incorrect or mismatched
  and that original media remain under upstream licenses/access conditions.

## Rights and handling

The annotation release is marked CC BY-NC-ND 4.0. Underlying videos retain
their upstream terms and access requirements. This screen does not treat that
annotation license as permission for product-directed model training or
redistribution, and it does not attempt a legal interpretation or accept any
upstream terms. No files were downloaded or opened. Do not admit ANCHOR to the
product training/evaluation corpus without separate, explicit rights that
cover the intended use and each source component.

## Decision

Do not use ANCHOR to train or select the product model under the currently
documented terms. Preserve it as a benchmark-design reference: temporal/spatial
evidence links and cue-removal controls are useful quality ideas. It does not
justify new model branches, a claim of both-input necessity for our model, or a
quality claim based on its published numbers. Continue searching for an
independently grouped, rights-cleared source with auditable labels and a
Decision-compatible target.

## Primary sources

- [ANCHOR project overview](https://anchorbenchmark.github.io/)
- [ANCHOR dataset card at pinned revision `09dd505db4d620bca4b5e1a404330dd0ebf6094c`](https://huggingface.co/datasets/AnchorBenchmark/ANCHORDataset/blob/09dd505db4d620bca4b5e1a404330dd0ebf6094c/README.md)
- [Pinned dataset license file](https://huggingface.co/datasets/AnchorBenchmark/ANCHORDataset/blob/09dd505db4d620bca4b5e1a404330dd0ebf6094c/LICENSE.txt)
- [ANCHOR paper](https://arxiv.org/abs/2610.22964)

