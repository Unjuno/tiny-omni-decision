# ANCHOR source/task screen — 2026-12-09

## Decision

`REVIEW_NOT_ADMITTED` for product-directed fitting or evaluation. ANCHOR is a
recent, evidence-oriented audio-visual QA candidate, but its annotation
license is non-commercial and no-derivatives, the released videos retain
separate upstream rights, and this export declares no train/validation/test
split. It therefore cannot supply the next product-directed Path A experiment.
No annotation payload, video, model, or GPU was accessed.

## Pinned source and inspected scope

- Hugging Face dataset: `AnchorBenchmark/ANCHORDataset@09dd505db4d620bca4b5e1a404330dd0ebf6094c`.
- Pinned tree and README were inspected through the public Hub metadata/API.
  The tree lists a 15,149,647-byte `data.jsonl`, a 778,703-byte
  `video_metadata.json`, `release_stats.json`, and a retrieval script; those
  payloads were not downloaded or parsed.
- The repository card identifies the annotation license as
  `CC-BY-NC-ND-4.0`. Its own README states that original videos retain their
  upstream licenses and access conditions.
- Paper: arXiv `2610.22964`, submitted 2026-10-16 and accepted at NeurIPS 2026.

## Task and data fit

The release reports 2,319 video records and 8,272 QA entries. Its source table
includes 10 `Unknown` records and groups entries from AVQA, Animal-Bench,
COIN, Ego4D, LVBench, MAVERIX, MovieChat, THUMOS-14, and Video-MME. The export
preserves QA and evidence-trace fields, but the card says machine-assisted
traces may be wrong, spatial annotations are absent from this export, and no
train/validation/test assignment is declared. QA rows are not uniformly
supplied-choice decisions.

The paper reports a human-refined test subset of 224 videos / 975 QA pairs.
On that already published subset, removing video reduced answer accuracy by
38.4–41.8 percentage points, while removing audio reduced it by 4.2–5.6
points. This is useful evidence that audio can be complementary, but does not
show that both modalities are necessary for a predeclared product task. The
test subset is already observed in the paper and cannot be used as a new blind
audit.

## Admission gates

1. The annotation license does not allow a commercial/product-directed path;
   do not train the product candidate on these annotations.
2. Upstream video rights and access are separate and unresolved by the
   annotation grant; do not retrieve media on the strength of the Hub card.
3. No source-grouped train/validation split is declared in the released files.
4. The option-choice contract and both-input necessity are not established for
   the whole release; answer accuracy alone is insufficient.
5. The published test subset is exposed and remains ineligible as a blind
   evaluation.

No annotation or media payload was downloaded, no account or access agreement
was used, and no model, GPU, training, validation, or sealed audit was used.
This metadata and paper screen does not admit ANCHOR or establish model
quality.

## Sources

- [Pinned Hub card](https://huggingface.co/datasets/AnchorBenchmark/ANCHORDataset/tree/09dd505db4d620bca4b5e1a404330dd0ebf6094c)
- [ANCHOR paper](https://arxiv.org/abs/2610.22964)
