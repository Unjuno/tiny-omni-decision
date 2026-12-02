# AVQA metadata-only source preflight — 2026-12-02

## Decision

`NOT_ADMITTED_FOR_PRODUCT_DIRECTED_PATH`.

AVQA is unusually relevant to the user's emphasis on data quality: its official
description distinguishes `View`, `Sound`, and `Both` question relations, uses
four-choice questions, and says QA annotations were manually produced. The
source page identifies the underlying unit as a YouTube video, enabling a
video-grouped split in principle. These properties make it a useful design
reference for matched visual-only, audio-only, and fused tests.

The official license statement limits copying to personal/classroom use,
prohibits profit or commercial advantage, and requires permission for broader
redistribution. That does not clear this product-directed model work. The
source videos are VGG-Sound/YouTube assets, whose rights are separate from the
annotation page. No download, access request, annotation, split payload, or
media was opened. No fit or evaluation was run.

## What the metadata establishes—and does not

- Publisher page: <https://mn.cs.tsinghua.edu.cn/avqa/> (checked 2026-12-02;
  the page does not expose an immutable dataset revision).
- The page says raw clips are sourced from VGG-Sound and lists YouTube IDs,
  timestamps, and train/test assignment.
- Annotation fields include four choices, answer index, `question_relation`
  (`View`, `Sound`, `Both`), and question type.
- The publisher describes the annotation process as fully manual.
- Independent validation-group counts, class support by video, normalized
  content overlap, and current source-media availability were not verified.
- The AVQA paper itself notes that many prior video-QA datasets can be solved
  using vision alone; therefore a `Both` tag should still be verified by
  matched modality-ablation baselines before it is treated as proof of fusion
  necessity.

## Implication for the data strategy

This source supports the right *measurement design*—human-written targets,
explicit modality relation, video-level grouping, and modality ablations—but
cannot be admitted under its published use terms. Do not treat its reported
benchmark performance as evidence for this model or use its annotations to
train. Continue seeking product-compatible, rights-cleared data with the same
quality properties. Distinct output losses are useful only after each target
and its independent group support pass the data gates.

Metadata-only screen; no payload, model, GPU, sealed audit, or training data
was accessed.

## Primary sources

- [Official AVQA dataset page](https://mn.cs.tsinghua.edu.cn/avqa/)
- [AVQA paper](https://doi.org/10.1145/3503161.3548291)
