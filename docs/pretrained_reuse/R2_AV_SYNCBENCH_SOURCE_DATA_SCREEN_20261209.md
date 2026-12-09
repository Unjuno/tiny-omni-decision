# AV-SyncBench source and data-quality screen — 2026-12-09

## Decision

`REVIEW_NOT_ADMITTED`. AV-SyncBench is a strong *evaluation-only lead* for a
narrow audio-video synchronization Decision: it compares original pairs with
controlled temporal or sound-semantic perturbations, and the authors report
manual review of each retained clip by at least three annotators. It is not
admitted for training or evaluation yet. The public project does not establish
rights for the underlying creator media, a stable public dataset revision or
license, parent-source grouping, or overlap with the project's pretrained
encoders. The official reproduction is a 68.19 GB seven-part download. Do not
download or fit this source until rights and identity checks pass.

## Pinned public evidence

- Paper: AV-SyncBench, arXiv `2607.00726`, submitted 2026-07-01; Interspeech
  2026, DOI `10.21437/Interspeech.2026-2177`.
- Official code repository: `Duck-Boss/AV-SyncBench@82e13536074377b71a51d81b2f5559a43cf4a122`.
- The official project page currently redirects from
  `fgt7t6g.github.io/AV-SyncBench` to `duck-boss.github.io/AV-SyncBench`.
- The paper reports 3,269 in-the-wild clips and 38,390 generated challenge
  samples in 10 scenarios. It reports a two-stage curation: Gemini filtering,
  then five human annotators, with each retained video independently reviewed
  by at least three for visible source and temporal alignment. The report does
  not provide inter-annotator agreement or per-clip review records in the
  inspected public documentation.
- The official repository describes the benchmark as evaluation with no model
  training or fine-tuning. Its reproduction requires 68.19 GB across seven
  ModelScope parts. The official repository says dataset media can retain
  original creator rights and does not claim those rights are sublicensed.
- The linked Hugging Face repository is currently empty and is not treated as
  the source of the dataset. The official ModelScope page was not retrievable
  through the available read-only web interface, so an immutable ModelScope
  revision, file inventory, and license were not verified.

## Task and data-quality fit

- Candidate Decision: for each source video, determine whether its original
  audio is better matched to its video than a paired audio variant with a
  controlled timing perturbation or voice/instrument timbre replacement.
  This provides a deterministic pairwise target within the benchmark's narrow
  synchronization task, not general video/audio QA or calibrated multi-option
  reasoning across unrelated tasks.
- Temporal challenges include global offset, local jitter, and global speed
  change; semantic challenges include voice timbre and instrument timbre.
  These labels are created by controlled transformations, reducing ambiguity
  in the target definition. The paper also notes that generative edits may
  introduce acoustic differences beyond the intended semantic factor.
- The independent unit is the original video/source, not each transformed
  pair. The public summary does not document a publisher train/validation/test
  split or uploader/source IDs. Any future analysis must group all variants by
  original source video and account for possible shared creator/source identity.
- The task can test whether a system compares synchronized audio-video pairs;
  it does not by itself prove that a product Decision uses both modalities.
  Future controls must include audio-only, video-only, wrong-pair, time-shift,
  semantic-change, and missing-input conditions under a frozen protocol.
- The benchmark's paper-reported model scores are reference results, not
  evidence for this project's frozen encoders or Decision runtime. No quality
  score was computed for the project model.

## Admission gates

1. Verify the exact ModelScope dataset revision, part inventory, per-part hash
   and authoritative license/terms before acquiring bytes. Resolve whether the
   original online media owners permit model evaluation and derived result
   reporting; do not infer this from the repository's code license.
2. Obtain parent-source identifiers or another auditable source grouping for
   the 3,269 originals and check duplicates/leakage against all project data
   and relevant encoder pretraining where possible.
3. Freeze an evaluation protocol with source-video-clustered uncertainty and
   the unimodal, wrong-pair, shifted, edited-audio, and missing-input controls.
4. Confirm local storage and pinned runtime compatibility only after gates 1–3
   pass. The current benchmark's official full reproduction is 68.19 GB.

## Access boundary and sources

This was a public-documentation and repository-metadata screen only. No
ModelScope file inventory/API, dataset row, media, model, GPU, or paid compute
was accessed.

- [Pinned official code repository](https://github.com/Duck-Boss/AV-SyncBench/tree/82e13536074377b71a51d81b2f5559a43cf4a122)
- [Official project page](https://duck-boss.github.io/AV-SyncBench/)
- [Interspeech 2026 paper](https://arxiv.org/abs/2607.00726)
- [Officially linked but empty Hugging Face repository](https://huggingface.co/datasets/coming245/AV-SyncBench)
