# EgoSound source and data-quality screen — 2026-12-09

## Decision

`REVIEW_NOT_ADMITTED`. EgoSound is topically relevant to synchronized audio/video
reasoning, but the inspected evidence is insufficient for training or a clean
Decision evaluation. The released targets are open-ended QA, not calibrated
option probabilities; the public release exposes a single `train` split; QA
quality relies partly on model generation and GPT-5 judging; and the license
scope for processed media derived from Ego4D and EgoBlind is not established by
the repository's MIT code license. Do not acquire the 38.5 GB media bundle or
fit on this source until these gates are resolved.

## Pinned public metadata and scope

- HF dataset: `grooLegend/EgoSound@06a8a9e493376a5ea0c0eb99da179f248fdb78bd`.
- Official code repository: `groolegend/EgoSound@c2a928c3eaee42470b27badf96127505ed7bbb48`.
- HF API reports the repository as public and ungated, with `license:mit`, one
  `train` split, and 38.5 GB total size. This screen used API/repository metadata
  and public documentation only; no dataset rows, archive bytes, media, or
  annotations were downloaded or opened.
- The publisher reports 7,315 open-ended QA pairs across 900 clips: 4,969 QA
  pairs / 640 clips from EgoBlind and 2,346 / 260 from Ego4D.
- The HF card describes two processed media archives plus JSON annotations.
  Ego4D-derived media remains subject to its upstream access/use terms; the
  inspected EgoSound MIT statement does not document sublicensing or rights
  clearance for either upstream media source. This is unresolved, not a claim
  that the data is necessarily prohibited.

## Data quality and task fit

- The authors describe a pipeline using Qwen2.5-VL, Gemini 2.5, and GPT-4o to
  create captions and QA. Their paper reports a double-validation process and
  human assessment on a sampled 350 QA pairs. This is useful quality evidence,
  but not a row-level correctness audit of the full release.
- The supplied evaluation procedure asks GPT-5 to judge generated free-form
  answers. It does not directly yield a fixed, reproducible probability
  distribution over supplied choices or a deterministic correctness target
  suitable for Accuracy/NLL/Brier/ECE comparison.
- The HF dataset viewer currently fails to parse its only `train` split. A
  viewer failure alone does not establish corruption, but independent schema,
  ID, video-group, and annotation checks cannot be completed from metadata
  alone.
- No publisher-defined train/validation/test partition or sealed evaluation
  protocol was found in the inspected card. Video-level split integrity,
  duplicate clips, question/answer overlap, and source overlap are therefore
  unknown.
- The benchmark has audio-only, video-only, and audio-video reasoning themes,
  but the published task descriptions do not by themselves establish that both
  inputs are necessary for each answer. A valid joint-input study would need
  matched audio-only, video-only, question-only, shuffled/counterfactual input
  controls and source-grouped splits.

## Admission gates

1. Obtain authoritative permission terms covering processed EgoBlind and
   Ego4D media, annotations, and model training; do not infer this from the
   code repository's MIT license or the HF metadata tag.
2. Inspect the pinned annotation schema and publisher split/group IDs without
   opening any sealed evaluation material; establish deterministic
   video/source-disjoint train and validation cohorts and content-overlap
   checks.
3. Have an auditable target contract for supplied-option Decision probabilities
   and evidence that the chosen task requires audio, video, or both.
4. Validate target correctness and option quality on a defined sample with
   transparent human-review protocol before fitting.
5. Revisit storage only after the metadata and rights gates pass; the full
   release is 38.5 GB, so no full download is justified at this stage.

## Access boundary and sources

No dataset payload, media, model, GPU, sealed test data, or paid compute was
used. This is a metadata/documentation screen, not a quality evaluation.

- [Official EgoSound project page](https://groolegend.github.io/EgoSound/)
- [Pinned HF dataset snapshot](https://huggingface.co/datasets/grooLegend/EgoSound/tree/06a8a9e493376a5ea0c0eb99da179f248fdb78bd)
- [Pinned official code repository](https://github.com/groolegend/EgoSound/tree/c2a928c3eaee42470b27badf96127505ed7bbb48)
- [CVPR 2026 paper](https://openaccess.thecvf.com/content/CVPR2026/papers/Zhu_EgoSound_Benchmarking_Sound_Understanding_in_Egocentric_Videos_CVPR_2026_paper.pdf)
