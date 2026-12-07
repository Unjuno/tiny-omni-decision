# EasyCom source/task screen (metadata only)

## Decision

`NOT_ADMITTED_FOR_PRODUCT_FITTING`. EasyCom has unusually useful aligned
audio, video, speech, person identity, face/head boxes and pose targets, but the
published dataset license is CC BY-NC 4.0. That excludes the project’s
product-directed model-development path. The release is about 70.8 GB
compressed, while its data contain identifiable conversation audio, faces,
transcripts and participant poses. The inspected README does not establish
participant privacy/publicity rights separately from copyright. No payload was
requested or downloaded.

## Pinned evidence

- Official repository: `facebookresearch/EasyComDataset`, commit
  `91b0ff14d7bc495e984879cf8ef271769c195f4e` (2023-12-04).
- Pinned `README.md` Git blob: `723e8975ce4b6a12b0381a833bd58ce73984f771`.
- Pinned `LICENSE` Git blob: `e395ca3e2cdebf48a6375a3c1022d10caabba7db`.
- Official release: `v1.0.0`, 33 split archive parts, exact aggregate size
  `70,804,612,309` bytes.
- The README documents the release license as Creative Commons Attribution
  Non-Commercial 4.0. It grants reproduction/adaptation only for noncommercial
  purposes and does not itself grant privacy/publicity rights.

## Potential task fit

EasyCom includes six-channel head-mounted audio, egocentric 1920×1080 video,
human-annotated voice activity and transcription, target-of-speech labels,
participant IDs, face/head boxes, and tracked 6-DOF pose. Its recommended split
uses sessions 1/2/3/5/6/7/8/9 for training, 4/12 for validation, and 10/11 for
evaluation. This could support distinct speech, visible-speaker, and pose
outputs for a joint representation experiment. It is only 5h18m of high-quality
recordings; session grouping is the available official grouping, and speaker
disjointness across sessions is not established in the inspected README.

## Scope of inspection

Only the pinned public README, LICENSE, Git metadata, release metadata, and
file-size metadata were inspected. No dataset files, audio, video, faces,
transcripts, or poses were downloaded or decoded. No model, GPU, evaluation
split, or sealed audit was used. This candidate is retained as a research lead
only; revisit only if an explicit grant compatible with product development,
a privacy basis, and a justified storage plan are established.

## Primary sources

- [Pinned source README](https://github.com/facebookresearch/EasyComDataset/blob/91b0ff14d7bc495e984879cf8ef271769c195f4e/README.md)
- [Pinned CC BY-NC 4.0 license](https://github.com/facebookresearch/EasyComDataset/blob/91b0ff14d7bc495e984879cf8ef271769c195f4e/LICENSE)
- [v1.0.0 release and archive parts](https://github.com/facebookresearch/EasyComDataset/releases/tag/v1.0.0)
- [GitHub release metadata API](https://api.github.com/repos/facebookresearch/EasyComDataset/releases/tags/v1.0.0)
