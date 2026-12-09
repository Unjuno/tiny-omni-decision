# PACS physical audiovisual source screen — 2026-12-09

## Disposition

`REVIEW_NOT_ADMITTED`. PACS is unusually close to the physical-world,
audio-visual reasoning objective, but the pinned public source does not
establish product-use rights for the video/audio assets. Do not download,
extract, fit, or evaluate PACS media for this project unless the rights holders
provide a clear grant covering the intended model development and evaluation.

The benchmark's reported human performance and audio/video model results make
it a useful *task-design reference*. They are not evidence about this
repository's model or a reason to treat the dataset as product-cleared.

## Pinned source and hashes

- Official repository: `samuelyu2002/PACS`.
- Observed `main` revision via `git ls-remote` on 2026-12-09:
  `cca89114f8121f69130c71b2926225a3e9f6d36b`.
- README SHA-256:
  `bff63b7651f85d2bc05ca877bb1da6a19cd66fcdec20805866074409ad8c1f6a`.
- LICENSE SHA-256:
  `151002c4275673b8f4b7ab35b31424d43d852b516d1ed3fb3298e7aca369ae54`.
- `dataset/scripts/download.py` SHA-256:
  `828181e012217afb89908de2637c18f4f0db0638d7b5fe2daf7691837e8c4c98`.
- The three pinned text files were fetched from raw URLs at this exact commit
  and hashed in memory. No repository clone or dataset content was downloaded.

## Task and data-quality fit

The ECCV paper abstract reports 13,400 question-answer pairs, 1,377 unique
physical commonsense questions, and 1,526 videos. The official README reports
multiple conditions: question+video, question+audio, and audio-video systems.
Its displayed mean results include late fusion at 55.0% with audio versus
52.5% without audio, and CLIP/AudioCLIP at 60.0% versus 56.3%; the README
reports majority at 50.4%. These published results suggest audio may help
some tasks, but the small differences do not establish that both streams are
necessary on a particular item or that the task transfers to the intended
Decision model.

The dataset is video-grouped at best: 13,400 questions are not 13,400
independent examples, and the paper's 1,526-video count is the more relevant
upper bound before grouping by original YouTube source, duplicate clip, and
question/template family. We did not inspect annotations or split rows, so
split integrity, semantic correctness, shortcut strength, and unique-source
counts remain `UNKNOWN`.

## Rights and acquisition review

The pinned repository contains an MIT `LICENSE`, but it grants rights to the
repository's defined “Software”; the public README does not state a dataset or
underlying-media license. The pinned downloader reads YouTube IDs from
`youtube_info.json` and fetches 720p videos from YouTube before extracting
clips. Therefore the repository's software license does not establish rights
to copy/use each source video for product model development. No asset-level
grant or rights ledger was verified. Treat the media rights as unresolved.

The official dataset is hosted as a Google Drive folder and reconstructed
from source media; it is not an annotation-only release whose terms alone can
be assumed to clear the videos. No download or access request was made.

## Admission gates

1. Obtain item/source-specific rights that explicitly permit the intended
   commercial model development and evaluation; repository MIT is
   insufficient.
2. If rights are resolved, pin the annotation archive and audit question,
   answer, option, and original-video joins without opening a sealed split.
3. Build train/validation groups by source video and upstream YouTube identity,
   then check normalized-question/content and media overlap.
4. Predeclare a supplied-option physical reasoning task and test question-only,
   video-only, audio-only, paired, shuffled, missing, and counterfactual
   controls. Measure both-input necessity per task rather than relying on the
   paper's aggregate fusion delta.
5. Only then consider a bounded frozen-feature Path A probe.

## Access boundary

This was a metadata/code/paper screen only. No PACS annotations, source video,
audio, model, checkpoint, GPU, validation, test, or sealed data were accessed.
No PACS files or legacy work were changed.

## Primary sources

- [Pinned repository README](https://github.com/samuelyu2002/PACS/blob/cca89114f8121f69130c71b2926225a3e9f6d36b/README.md)
- [Pinned repository LICENSE](https://github.com/samuelyu2002/PACS/blob/cca89114f8121f69130c71b2926225a3e9f6d36b/LICENSE)
- [Pinned downloader](https://github.com/samuelyu2002/PACS/blob/cca89114f8121f69130c71b/dataset/scripts/download.py)
- [ECCV paper](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/5310_ECCV_2022_paper.php)

The GitHub MIT license covers repository software; the download path resolves
videos from YouTube IDs, and no independent asset-level rights determination
was made in this screen.
