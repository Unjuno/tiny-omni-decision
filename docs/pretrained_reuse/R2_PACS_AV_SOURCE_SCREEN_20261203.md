# PACS audio-video source and rights screen — 2026-12-03

## Disposition

`NOT_ADMITTED_FOR_PRODUCT_DIRECTED_FIT_OR_SELECTION`. PACS is unusually close
to the project's intended decision interface: a natural-language physical
commonsense question, two object candidates, and a binary choice, with each
candidate represented by video and corresponding audio. The source authors'
datasheet, however, explicitly says PACS is for research and should not be used
to train systems deployed in the real world. It also says the video copyright
belongs to YouTube and the channels that uploaded it, while expressing the
authors' fair-use belief rather than providing a rights grant. The repository's
MIT LICENSE applies to code and does not resolve those video rights. Therefore
this source is not admitted for the product-directed goal.

## Pinned scope and evidence

- GitHub repository: [`samuelyu2002/PACS`](https://github.com/samuelyu2002/PACS)
  at code revision `cca89114f8121f69130c71b2926225a3e9f6d36b` (queried
  2026-12-03; commit date 2022-12-20).
- The pinned README points to a Google Drive dataset folder and documents the
  authors' baseline results. The repository has a top-level MIT LICENSE. No
  dataset-specific commercial license was found in the inspected files.
- The pinned download script retrieves full YouTube videos using YouTube IDs,
  then trims clips locally. It does not establish rights beyond the public
  source URL.
- The paper describes 1,526 object clips and 13,400 questions, split by object
  videos into 11,044 train, 1,192 validation, and 1,164 test instances. Each
  decision compares two candidate clips. These counts and task properties are
  publisher-reported, not independently verified from dataset rows.
- The paper reports a human score of 96.3% with audio versus 90.5% without;
  the best listed model result is 70.1% with audio versus 68.4% without. These
  are source-reported research results, not measurements of this project.
- The authors state that clips were split so video clips do not overlap across
  splits and reuse is explicit by video ID/question. Whether different clips
  from the same parent YouTube recording cross splits was not checked because
  annotation JSON was not opened.

Primary references:

- [Pinned repository README](https://github.com/samuelyu2002/PACS/blob/cca89114f8121f69130c71b2926225a3e9f6d36b/README.md)
- [Pinned repository LICENSE](https://github.com/samuelyu2002/PACS/blob/cca89114f8121f69130c71b2926225a3e9f6d36b/LICENSE)
- [PACS paper and datasheet](https://arxiv.org/abs/2203.11130)

## Data-access boundary

Only the README, LICENSE, and `dataset/scripts/download.py` were downloaded
from the pinned GitHub revision to the external metadata directory listed in
the receipt. The repository tree API was used for filenames and byte sizes;
no annotation JSON content was opened. In particular, no train, validation,
or test annotation rows were downloaded; the test labels were not inspected.
No Google Drive link was opened, no YouTube media were fetched, and no access
or license agreement was accepted. No model, GPU, training, inference, or
sealed evaluation was used.

## Relevance to architecture work

If separate audio/video encoders, a shared cross-attention latent, and
task-specific physical-reasoning outputs are tested later on rights-cleared
data, PACS provides a well-matched task design reference. Its task does not
provide action demonstration trajectories or robot state, so it cannot test
motion/state heads or closed-loop output feedback. Keep the repository's
methodological idea separate from any use of its restricted media or labels.

The next product-directed step is to find or collect a rights-cleared
audio-video task with candidate-choice or outcome labels, preserving parent
recording groups across splits and measuring audio/video necessity against
matched unimodal baselines.
