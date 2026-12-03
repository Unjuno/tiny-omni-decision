# CMU-MOSEI multimodal source quality screen — 2026-12-03

## Disposition

CMU-MOSEI is a strong **data-scale research lead** for a narrow audiovisual
sentiment/emotion Decision task, but it is **NOT ADMITTED FOR FITTING**. The
official lab page reports more than 23,500 utterances and more than 1,000
YouTube speakers with language, audio, video, sentiment, and emotion data. The
paper refines this to 23,453 utterances, 3,228 videos, 1,000 channel-based
speaker proxies, and ratings from three crowd annotators per utterance. The
same paper explicitly describes speaker identity as a proxy for channel
count. Current SDK splits are video-ID sets, which do not by themselves
establish speaker-disjoint evaluation.

Most importantly, the official sources do not establish rights for commercial
use of the dataset or source YouTube media. The SDK repository's MIT license
covers its software; an official issue asking whether CMU-MOSEI itself permits
commercial use remains unanswered. No data or processed-feature archive was
downloaded, no access condition was accepted, and no model/GPU/evaluation was
used.

## Pinned official references

- Dataset description: CMU Multimodal Machine Learning Lab,
  [CMU-MOSEI Dataset](https://multicomp.cs.cmu.edu/resources/cmu-mosei-dataset/),
  checked 2026-12-03. It describes the available modalities, sentiment and
  emotion annotations, and directs users to the SDK for download.
- Official SDK repository: `CMU-MultiComp-Lab/CMU-MultimodalSDK`, `main` at
  `4f2eadcd7e7b9e20e83b868cdad385b41830285c` (2023-12-04). Its pinned README
  documents downloads, video-ID-level train/validation/test sets, and
  modalities. The SDK code's MIT license does not grant data rights.
- Official unresolved rights question:
  [CMU-MOSEI license? issue #15](https://github.com/CMU-MultiComp-Lab/CMU-MultimodalSDK/issues/15),
  opened 2024-03-18 asking where the dataset license is and whether commercial
  use is allowed. No maintainer answer was present at review time.
- Dataset paper: Zadeh et al.,
  [Multimodal Language Analysis in the Wild](https://aclanthology.org/P18-1208/).
  It reports 23,453 utterances from 3,228 videos and 1,000 channel-derived
  speaker identities; it states that identity is proxied by channel, and that
  each sentence received three crowd annotations for sentiment and six
  emotions.

## Data-quality implications

- The corpus supports matched language-only, audio-only, video-only, and
  fused experiments, but outputs are crowd-rated sentiment/emotion labels,
  not general world-state decisions. Any result must remain task-specific.
- `video_id` grouping prevents segments from the same video crossing folds,
  but speaker identity is described as a YouTube-channel proxy and the SDK
  split documentation only guarantees video separation. A future split must
  close all available channel/speaker groups and disclose unresolved identity
  ambiguity.
- Sentiment has seven ordinal levels and each of six emotion channels has
  intensity 0–3. Preserve these target semantics and crowd disagreement; do
  not convert labels to a simpler binary task after seeing scores.
- The official paper used 5,000 candidate videos, manually inspected them with
  14 expert judges, and retained 3,228. This is useful data-curation evidence,
  but not an independent audit of the current feature archive's rights,
  identity grouping, or label quality.
- Raw media originated on YouTube. The source page's public availability and
  SDK accessibility are not proof that a model product may train on, retain,
  or redistribute those media or derived features.

## Next gate

Do not fetch the archive or fit a model until CMU provides authoritative
dataset-use terms covering the intended model-training and product use,
including the status of source media and processed features. If those terms
are clarified, freeze a speaker/channel-grouped development split and audit
source/video identity overlap before Path A. Do not use the SDK's video split
alone as evidence of unseen-speaker generalization.
