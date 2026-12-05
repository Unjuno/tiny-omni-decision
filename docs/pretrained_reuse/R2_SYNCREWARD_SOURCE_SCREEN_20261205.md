# SyncReward-Data source screen — 2026-12-05

## Decision

`NOT_ADMITTED_FOR_PRODUCT_DIRECTED_FIT`; retain as a promising, narrow
audio/video synchronization decision candidate pending source-specific output
rights and a fresh group split. This source has a directly relevant human
judgment signal and substantial clip count, so it is worth a focused follow-up.
It does not establish general multimodal decision quality. No media, benchmark
rows, or benchmark labels were downloaded or opened, and no model was trained.

## Pinned source and artifact evidence

- Publisher dataset: [Guan123/SyncReward-Data](https://huggingface.co/datasets/Guan123/SyncReward-Data)
- Audited Hub revision: `a7904b6d5901563ce4aad55d5daad4e601c58630`.
- The publisher's `SHA256SUMS` at that revision reports:
  - `annotations/annotations_80k.jsonl`: `7253908d4926e345384272aac67d81322ab5a6b64e3eeefdbfc803a7bbe49229`
  - `splits/stage2_train.jsonl`: `83110d69b536012a759a5998a34d0c9aa0b9f03b15958923e68bf6985ca81e0e`
  - `splits/stage2_val.jsonl`: `0bb59d9c5a78475a939c00be69586946db04a2ea9bd5ae411571828c8f1c4149`
  - `bench/syncreward_bench.jsonl`: `9ed8b8f38d7ac3711aaa8911f753aa558a042a4f72e3a8a461c066a105e67993`
  - `videos/index.jsonl`: `adcb714b61a1c14722878d2ce4bf8590170568cdd083009fbdcb01ca6024fb30`
- The dataset card declares Apache-2.0 for annotations, manifests, and scripts.
  It explicitly says the generated videos remain subject to each generator's
  own terms. The outer dataset license therefore does not clear video use.
- Source-side repository: [WeChatCV/SyncReward](https://github.com/WeChatCV/SyncReward),
  which describes the project as an audiovisual synchronization reward model.
  Repository code licensing does not independently grant rights to the clips.

## Data and task quality

The pinned card describes 80,001 human ratings over 57,099 generated AV clips,
from five anonymized raters and eight generators. There are 54,463 Stage-2
training clips and 1,636 validation clips. Targets represent whether the audio
is related to the visible scene and, when related, synchronization quality on
a 0–2 scale. This could support a narrow decision such as selecting the better
synchronized candidate among clips for the same prompt, after a valid
prompt-grouped split and task conversion are verified.

The rating density is sparse: 38,695 clips have one rating, 14,379 have two,
3,578 have three, 421 have four, and only 26 have five. Most individual clip
targets are therefore based on very few human judgments. This limits the
strength of a per-clip quality claim despite the large row count.

The published split is disjoint by `(prompt UID, generator)`, not by prompt
UID. The same prompt can occur in multiple splits through different
generators, so the published train/validation split does not meet the project's
strict source-group separation rule. A new split could group all generator
variants by prompt, but it must be built only after checking the complete
eligible training metadata and source rights. The 1,000-clip benchmark is not
opened. The card says 183 of its clips came from validation and contributed to
released checkpoint selection; do not use it as blind evaluation.

## Rights and acquisition blockers

The dataset card lists eight generator families (daVinci, Kling, LTX-2.3,
MOVA, NAVA, Ovi, Seedance, and Veo 3) and says each generator's terms apply to
its outputs. Those terms and the provenance of the generator-created media
must be checked individually before any clip is used. The official LTX-2
Community License file at revision
`a95ab856bf29407b6b066ede0abe1846050db56c` defines models trained on LTX-2
outputs as derivatives and includes use-based restrictions. In particular,
it contains a restriction on commercial use of outputs to train other ML
models. The LTX-2.3 subset therefore cannot be assumed usable for this
product-directed training path from the dataset card alone. No subset is
admitted based on the Apache annotation license.

The media archive is 213.2 GB. It was not acquired: the concurrent BSD35k-CS
audio acquisition is still active, and no rights-cleared generator subset has
been established. No new GPU or cloud work was started.

## Follow-up gates

1. Check exact output/data terms for each generator and their effective dates;
   only retain a generator subset if product-directed model training is clearly
   permitted and source provenance is adequate.
2. If any subset clears rights, inventory only its train/validation metadata,
   group all variants by prompt UID, verify split and label support, and retain
   the public benchmark untouched.
3. Define a task-matched Decision conversion and baseline before feature
   extraction. Compare audio-only, video-only, and paired AV on the same
   prompt-grouped examples.
4. Do not treat synchronization selection as evidence for text/image/audio/video
   general-purpose accuracy.

## Source references

- [Pinned dataset card revision](https://huggingface.co/datasets/Guan123/SyncReward-Data/tree/a7904b6d5901563ce4aad55d5daad4e601c58630)
- [Pinned dataset README](https://huggingface.co/datasets/Guan123/SyncReward-Data/blob/a7904b6d5901563ce4aad55d5daad4e601c58630/README.md)
- [Official SyncReward repository](https://github.com/WeChatCV/SyncReward)
- [Official LTX-2.3 license at pinned revision](https://github.com/Lightricks/LTX-2/blob/a95ab856bf29407b6b066ede0abe1846050db56c/LICENSE-2)
