# AV-Skills source gate — 2026-12-02

## Disposition

`NOT_ADMITTED_FOR_PRODUCT_DIRECTED_FIT_OR_QUALITY_SELECTION`.

AV-Skills is a high-volume audio-video instruction corpus, but its published
terms restrict the dataset and derivative works to non-commercial research.
That alone disqualifies it for this product-directed model. Separately, its
2,862,653 conversation rows are not 2,862,653 independent recordings; the
release mixes source datasets and open-internet videos, does not establish
independent participant/session groups, offers a single train config, and
describes generated/transformed annotations. Underlying media keep their own
source terms. The corpus is also open-ended instruction/caption data rather
than supplied-option Decision labels. Do not download or train on it for this
goal.

## Pinned source and what was inspected

- Hugging Face dataset repository: `nvidia/av-skills`.
- Dataset revision: `4429e34ee80f4fe13de31b5c8def4d86c4f0daa2`.
- API metadata `lastModified`: `2026-07-22T18:11:06Z`; 25 repository files.
- API response SHA-256:
  `8cde8c5e9d0422c03fb1cbc8031b3ed041633dfd684d466e4d5a6250ea1b0416`.
- Pinned README SHA-256:
  `419b232a30a3249edcecf4715769fb9a4c09a490a53529cc9afb41e9777c7111`.
- Pinned NVIDIA OneWay Noncommercial license DOCX SHA-256:
  `16953209132ffe98ac132bd6764b2de1b2a64cb970ca76442c5fa678a0d8c98`.
- Read only the Hugging Face API metadata, pinned README, and linked license
  file. The web page exposed brief train examples in its card preview; no bulk
  annotation shard, media, model, feature cache, validation/test payload, or
  sealed audit was downloaded or opened.
- External snapshots are preserved at
  `D:\CodexArtifacts\pretrained-reuse-r2-local\av-skills-source-screen-20261202\`.
  Nothing was added to Git except this small report and receipt.

The pinned card reports 2,862,653 conversations: 2,839,035 AV-Skills rows and
23,618 AV-Think rows. The sources listed include Ego4D, MMTrail, MovieClips,
MiraData, and open-internet videos. It explicitly says media may not be
redistributed, source terms vary, and generated captions/QA/reasoning may
contain hallucinations or timing/modality-attribution errors. The card exposes
one `train` configuration and no independent validation split. Row counts
therefore cannot establish unique video count, source independence, label
accuracy, or generalization.

## License and task fit

The card declares `license: other` and links
[NVIDIA OneWay Noncommercial License](https://huggingface.co/datasets/nvidia/av-skills/blob/4429e34ee80f4fe13de31b5c8def4d86c4f0daa2/licenses/NVIDIA-OneWay-Noncommercial-License_22Mar2022-research.docx).
Section 3.3 limits the Work and derivative works to non-commercial research;
the NVIDIA affiliate exception does not apply to this project. The repository
license cannot override the separate source-media terms.

The release could support audio-video captioning or open-ended QA research, but
it does not provide calibrated probabilities over caller-supplied options. Its
synthetic/open-ended task structure would require a new target-construction and
shortcut audit. No such conversion was attempted because the license already
fails the product-use gate.

## Decision and next data action

Do not use AV-Skills as a shortcut to inflate the training-row count. Continue
the search for human-verified labels, auditable source groups, compatible
training rights, and a task whose answer genuinely depends on the intended
input streams. Require the source-level admission checklist in
[R2 data-quality priority](R2_DATA_QUALITY_PRIORITY_20261202.md) before any
large download, feature extraction, or fit.

No model, GPU, training, quality score, or paid compute was used. This source
screen does not change existing checkpoints, metrics, data, or product goals.

## Sources

- [Pinned AV-Skills dataset card](https://huggingface.co/datasets/nvidia/av-skills/tree/4429e34ee80f4fe13de31b5c8def4d86c4f0daa2).
- [Pinned non-commercial license](https://huggingface.co/datasets/nvidia/av-skills/blob/4429e34ee80f4fe13de31b5c8def4d86c4f0daa2/licenses/NVIDIA-OneWay-Noncommercial-License_22Mar2022-research.docx).
- [AV-Skills paper](https://arxiv.org/abs/2607.16107).
