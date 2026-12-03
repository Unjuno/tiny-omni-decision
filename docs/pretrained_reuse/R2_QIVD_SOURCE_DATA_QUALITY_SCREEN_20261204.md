# Qualcomm Interactive Video Dataset source/data-quality screen — 2026-12-04

## Disposition

`NOT_ADMITTED_PRODUCT_DIRECTED_FIT`. QIVD is an attractive annotation-design
reference: the official page describes short videos, human-generated spoken
questions and answers, answer timestamps, and 13 reasoning categories. The
license and task coverage do not support this project’s product-directed
multimodal training objective, so no dataset file or annotation payload was
downloaded.

## Pinned source evidence

- Official page: <https://www.qualcomm.com/developer/software/qualcomm-interactive-video-dataset-qivd>.
- Official Data License Agreement – Research Use (dated 2025-03-24):
  <https://www.qualcomm.com/content/dam/qcomm-martech/dm-assets/documents/qvid-dataset-research-license-mar-27-2025.pdf>.
- Local metadata copies are outside Git under
  `D:\CodexArtifacts\pretrained-reuse-r2-local\qivd-source-screen-20261204-attempt-01\`.
- Page HTML: 17,842 bytes, SHA-256
  `EEAA355859CB0ED67D70F9D49C66D6BE16ABEE7A27526DFF467734C6B18049B6`.
- License PDF: 166,211 bytes, SHA-256
  `3759FEACEBA7B5C73336388B342622D8CB5C46283D5E8F41D0662A50BE200128`.

The official page states that the release has 2,900 video items, an average
length of 5.10 seconds, 13 semantic categories, and crowdsourced videos with
non-expert annotations followed by quality checks. It describes human-generated
questions/answers and answer timestamps. The category table assigns 22 items to
the Audio-Visual category. The same page separately reports 1,661 total
questions, while the category counts sum to 2,900; this discrepancy is
unresolved. The page does not establish independent participant/source-video
group counts or a group-disjoint development split.

## Rights and data-quality decision

The official license grants internal processing and use of results solely for
non-profit research and explicitly excludes commercial use. It also states
that Qualcomm does not warrant third-party rights in dataset contents. That
does not fit the repository’s product-directed objective without a separate
written grant covering the intended use. No agreement was accepted, no
publisher was contacted, and no personal information was submitted.

The 22 Audio-Visual examples are inadequate for evaluating whether both audio
and video are needed; the larger category totals mostly cover visual reasoning.
The total-question/count mismatch and missing independent group evidence are
additional unresolved data gates. Do not infer split independence from the
number of videos or from the publisher’s general crowdsourcing statement.

## Access scope

Only the official dataset description and official license PDF were read and
hashed. Dataset media, annotations, download files, model, GPU, and sealed
evaluation were not accessed. No training or evaluation was run. Machine
receipt: `manifests/pretrained_reuse/qivd-source-data-quality-screen-20261204.json`.

## Sources

- Qualcomm’s [official dataset description](https://www.qualcomm.com/developer/software/qualcomm-interactive-video-dataset-qivd)
  (publisher claims on size, categories, annotation, and research-only use).
- Qualcomm’s [official research-use license](https://www.qualcomm.com/content/dam/qcomm-martech/dm-assets/documents/qvid-dataset-research-license-mar-27-2025.pdf)
  (non-profit research scope, commercial-use exclusion, and third-party-rights disclaimer).
