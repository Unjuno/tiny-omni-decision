# Additional AVQA source screen — 2026-12-03

## Disposition

No source below is admitted for product-directed training or selection. The
screens were read-only: no annotations, labels, videos, media features, or test
examples were downloaded or opened. This is a license/split-role screen, not a
quality evaluation.

| Source | Task/data fit | Blocking evidence | Decision |
|---|---|---|---|
| RVG-Bench, revision `d2f9126109a8945283a0f722ef5a540f81636287` | Audio-video temporal grounding, 1,890 questions / 1,255 videos; `required_modality` is provided. | The only published split is `test`. Annotation terms are CC BY-NC-SA 4.0, while source video/audio retain upstream rights; the listed sources include non-commercial and academic-only terms. | Do not train or tune. Keep only as a potential external evaluation lead if source rights and one-time blind use are later cleared. |
| Valor32k-AVQA v2, revision `1b916bd15c19302f319ee6dd1206c7555bb19d76` | 225,487 QA rows; train/validation/test annotation splits, four options and a modality field; 49,663 rows are tagged audio-visual. | The author card says “Research use only”; train/validation source videos are not redistributed in this release, and third-party source-media rights remain separate. The questions are open-ended QA converted into multiple-choice fields in this release, so target quality and modality necessity still require audit. | Do not use for product-directed training or tuning. No access request or media acquisition. |
| Tsinghua AVQA | Manually annotated four-choice QA; rows expose `question_relation` (`View`, `Sound`, `Both`) and train/test labels. | The official page's license permits personal/classroom copies and prohibits copies for profit/commercial advantage; source videos are VGG-Sound YouTube clips with source-specific rights. | Do not use for product-directed training. Its task schema is a useful protocol reference only. |

The results reinforce the current data bottleneck: dataset scale and AV tags do
not establish usable rights, independent splits, verified labels, or true
two-input necessity. Do not replace these gates with generated pairing or
automatic caption labels. Continue with rights-cleared sources and the already
prepared Greatest Hits human-observability review; do not start a new fit from
these screened sources.

## Pinned primary sources

- RVG-Bench card and terms at the observed current revision:
  <https://huggingface.co/datasets/fyrisk159/RVG-Bench/tree/d2f9126109a8945283a0f722ef5a540f81636287>
- Valor32k-AVQA v2 author card at the observed current revision:
  <https://huggingface.co/datasets/inesriahi/valor32k-avqa-v2/tree/1b916bd15c19302f319ee6dd1206c7555bb19d76>
- Tsinghua AVQA official dataset page and license:
  <https://mn.cs.tsinghua.edu.cn/avqa/>

Revision check: `git ls-remote` on the two official Hugging Face dataset
repositories returned the recorded `main` commit IDs on 2026-12-03. The source
card facts above were inspected the same day. No external license was accepted.

Machine-readable receipt:
[`additional-avqa-source-screen-20261203.json`](../../manifests/pretrained_reuse/additional-avqa-source-screen-20261203.json).
