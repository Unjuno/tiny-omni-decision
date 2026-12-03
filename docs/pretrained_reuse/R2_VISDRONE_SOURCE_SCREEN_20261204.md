# VisDrone image/video source screen — 2026-12-04

## Pinned source and apparent data value

The official [VisDrone dataset repository](https://github.com/VisDrone/VisDrone-Dataset/tree/4364e8265275dfa44fd8f767b5180af58580194d) was screened at commit `4364e8265275dfa44fd8f767b5180af58580194d`. Its README describes 288 video clips (261,908 frames), 10,209 static images, 14 cities, and more than 2.6 million manually annotated boxes. The declared tasks are image/video object detection, single-/multi-object tracking, and crowd counting. This could support image/video object-presence decisions after task adaptation, but the repository does not establish a supplied-option Decision protocol or grouped split integrity.

## Rights and decision

**`REVIEW_NO_LICENSE`; not admitted and no payload fetched.** The repository API reports no recognized license, and the pinned repository root contains only `README.md`; the README does not state a dataset license or grant product-directed training rights. This does not prove the publisher lacks separate terms, so rights remain unknown. The README also states that test-dev annotations are available; no test-dev annotations or media were accessed.

Before reconsideration, obtain authoritative terms covering the image/video assets and annotations, verify source-video/city group split assignments and overlap, and define an option-based task without treating unannotated objects as verified negatives. No archive, frame, annotation payload, model, evaluation set, or sealed-audit data was accessed.

## Reproduction

- Repository: `VisDrone/VisDrone-Dataset`
- Pinned commit: `4364e8265275dfa44fd8f767b5180af58580194d` (README update, 2023-09-24)
- Source evidence: GitHub repository metadata (`license: null`), pinned root listing (`README.md` only), pinned README
- Local inventory search: no prior VisDrone-specific source screen found
- Status: `REVIEW_NO_LICENSE`
- Payload access: none; model/GPU: none

The machine-readable receipt is [`visdrone-source-screen-20261204.json`](../../manifests/pretrained_reuse/visdrone-source-screen-20261204.json).
