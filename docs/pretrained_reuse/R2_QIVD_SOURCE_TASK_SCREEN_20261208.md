# QIVD source and task screen — 2026-12-08

## Decision

`NOT_ADMITTED_FOR_PRODUCT_FIT_OR_QUALITY_EVALUATION`. QIVD is a useful research lead for a shared answer-and-response-timing model, but it is not a current product-data source. The pinned Hugging Face distribution points to Qualcomm's Research Use Agreement, which restricts both the licensed data and derived results to internal non-profit research. The official product page mentions a “Product license agreement”, but no terms were visible in the inspected page text; they have not been requested, reviewed, or accepted. The benchmark has only 22 examples in its Audio-Visual category, a single published train split, and no exposed contributor/session grouping in the inspected schema. It does not establish enough independent, genuinely both-input-required examples for the planned joint Decision task.

## Pinned evidence

- Official Qualcomm QIVD page: https://www.qualcomm.com/developer/software/qualcomm-interactive-video-dataset-qivd (page metadata says generated 2026-11-10; observed 2026-12-08). It describes 2,900 clips with question transcript, answer, and answer timestamp; the taxonomy lists 22 Audio-Visual items (0.76% of 2,900), and the rest are mainly visual tasks.
- Official download page: https://www.qualcomm.com/developer/software/qualcomm-interactive-video-dataset-qivd/downloads. It links separate videos.zip and annotations.zip. The public Hub viewer previewed sample question/answer rows, but no complete annotation archive or media was fetched.
- Official paper: https://openreview.net/pdf?id=I3dPEvbp8o. The paper reports 2,900 clips and unique QA pairs, human review of submissions, and a separate question/answer/timestamp label for each video. It says contributors signed consent for research and commercial use; that consent statement does not replace the dataset license.
- Official Qualcomm research agreement: https://www.qualcomm.com/content/dam/qcomm-martech/dm-assets/documents/qvid-dataset-research-license-mar-27-2025.pdf. Its SHA-256 is `3759feaceba7b5c73336388b342622d8cb5c46283d5e8f41d0662a50be200128` (166,211 bytes). The agreement is a binding contract on download/use; Research Use is internal non-profit research, explicitly excluding Commercial Use. It bars commercial use of the data and results and sharing the licensed data with third parties.
- Official Qualcomm page also advertises a Product license agreement. No product-license terms were available in the inspected page text; they were not requested, accepted, or used.
- Pinned public mirror metadata: `Qualcomm-AI-Research/QIVD@c5376ab0b9fd3643545a1503413aee64f26ba22a`; its card says `license: other`, one `train` split with 2,900 rows, and a total repository size of about 888 MB. The card schema does not include a train/validation/test designation, contributor ID, session ID, or source-group key.
- The Qualcomm overview page's table reports 1,661 for “Total Questions” while its category counts sum to 2,900 and the paper says 2,900 unique QA pairs. This summary-field inconsistency should be resolved against the actual annotation file before any future use.

## Fit to the proposed multi-output design

The answer timestamp is a real auxiliary target for a response-timing head, so QIVD could inform a narrow task with an answer branch and a temporal readiness branch. However, the current output contract is calibrated probabilities over supplied options; QIVD supplies free-form answers and short answers without verified distractors. Creating options would require a separate distractor and answer-adjudication protocol.

The 22 Audio-Visual examples are too few for an independent audio/video group split or a reliable both-input quality estimate. The transcript is also provided as text, so it cannot by itself prove that an audio encoder adds information. Any later experiment must compare audio-only, video-only, transcript-only, and joint inputs, plus shuffled audio/video, on groups defined by participant and recording session. The public metadata currently does not expose those group keys.

## Gate and preservation

Keep QIVD out of fitting, validation, checkpoint selection, and product quality claims. Revisit only after the publisher provides a product-compatible license, a verified group-level split, and enough independently grouped Audio-Visual examples. The timing label may support an exploratory research-only auxiliary-head study only if that distinct use is explicitly authorized and the result is kept separate from product candidates.

Only the 166,211-byte license PDF was retrieved to D: for license review; its hash matches the Hugging Face file metadata. No video or complete annotation archive, model, feature, checkpoint, evaluation, training, or sealed-audit data was accessed. The current running RTX 3080 process was left untouched.

## Sources

- Qualcomm dataset page: https://www.qualcomm.com/developer/software/qualcomm-interactive-video-dataset-qivd
- Qualcomm downloads page: https://www.qualcomm.com/developer/software/qualcomm-interactive-video-dataset-qivd/downloads
- Qualcomm Research Use Agreement: https://www.qualcomm.com/content/dam/qcomm-martech/dm-assets/documents/qvid-dataset-research-license-mar-27-2025.pdf
- ICLR 2026 paper: https://openreview.net/pdf?id=I3dPEvbp8o
- Pinned Hugging Face card: https://huggingface.co/datasets/Qualcomm-AI-Research/QIVD/tree/c5376ab0b9fd3643545a1503413aee64f26ba22a
