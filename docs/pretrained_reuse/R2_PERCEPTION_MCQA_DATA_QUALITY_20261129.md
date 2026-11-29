# Perception Test MCQA data quality and exposure audit

Date: 2026-11-29  
Official source revision: `3938d2f1ba3a6b502025741cea4cd73c7b3bdfaf`  
Scope: annotation metadata only; no model fit, inference, media decode, official test, or sealed-audit access.

## Integrity and prior exposure

The official train annotations contain 1,955 video groups / 7,392 questions. The official validation annotations contain 5,260 groups / 19,140 questions. Their exact video-ID intersection is zero. A read-only inventory of existing local Perception Test artifacts scanned 8,570 files and parsed 2,407 JSON metadata files. It found prior exact-ID exposure for 1,159 validation videos. The remaining 4,101 exact-ID-unmatched videos contain 13,994 questions. Their sorted video-ID SHA-256 is `555fcc783bce708308404712ef91187a891e8ca1cf8929eae0d5ad4ee420ec6b`.

The inventory detects published video IDs only. Parent filming-script and participant identifiers were absent from inspected annotation metadata, so this remaining subset cannot be certified independent of previously exposed members of the same publisher grouping. It is a possible development subset, not a sealed or blind evaluation.

## Structural checks

Both train and remaining exact-ID-unmatched validation rows have three string options, nonempty normalized question text, and valid answer indices. No within-video duplicate question IDs were found. Answer positions are close to balanced:

| Split | Option 0 | Option 1 | Option 2 |
|---|---:|---:|---:|
| Train (7,392) | 2,503 | 2,495 | 2,394 |
| Remaining validation (13,994) | 4,604 | 4,684 | 4,706 |

Three remaining-validation questions have duplicate options after Unicode normalization and whitespace/punctuation normalization. They are flagged for adjudication; this audit did not remove or rewrite records. Schema validity and answer-position balance do not establish that the video supports the label or that the label is semantically correct.

## Coverage and generalization limits

All 132 normalized question templates in train are also present in the remaining exact-ID-unmatched validation subset; every validation question uses one of these familiar forms. This task can test video-grounded answer selection, but not generalization to unseen linguistic question templates.

The overlap audit also finds **432 exact normalized question-plus-three-option sets** shared across train and remaining validation, covering 6,070 train and 11,108 validation rows. Among those shared sets, **344 have at least one different correct option across the two splits**. This is positive evidence that the candidate contains examples where the same text and options are insufficient and the answer must depend on video content. It matches the dataset authors' stated design: script variations reuse questions and options while the correct answer changes with the filmed variation ([official paper, dataset design](https://storage.googleapis.com/dm-perception-test/perception_test_report.pdf)). The paper also reports a 91.4% human baseline over a separate 126-question study; this establishes task-level solvability under that study protocol, not correctness of every released row. This supports admitting a *video-grounding* experiment, but still does not prove each released label is correct for its media.

The split is dominated by descriptive questions. Train has 6,144 descriptive, 852 explanatory, 247 predictive, and 149 counterfactual questions. Remaining validation has 11,505 descriptive, 1,882 explanatory, 317 predictive, and 290 counterfactual questions. The predictive and counterfactual subsets are too small for precise standalone quality claims without additional independently sourced examples.

The annotation-only audit did not verify video/answer consistency. Any future Path A experiment must compare identical examples with video-plus-question, question-only, and a video-perturbation/zero-video control; it must report the reasoning strata separately and retain the three duplicate-option rows for adjudication or exclude them only under a predeclared, label-independent data rule. Do not describe this source as an audio-video necessity benchmark: the audited task is video plus text, and the presence of audio in the media does not prove that audio is needed.

## Reproducibility

- Train annotation archive SHA-256: `E28BFB68F2B5DE827BB76053F9415261E057B29F33CF18174F234535E4DCF073`
- Validation annotation archive SHA-256: `3F3EBB388B042E35D5C07FA6E2404D78FEB63E4E477740948FC92DFC83C480AD`
- Exact-ID exposure inventory: `D:\CodexArtifacts\pretrained-reuse-r2-local\perception-mcqa-exposure-audit-20261129-attempt-01\result.json`
- Aggregate data-quality output: `D:\CodexArtifacts\pretrained-reuse-r2-local\perception-mcqa-exposure-audit-20261129-attempt-01\data_quality_v2.json`, SHA-256 `3D6A2240ECBBBBE85F2A13D3BBEEA907C2A1610B5A9EBEE0EFA1940B71061553`
- Reproducible v2 output: `D:\CodexArtifacts\pretrained-reuse-r2-local\perception-mcqa-exposure-audit-20261129-attempt-04\report.json`, SHA-256 `840DCA8294DE382A3487CE28837259F71ECCF5B980484C151E59835AACB9F931`; it records audit-code SHA-256 `5132A53B4CCE97522213A2C7E741185FFC4C2051C89D0D0C86B46F4B98B75BF1`.
- Audit outputs contain aggregate counts only; question wording, options, and answer values were not printed or committed.
- Reproduction command (write to a new output path): `python scripts/audit_perception_mcqa_data_quality.py --source C:\CodexArtifacts\pretrained-reuse-r2\perception-test-mcqa-screen-20261021 --artifact-root C:\CodexArtifacts\pretrained-reuse-r2 --output D:\CodexArtifacts\pretrained-reuse-r2-local\perception-mcqa-exposure-audit-20261129-attempt-NN\report.json`.

## Decision

Perception Test MCQA is admitted for a *narrow video-plus-text grounding* frozen-feature Path A experiment: its publisher split is disjoint by video ID, its structure is mostly valid, and 344 repeated question/option sets have cross-split answer changes that require video-specific evidence. This admission is for controlled development evaluation only. Parent-group independence and row-level label-to-video correctness remain unverified, question-template overlap is complete, and prior validation exposure is material. Freeze the exact-ID-unmatched subset and report text-only, video-only, joint, and video-perturbation controls before any quality claim or architecture selection. Do not present this as audio-video necessity, unseen-template generalization, or a blind estimate.
