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

All 132 normalized question templates in train also occur in every question of the remaining exact-ID-unmatched validation subset. Therefore, this task can test video-grounded answer selection under familiar prompt forms, but it cannot measure generalization to new linguistic question templates.

The split is dominated by descriptive questions. Train has 6,144 descriptive, 852 explanatory, 247 predictive, and 149 counterfactual questions. Remaining validation has 11,505 descriptive, 1,882 explanatory, 317 predictive, and 290 counterfactual questions. The predictive and counterfactual subsets are too small for precise standalone quality claims without additional independently sourced examples.

The annotation-only audit did not verify video/answer consistency. Any future Path A experiment must compare identical examples with video-plus-question, question-only, and a video-perturbation/zero-video control; it must report the reasoning strata separately and retain the three duplicate-option rows for adjudication or exclude them only under a predeclared, label-independent data rule. Do not describe this source as an audio-video necessity benchmark: the audited task is video plus text, and the presence of audio in the media does not prove that audio is needed.

## Reproducibility

- Train annotation archive SHA-256: `E28BFB68F2B5DE827BB76053F9415261E057B29F33CF18174F234535E4DCF073`
- Validation annotation archive SHA-256: `3F3EBB388B042E35D5C07FA6E2404D78FEB63E4E477740948FC92DFC83C480AD`
- Exact-ID exposure inventory: `D:\CodexArtifacts\pretrained-reuse-r2-local\perception-mcqa-exposure-audit-20261129-attempt-01\result.json`
- Aggregate data-quality output: `D:\CodexArtifacts\pretrained-reuse-r2-local\perception-mcqa-exposure-audit-20261129-attempt-01\data_quality_v2.json`, SHA-256 `3D6A2240ECBBBBE85F2A13D3BBEEA907C2A1610B5A9EBEE0EFA1940B71061553`
- Audit outputs contain aggregate counts only; question wording, options, and answer values were not printed or committed.

## Decision

Perception Test MCQA remains a plausible *narrow video-plus-text grounding* candidate for frozen-feature Path A because its official split is disjoint by video ID, its structure is mostly valid, and a sizable exact-ID-unmatched development subset remains. It is not yet admitted for quality claims: parent-group independence and label-to-video correctness remain unverified, question-template overlap is complete, and prior validation exposure is material. Resolve these data limitations before using its validation metrics for model or architecture selection.
