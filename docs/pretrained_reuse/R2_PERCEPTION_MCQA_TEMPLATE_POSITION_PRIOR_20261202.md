# Perception Test MCQA template-only answer-position prior — 2026-12-02

## Result

`TRAIN_ONLY_SHORTCUT_DIAGNOSTIC_NOT_FIT_ADMISSION`.

A query-template-conditioned answer-position prior was only slightly more
accurate than the global answer-position prior, and it had worse NLL, Brier,
and ECE on the same leave-video-out predictions. This does not show a large
shortcut from exact question wording to answer position. It does not establish
that the MCQA labels are correct, that there is no option-text leakage, or that
audio is needed. It is a data-quality screen, not model performance.

## Fixed source and method

- Source: Perception Test, pinned revision
  `3938d2f1ba3a6b502025741cea4cd73c7b3bdfaf`.
- Input: `train_annotations.zip`, SHA-256
  `9eaa6aad3fabdf4cde4955f333cfddf3b9e6839c5abcb271afa410870f640d78`.
- The archive was required to contain only `all_train.json`; every video had
  to state `metadata.split == "train"` and match its dictionary video ID.
- Included all 7,392 three-choice MCQA rows from 1,955 videos. No row was
  dropped. Question templates use the existing lowercase ASCII alphanumeric
  normalization.
- For each row, compared two Laplace-smoothed (alpha 1) distributions over
  answer positions: (1) the same normalized question template, excluding every
  row from that video; and (2) all training questions, also excluding that
  video.
- Reported both question-weighted metrics and video-macro accuracy. This is
  leave-video-out only, not participant-, session-, or script-disjoint.
- No media, model, features, validation, test, or sealed-audit data were
  loaded. No fitting, checkpoint selection, or GPU work occurred.

## Measurements

| Prior | Accuracy | NLL | Brier (3-class sum) | ECE-15 |
|---|---:|---:|---:|---:|
| Global answer position | 33.86% | 1.0987 | 0.6667 | 0.0000 |
| Same question template, leave-video-out | 34.96% | 1.1109 | 0.6744 | 0.0460 |

Template-conditioned accuracy is 1.10 percentage points higher by the point
estimate; macro accuracy is 34.80% across videos and 34.68% across templates.
The conditional prior is worse by 0.0122 NLL and 0.0077 Brier, and has higher
ECE. No uncertainty interval was computed, so the small accuracy difference is
not evidence of a reliable gain. Overall answer positions are close to balanced
(2,503 / 2,495 / 2,394).

## Interpretation and limits

The result weakens one narrow hypothesis: memorizing the answer *position* for
an exact normalized question is not enough to explain high MCQA accuracy in
this train-only audit. It does not test semantic answer text, option ordering or
content, repeated scripts, participant/session identity, temporal label
validity, or what a model can infer from video/audio. All rows are still
correlated within 1,955 videos; those video IDs are not proof of independent
source recordings. The earlier audit also found 132 normalized question
templates, a fully connected template co-occurrence graph, and no verified
participant/session/script keys. The source remains unadmitted for new model
fitting or joint audio-video Decision claims.

The multi-output architecture decision therefore remains data-gated: auxiliary
losses may be compared only after a defensible group split and reliable aligned
targets are established. This screen neither justifies another model branch nor
rules one out.

## Reproduction and artifacts

```powershell
python -m scripts.audit_perception_mcqa_template_prior `
  --archive C:\CodexArtifacts\pretrained-reuse-r2\perception-test-source-audit-01\train_annotations.zip `
  --output D:\CodexArtifacts\pretrained-reuse-r2-local\perception-mcqa-template-prior-20261202-attempt-01
```

- Script: `scripts/audit_perception_mcqa_template_prior.py`.
- Focused tests: `tests/test_audit_perception_mcqa_template_prior.py` — 4
  passed; Ruff passed.
- Result JSON SHA-256:
  `37bde96e5deea1a7bfba086cf94ad3f137c28f00ee6171fd0b2bf8adeeef22ec`.
- Machine-readable receipt:
  `manifests/pretrained_reuse/perception-mcqa-template-prior-20261202.json`.
