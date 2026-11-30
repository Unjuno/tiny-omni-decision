# Clotho-AQA TRAIN label-quality audit — 2026-11-30

## Purpose and scope

This is a CPU-only, train-only audit of the already admitted Clotho-AQA binary
question pool. It asks whether the frozen three-rater majority target and
source-group grain are adequate to interpret future Decision results. It does
not fit or evaluate a model, change labels, select examples, access validation
or test labels, acquire media, or inspect a sealed audit.

The audit used the existing immutable input
`C:/CodexArtifacts/pretrained-reuse-r2/clotho-aqa-admission-01/eligible-training-questions.json`.
Its SHA-256 is
`58d6e585b310a7ebc804761f00cc412aa07aeec58411ee418f4944f9fc069420`.
Every eligible question remains included. The target stays the majority of
exactly three human yes/no votes.

## Findings

| Check | Result | Interpretation |
|---|---:|---|
| Eligible TRAIN questions | 3,422 | Rows are not independent observations. |
| Unique audio assets | 856 | All questions from a clip must remain in one split. |
| Unique uploader groups | 564 | Uploader is the source-group key; uncertainty must be clustered at this level. |
| Majority `yes` / `no` | 1,953 / 1,469 | The binary target is moderately imbalanced. |
| Unanimous 3:0 votes | 1,993 (58.2%) | Stronger observed agreement, but these rows must not be selectively kept. |
| 2:1 disagreement | 1,429 (41.8%) | Substantial label uncertainty; retain every row and report agreement strata. |
| Normalized question templates | 2,824 | 273 templates occur on at least two distinct clips; one appears on 37 clips. |
| Uploader groups with both targets | 530 / 564 | Most groups contain within-source target variation. |
| Uploader groups with one target only | 34 / 564 | Group split and class support should be reported. |

Uploader group size among eligible questions has minimum 4, median 4, and
maximum 68 rows. The long tail makes row-level random splits misleading.
Repeated normalized question text across distinct audio is not by itself a
duplicate: the decision content is the audio-plus-question pair. It does make
a question-only baseline and source-clustered uncertainty essential.

## Decision for data and modeling

Clotho-AQA is usable only as a narrow audio-question task, not as general
audio understanding or general Omni Decision evidence. The 41.8% disagreement
rate is a material data limitation, not a reason to filter to unanimous rows.
Future training/evaluation must preserve all examples, report the 3:0 and 2:1
strata separately, retain the predeclared majority target, and cluster
uncertainty by uploader/source. A soft-vote target can be considered only as a
separately preregistered training-label experiment with the evaluation target
and metrics frozen in advance; it must not be introduced after inspecting
validation performance.

The 2026-11-26 publisher-validation transfer remains underpowered at 59
uploader groups and has 93 disagreements in 244 questions. It is descriptive,
not a population quality gate, and remains exposed. Do not retune on it or
claim the audio input has established reliable benefit.

## Reproduction

The deterministic audit implementation is
[`audit_clotho_train_label_quality.py`](../../scripts/pretrained_reuse/audit_clotho_train_label_quality.py)
with CPU tests in
[`test_clotho_train_label_quality.py`](../../tests/test_clotho_train_label_quality.py).
The source code SHA-256 is
`45a89419ae6c65b690c3040bb88183cc0e785f3c3ac0e3b97a0ec93a12a12b26`.
The JSON receipt is outside Git at
`C:/CodexArtifacts/pretrained-reuse-r2/clotho-aqa-train-label-quality-20261130-attempt-01/result.json`
with SHA-256
`37afb4dd31a35e8f91135f25412a06932dfd1e8ebb151233827eb2ffcc6f8e62`.

Command:

```powershell
python scripts/pretrained_reuse/audit_clotho_train_label_quality.py `
  C:\CodexArtifacts\pretrained-reuse-r2\clotho-aqa-admission-01\eligible-training-questions.json `
  C:\CodexArtifacts\pretrained-reuse-r2\clotho-aqa-train-label-quality-20261130-attempt-01\result.json
```

Focused validation: `python -m pytest tests/test_clotho_train_label_quality.py -q`
(2 passed); `ruff check` on the script and tests passed. No GPU, training,
validation scoring, or test scoring was used.
