# VizWiz train annotation preflight — 2026-11-29

## Decision

VizWiz is a promising candidate for an image-plus-question **answerability**
Decision task: each publisher training row has ten crowd answers and a binary
answerability label. This is a human-annotated target rather than a generated
teacher label. It is not yet admitted for model fitting. The 11.3 GB image
archive was not downloaded, and image privacy, image-byte duplicates, visual
label observability, and a frozen-feature baseline remain unverified.

The source page declares CC BY 4.0 for the task data:
<https://vizwiz.org/tasks-and-datasets/vqa/>. Because the images originate
from blind users' real submissions, the image content needs a separate privacy
and suitability review before use. The annotation license alone does not
resolve that review.

## Source integrity and scope

- Read only the official publisher `train.json`; publisher validation and test
  annotations were not opened.
- Annotation archive: official `Annotations.zip`, 1,711,273 bytes, SHA-256
  `9c32fc1e3f1b1039aea906030d569d6c238b4ddb2ee5a3453a6a565c829ec9`.
- Extracted train file: `train.json`, 21,117,996 bytes, SHA-256
  `f0725d0dfa790c48ee27fc3884a2a5d39dd79594da7b40a3a02e0612614ab351`.
- The archive also listed publisher `val.json` and `test.json`; neither was
  extracted or read. The archive was removed after extracting only `train.json`.
- Source receipt and train annotations are outside Git at
  `D:\CodexArtifacts\pretrained-reuse-r2-local\vizwiz-train-source-screen-20261129-attempt-01\`.

## Train-only schema and split preview

The audit found 20,523 rows, 20,523 unique image references, 10,012 normalized
question strings, and 1,232 repeated question groups. The largest repeated
question string occurs in 2,965 rows. Every row contains ten answer records.
Two answer strings are blank; these upstream records are preserved rather than
silently discarded. Their text was not printed.

A fixed seed-17, normalized-question-grouped assignment places the largest
question group in train, then greedily balances row counts to 70/15/15 without
using labels. The resulting preview is:

| Split | Rows | Question groups | Answerable | Unanswerable | Largest question group |
|---|---:|---:|---:|---:|---:|
| Train | 14,367 | 9,070 | 10,306 | 4,061 | 2,965 |
| Validation | 3,078 | 471 | 2,397 | 681 | 286 |
| Sealed-audit candidate | 3,078 | 471 | Not summarized | Not summarized | 411 |

Exact normalized-question overlap is zero, and image-reference overlap is
zero. The validation positive rate is 77.9%, versus 71.7% in train. This
difference needs attention before model selection; the current assignment
optimizes row counts and group isolation, not label prevalence. The large
train-only repeated-question group is a known consequence of preventing
question-string leakage.

The receipt records split image-ID hashes and does not summarize sealed-audit
labels. Its SHA-256 is
`e584d9bed0f54787642f2444254ff4cbc8942ca182a6e71ed66b1e98c4034235`.
This is a **split preview**, not a sealed dataset artifact: train, validation,
and audit files have not yet been materialized into separately controlled
locations. No model has loaded this split, and no sealed-audit metric has been
computed.

## Reproduction and checks

Implementation: `scripts/audit_vizwiz_train_annotations.py`.

```powershell
python -m scripts.audit_vizwiz_train_annotations `
  --train-json 'D:\CodexArtifacts\pretrained-reuse-r2-local\vizwiz-train-source-screen-20261129-attempt-01\train.json' `
  --output 'D:\CodexArtifacts\pretrained-reuse-r2-local\vizwiz-train-source-screen-20261129-attempt-01\train-split-preview-receipt-v1.json'
```

Focused verification: 9 tests passed; Ruff passed. The first full-source audit
attempt rejected two blank crowd responses. Inspection found exactly two such
records and no malformed answer keys or confidence labels; the validator was
corrected to preserve blank upstream answers. No raw question, answer, or image
content is included in the receipt or this report.

## Next data gates

1. Inspect image archive metadata and rights/privacy constraints before any
   bulk image download; do not use publisher validation/test images or labels.
2. Check image bytes for duplicate/near-duplicate identities and ensure those
   identities remain within one split.
3. Materialize train and validation separately; keep the audit candidate
   outside normal training inputs and freeze its hashes.
4. Review whether answerability is actually visible from the image, and compare
   image-plus-question against question-only and shuffled-image controls.
5. Only then test a pinned frozen image representation with a small readout.

This source preflight supports data-first investigation. It does not show that
VizWiz solves the broader Omni Decision objective, and it is not evidence for a
BERT-family change: BERT can serve only the text side of this task.
