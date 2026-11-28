# VizWiz train annotation preflight — 2026-11-29

## Decision

VizWiz is a promising candidate for an image-plus-question **answerability**
Decision task: each publisher training row has ten crowd answers and a binary
answerability label. This is a human-annotated target rather than a generated
teacher label. It is not yet admitted for model fitting. The 11.3 GB image
archive is downloading to a separate local artifact directory; image privacy,
image-byte duplicates, visual label observability, and a frozen-feature
baseline remain unverified.

The source page describes the dataset as photos and questions submitted by
blind users, declares CC BY 4.0, and states that questions do not ask about the
private information obfuscated in a specified subset of images:
<https://vizwiz.org/tasks-and-datasets/vqa/>. The dataset's stated license
covers its task data, but we still need to check the downloaded image archive
for identity duplicates, split integrity, and whether the visible content
supports the binary labels. We will keep the photos local and never include
sample images in reports.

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

A fixed seed-17 assignment first selects the source holdout using group sizes
and hashes, with the largest source group reserved for train. It does not
access holdout label fields. The remaining groups are assigned to train and
validation by deterministic group-level stratification on answerability label,
balancing row counts and class prevalence. Current source groups join equal
normalized questions; after image-byte hashes are available, equal image
identities will also be joined before final split materialization. The current
preview is question-grouped only:

| Split | Rows | Question groups | Answerable | Unanswerable | Largest question group |
|---|---:|---:|---:|---:|---:|
| Train | 14,366 | 8,276 | 10,499 | 3,867 | 2,965 |
| Validation | 3,079 | 290 | 2,250 | 829 | 411 |
| Source holdout | 3,078 | 1,446 | Not summarized | Not summarized | 286 |

Exact normalized-question overlap is zero, and image-reference overlap is
zero. Exact image-byte identity has not yet been checked. Train and validation
positive rates are 73.08% and 73.08%. The large
train-only repeated-question group is a known consequence of preventing
question-string leakage; validation therefore contains 290 independent
normalized-question groups rather than 3,079 independent question templates.

On train and validation rows, the publisher's binary `answerable` label agrees
with a strict majority of the ten crowd responses (counting the exact
normalized response `unanswerable`) on 13,628/13,674 non-tie train rows and
2,918/2,919 non-tie validation rows. The remaining rows are 46/1 strict
majority conflicts and 692/160 exact 5-to-5 ties. This is a descriptive
cross-check of the same source annotations, not independent adjudication.

Using only the train positive rate (0.73082) as a constant score gives the
following non-visual validation baseline:

| Baseline | Accuracy | Average Precision | NLL | Brier | ECE-15 |
|---|---:|---:|---:|---:|---:|
| Constant train prevalence; predicts answerable for every row | 0.7308 | 0.7308 | 0.5825 | 0.1968 | 0.0001 |

The official task reports Average Precision for answerability. Since
train/validation were explicitly stratified to nearly equal prevalence, this
constant predictor's ECE is near zero by construction and is not evidence of
example-level calibration. A candidate must beat this baseline on AP/NLL and
show improvement over question-only and shuffled-image controls before image
use is considered useful.

The current receipt records split image-ID hashes, explicitly marks media
identity as unchecked, and omits source-holdout answer labels. Its SHA-256 is
`4a23c7eb33aec7ca9fed44c6c57433eb2adb271cb8745c0d0b8bbb587187129a`.
The local copy is
`D:\CodexArtifacts\pretrained-reuse-r2-local\vizwiz-train-source-screen-20261129-attempt-01\train-split-preview-source-groups-v2.json`.
This is a **split preview**, not a sealed dataset artifact: train, validation,
and holdout files have not been materialized separately. Also, an earlier
train-source survey summarized overall label counts before the holdout was
defined. Therefore the holdout is **not eligible as a blind sealed audit**;
the final audit must come from untouched records that have not been inspected.
The official publisher validation annotations and images have not been opened
and are the only identified candidate for a project-sealed final audit. Before
reserving them, verify source and asset identity plus normalized-question
overlap using integrity metadata only; do not read their answer labels or use
them for model selection. Because those validation annotations are public,
such an audit would be sealed only from this project's iteration, not globally
blind. The publisher test annotations are excluded from this project; the
official challenge page prohibits use of test annotations even though it later
released them publicly. No model has loaded this split, and no model metric has
been computed.

## Reproduction and checks

Implementations: `scripts/audit_vizwiz_train_annotations.py` and
`scripts/materialize_vizwiz_train_splits.py`. The materializer requires the
archive auditor's image identity manifest, refuses outputs inside the Git
repository or an existing output directory, writes train/validation JSONL, and
writes source-holdout image IDs without the holdout labels. It records ordered
ID, normalized-question, media-hash-set, component, and output-file hashes.
It has not run against real images because the pinned archive is incomplete.

```powershell
python -m scripts.audit_vizwiz_train_annotations `
  --train-json 'D:\CodexArtifacts\pretrained-reuse-r2-local\vizwiz-train-source-screen-20261129-attempt-01\train.json' `
  --output 'D:\CodexArtifacts\pretrained-reuse-r2-local\vizwiz-train-source-screen-20261129-attempt-01\train-split-preview-source-groups-v2.json'
```

The output path is exclusive and must not already exist. Focused verification:
15 annotation tests, 5 split-materializer tests, 3 downloader tests, and 4
archive-auditor tests passed; Ruff passed. Materializer tests assert that
same-image hashes join different questions, holdout label fields are not
read or materialized, and output cannot be written inside the repository. The
first full-source audit attempt rejected two blank crowd responses. Inspection
found exactly
two such records and no malformed answer keys or confidence labels; the
validator was corrected to preserve blank upstream answers. A regression test
now fails if the split builder accesses answer-label fields for any holdout
group. No raw question, answer, or image content is included in the receipt or
this report.

## Image archive acquisition preflight

The official training-image URL was rechecked with HTTP HEAD and three exact
8 MiB byte-range samples. The pinned response was 11,298,421,598 bytes,
ETag `"2a1703b5e-59afdc1e58080"`, last modified 2019-12-31. All samples
matched their requested ranges and ETag. Aggregate throughput was 0.535
MiB/s. At the latest live check on 2026-11-29 05:21 JST, the pinned image
archive partial was 1,002,438,656/11,298,421,598 bytes (8.87%) and its
downloader PID was active. The measured recent transfer rate was 0.667 MiB/s,
with an approximate 4.09 hours remaining. The parallel IntPhys shard-3
transfer was also active at 23,162,355,393 bytes. These transfers are not
complete or verified datasets.

The new downloader uses `If-Match`, validates each byte range and total
length, resumes without truncating valid partial bytes, and computes SHA-256
after completion. The source does not publish a full-file checksum, so the
strong ETag and length are the transfer pins; the resulting SHA-256 will be
recorded as the local artifact identity. The image archive auditor then checks
the exact archive receipt and annotation filenames, decodes each JPEG, hashes
exact file bytes, and identifies duplicate media without writing image pixels
to disk. Its real-archive audit remains pending until the transfer completes.
The downloader and archive-auditor tests cover resume, pin mismatch, missing
and extra members, unsafe ZIP paths, and exact duplicate detection. The archive
will go to a fresh D-drive attempt because C has less free space than the
archive. No GPU is used.

## Next data gates

1. Complete the pinned train-image download, then check ZIP integrity and
   extract only its train images; do not use publisher validation/test images
   or labels.
2. Check image bytes for duplicate/near-duplicate identities and ensure those
   identities remain within one split.
3. Materialize train, validation, and source holdout separately; keep holdout
   outside normal training inputs. Do not label it a sealed audit.
4. Review whether answerability is actually visible from the image, and compare
   image-plus-question against question-only and shuffled-image controls.
5. Only then test a pinned frozen image representation with a small readout.

This source preflight supports data-first investigation. It does not show that
VizWiz solves the broader Omni Decision objective, and it is not evidence for a
BERT-family change: BERT can serve only the text side of this task.
