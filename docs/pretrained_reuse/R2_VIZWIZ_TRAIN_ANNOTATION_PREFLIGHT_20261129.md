# VizWiz train annotation preflight — 2026-11-29

## Later completion update — 2026-11-29

The decision and pending-work statements below describe the initial preflight
and have been superseded by later evidence. The official train-image archive
was completed and audited, the media-grouped split was frozen, and a
frozen-feature Path A image+question baseline plus matched image-ablation
controls were evaluated on the exposed internal validation. See the
[archive audit](R2_VIZWIZ_IMAGE_ARCHIVE_AUDIT_20261129.md) and
[Path A result](R2_VIZWIZ_PATH_A_RESULT_20261129.md).

A subsequent **train-only** crowd-label diagnostic found that strict majority
agreement is weaker for publisher label 0 (unanswerable): 3,663/4,149 agree,
49 conflict, 437 tie. For label 1, 10,932/11,243 agree, zero conflict, and 311
tie. There are 363 mixed-label normalized-question groups (5,938 rows), so
question-only prediction cannot represent every group consistently. These
crowd responses are not independent adjudication, and label-0 disagreements
must not be dropped or silently relabeled. Details and hashes are in the
[crowd-label quality audit](R2_VIZWIZ_CROWD_LABEL_QUALITY_20261129.md).

Current next gate: a 60-item, seed-17, blinded train-only visual-observability
packet is ready at the external path documented in the
[review-packet record](R2_VIZWIZ_BLINDED_OBSERVABILITY_REVIEW_20261129.md).
Its response form is blank and the separately stored key must remain closed
until responses are frozen. If independent review is unavailable, mark
observability `UNKNOWN`. Do not use publisher validation/test labels or the
exposed internal validation to tune new experiments. This VizWiz task does not
establish the broader R0–R8 multimodal objective.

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

The publisher page names `VizWiz_train_00023431.jpg` through
`VizWiz_train_00023958.jpg` as images with private information obfuscated using
the ImageNet mean. The pinned train annotations contain 523 records in that
range, IDs 23431–23953; IDs 23954–23958 are absent from `train.json`. Of those
523 annotated records, 141 have `answerable=0` and 382 have `answerable=1`.
No images were opened for this check. Treat the five-name discrepancy as
unresolved until the pinned train archive's exact member set is audited; do not
silently invent annotation rows or assume the archive omits those names.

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

The first fixed seed-17 85/15 row-target preview put only 142 normalized
question groups into validation because group sizes are highly skewed. Before
any model fit, a revised seed-17 75/25 row-target preview increased the
validation group count to 961 while retaining 15,392 train records. This is a
data-split design adjustment, not a model result. The current assignment places
every publisher-train record in exactly one of train (75%) or internal
validation (25%). Connected groups join equal
normalized questions and, once image hashes are available, equal exact media
identities. The largest group is fixed to train; remaining groups are
deterministically assigned using answerability labels to balance rows and class
prevalence. The current preview is question-grouped only; exact image identity
is not yet checked:

| Split | Rows | Question groups | Answerable | Unanswerable | Largest question group |
|---|---:|---:|---:|---:|---:|
| Train | 15,392 | 9,051 | 11,243 | 4,149 | 2,965 |
| Internal validation | 5,131 | 961 | 3,748 | 1,383 | 411 |

Exact normalized-question overlap is zero, and image-reference overlap is
zero. Train and internal-validation positive rates are 73.04% and 73.05%.
The revision increases validation question groups from 142 to 961 (6.8x) and
uses 1,947 fewer rows for training than the 85/15 preview. This leaves 15,392
training rows / 9,051 question groups. Model-selection uncertainty must still
be grouped by question and, after image hashing, by connected media identity.
This split is for development, not a sealed audit.

Question groups are highly unequal in size, so row-weighted metrics still
overweight a few question templates. A data-only sensitivity check used the
same pinned rows, seed, and greedy row/class stratification, changing only the
validation row target:

| Validation row target | Train rows | Validation rows | Validation question groups | Row-weighted group concentration `N_eff` |
|---:|---:|---:|---:|---:|
| 15% | 17,339 | 3,184 | 142 | 16.7 |
| 20% | 16,419 | 4,104 | 483 | 26.6 |
| 25% | 15,392 | 5,131 | 961 | 40.3 |
| 30% | 14,366 | 6,157 | 1,570 | 57.2 |

Here `N_eff = (sum_g n_g)^2 / sum_g(n_g^2)`, where `n_g` is the number of
rows in one normalized-question group. This is a weight-concentration
diagnostic, not a formal count of independent observations or a confidence
interval. On the current 75/25 preview, the largest group has 411 validation
rows and the diagnostic is 40.3; the largest train group has 2,965 rows and
train `N_eff` is 26.8. The 70/30 row-target candidate keeps 14,366 train rows
and raises validation `N_eff` to 57.2. Keep 75/25 provisional until exact image
hashes are incorporated; then finalize the split once using data-only group
coverage, class balance, and train-volume evidence before any fit. Report both
row-weighted and question-group-weighted metrics, bootstrap by connected
question/media component, and compare row-uniform with group-aware training
sampling without deleting any valid records.

On train and validation rows, the publisher's binary `answerable` label agrees
with a strict majority of the ten crowd responses (counting the exact
normalized response `unanswerable`) on 14,596/14,642 non-tie train rows and
4,880/4,889 non-tie validation rows. The remaining rows are 46/9 strict
majority conflicts and 750/242 exact 5-to-5 ties. This is a descriptive
cross-check of the same source annotations, not independent adjudication.

Using only the train positive rate (0.73044) as a constant score gives the
following non-visual validation baseline:

| Baseline | Accuracy | Average Precision | NLL | Brier | ECE-15 |
|---|---:|---:|---:|---:|---:|
| Constant train prevalence; predicts answerable for every row | 0.7305 | 0.7305 | 0.5828 | 0.1969 | 0.00002 |

The official task reports Average Precision for answerability. Label
stratification makes this constant predictor's ECE near zero by construction;
it is not example-level calibration evidence. A candidate must beat it on AP/NLL and
show improvement over question-only and shuffled-image controls before image
use is considered useful.

The current question-only 75/25 receipt records split image-ID hashes and
explicitly marks media identity as unchecked. Its SHA-256 is
`0e960b427ff66e3032194656b06daef9f18bf8df07d72c61063ad0c568f9ff09`.
The local copy is
`D:\CodexArtifacts\pretrained-reuse-r2-local\vizwiz-train-source-screen-20261129-attempt-01\train-split-preview-75-25-question-only-v3.json`.
The earlier 85/15 and 70/15/15 previews remain in the artifact directory as
superseded historical receipts; no model used any of these splits. A prior
source survey summarized aggregate train labels, so the internal validation is
not a blind audit.
The official publisher validation annotations and images remain unopened and
are the only identified candidate for a project-sealed final audit. Before
model fitting, verify asset and normalized-question identity overlap using
integrity metadata only; do not access its answer labels. After model selection,
evaluate the untouched publisher validation labels once. Because the labels
are public, this audit is sealed only from this project's iteration, not
globally blind. The publisher test annotations are excluded; the official
challenge page prohibits their use even though it later released them publicly.
No model has been trained or scored.

## Reproduction and checks

Implementations: `scripts/audit_vizwiz_train_annotations.py` and
`scripts/materialize_vizwiz_train_splits.py`. The materializer requires the
archive auditor's image identity manifest, refuses outputs inside the Git
repository or an existing output directory, writes train/validation JSONL using
all 20,523 publisher-train records, and records ordered
ID, normalized-question, media-hash-set, component, and output-file hashes.
It has not run against real images because the pinned archive is incomplete.

```powershell
python -m scripts.audit_vizwiz_train_annotations `
  --train-json 'D:\CodexArtifacts\pretrained-reuse-r2-local\vizwiz-train-source-screen-20261129-attempt-01\train.json' `
  --output 'D:\CodexArtifacts\pretrained-reuse-r2-local\vizwiz-train-source-screen-20261129-attempt-01\train-split-preview-75-25-question-only-v3.json'
```

Reproduce the train-only row-target/group-concentration comparison with:

```powershell
python -m scripts.audit_vizwiz_split_sensitivity `
  --train-json 'D:\CodexArtifacts\pretrained-reuse-r2-local\vizwiz-train-source-screen-20261129-attempt-01\train.json' `
  --output 'D:\CodexArtifacts\pretrained-reuse-r2-local\vizwiz-train-split-sensitivity-20261129-attempt-01\split-sensitivity.json'
```

Both output paths are exclusive and must not already exist. Focused verification:
13 annotation tests, 2 split-sensitivity tests, 4 split-materializer tests, 3
downloader tests, and 4 archive-auditor tests passed; Ruff passed. The
split-sensitivity receipt is a data-only design diagnostic and does not choose
a model checkpoint or use publisher validation/test labels. Materializer tests assert that
same-image hashes join different questions, all source-train rows are written
exactly once, and output cannot be written inside the repository. The
first full-source audit attempt rejected two blank crowd responses. Inspection
found exactly
two such records and no malformed answer keys or confidence labels; the
validator was corrected to preserve blank upstream answers. Regression tests
check deterministic grouped assignment, disjoint splits, and use of every
publisher-train record exactly once. No raw question, answer, or image content
is included in the receipt or this report.

The data-only sensitivity receipt was generated from source commit
`6df38ae8b2e29116017b721a28acdfb341c89593` at
`D:\\CodexArtifacts\\pretrained-reuse-r2-local\\vizwiz-train-split-sensitivity-20261129-attempt-02\\split-sensitivity.json`.
Its SHA-256 is
`C70B8135CC69A022402B1365BDA402A616015AA95ABE08655C7992DACDE18C24`.
It confirms the table above; no final split was selected and no fit was run.

## Image archive acquisition preflight

The official training-image URL was rechecked with HTTP HEAD and three exact
8 MiB byte-range samples. The pinned response was 11,298,421,598 bytes,
ETag `"2a1703b5e-59afdc1e58080"`, last modified 2019-12-31. All samples
matched their requested ranges and ETag. Three range probes averaged 0.538
MiB/s. At the latest live check on 2026-11-29 05:59 JST, the train-image
archive partial was 2,523,922,432/11,298,421,598 bytes (22.34%) and downloader
PID 166376 was running. Average end-to-end throughput since its 04:58 start
was about 0.65 MiB/s, implying approximately 3.5 hours remaining at that
rate. The parallel IntPhys shard-3 transfer, PID 166084, was active at
27,467,038,081 bytes. Orbitune PID 168044 was using the RTX 3080; no GPU work
was launched or interrupted. These transfers are not complete or verified
datasets.

A later read-only check at 2026-11-29 06:17 JST found VizWiz PID 166376 still
active and its partial at 3,406,823,424 bytes (30.15%) with a 06:17:51 JST
file timestamp. This corresponds to roughly 0.68 MiB/s since the 04:58 start
and about 3.2 hours remaining if that average continues. IntPhys PID 166084
and Orbitune PID 168044 also remained active. No processes or GPU jobs were
started, stopped, or modified during this check.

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

## Next data gates (as of initial preflight; superseded by completion update)

1. Complete the pinned train-image download, then check ZIP integrity and
   extract only its train images. Keep publisher validation labels out of
   selection and never use publisher test annotations.
2. Check image bytes for duplicate/near-duplicate identities and ensure those
   identities remain within one split.
3. Materialize the media-grouped 75/25 train/validation split. Audit the
   publisher validation media and normalized-content identities without
   accessing answer labels; reserve its labels for one post-selection audit.
4. Review whether answerability is actually visible from the image, and compare
   image-plus-question against question-only and shuffled-image controls.
5. Only then test a pinned frozen image representation with a small readout.

This source preflight supports data-first investigation. It does not show that
VizWiz solves the broader Omni Decision objective, and it is not evidence for a
BERT-family change: BERT can serve only the text side of this task.
