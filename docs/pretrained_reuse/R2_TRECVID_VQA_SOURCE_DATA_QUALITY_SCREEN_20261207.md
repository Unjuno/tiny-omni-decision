# R2 TRECVID VQA source and data-quality screen — 2026-12-07

## Disposition

`PROMISING_TASK_MATCH; NOT_ADMITTED_PENDING_ACCESS_AND_LABEL_GATES`.

NIST's TRECVID VQA is the closest newly screened task to the product's
video/question/supplied-option Decision interface. The task uses a video,
natural-language question, and four ranked choices; its categories include
audio/multimodal and temporal questions. It is a **video QA benchmark**, not a
four-modality quality result, and its available audio-related training support
is small. The dataset files were not accessed, downloaded, or evaluated; no
test or sealed-audit labels were opened. The VQA pages and paper were reviewed
read-only and fingerprinted below.

## Source and immutable evidence observed

- NIST TRECVID VQA 2025 track overview paper, fixed PDF SHA-256
  `C9C5553F9C5526EAA7CD4008E5618AE451AA7BD154F9BC718ED3ED34D5989741`
  (1,943,357 bytes), at
  [`Overview_vqa.pdf`](https://trec.nist.gov/pubs/trec34/papers/Overview_vqa.pdf).
- TRECVID 2025 VQA guideline snapshot SHA-256
  `6E18F4D42726982ED819C8863C2BE577AA0351857D3E2C2C76A30FA92C106978`
  (16,199 bytes).
- TRECVID 2026 data guideline snapshot SHA-256
  `5BC16AE0A4E443E3AD005B0D33A7A33208FB51BFE89ABBDA1A915D8E1BFBB32D`
  (7,934 bytes).
- TRECVID 2026 VQA guideline snapshot SHA-256
  `743682DD31D51DC29B32916ECDF1A6A617043A439ADFA3E82967C9C71F512108`
  (19,701 bytes).

The snapshots were fetched in memory from the official NIST hosts on
2026-12-07. These hashes pin the exact documentation reviewed; they are not
hashes of the protected training, test, or video data.

## Data fit and quality evidence

- The 2025 overview reports 3,957 annotated videos: 500 train, 2,000 2025
  test, and 1,457 2026 test. Each video has one manually authored question
  and four options, with exactly one intended correct answer.
- The paper reports approximately 80,000 YouTube Shorts links considered;
  videos were randomly allocated to five NIST-hired annotators without
  overlap in assigned videos. One annotator authored each video's question
  and options. No second annotator, adjudication, or inter-rater reliability
  is reported. This leaves item-level target validity unknown.
- Seven categories are defined. The paper's split table gives only 125
  training examples in the combined **Audio + Multihop** category (705 over
  all splits: 125 train, 400 2025 test, 180 2026 test). There are no causal
  questions in the 500-item training set. This is not enough support for
  claiming robust audio-conditioned or broad video reasoning from one fit.
- The official task gives plausible distractors and ranks all four choices,
  matching calibrated option output better than open-ended caption corpora.
  Still required: inspect candidate-order bias, answer-length/lexical
  shortcuts, question-category counts, ambiguous or unsupported answers,
  source-video overlap, and audio necessity before fitting or scoring quality.
- NIST's TREC 2025 proceedings describe the video collection as Creative
  Commons licensed. However, the records are YouTube IDs and NIST notes that
  removals can make items inaccessible. The per-item source license and
  applicable use terms have not been audited from the source records.

## Access and use gates

The official 2026 data instructions state that VQA data access requires an
application to TREC/TRECVID and active-participant credentials. Movie-domain
test items additionally require a signed agreement. No participation
application, data-use agreement, signature, or NIST request was submitted.
This screen does not grant access or accept terms on behalf of the user.

Before any data admission, the following must be resolved:

1. Obtain user authorization for any TREC participation request or data-use
   agreement; review the exact terms before any signature or submission.
2. Verify item-level source media rights and any NIST/YouTube terms for the
   intended product-directed model use.
3. Obtain only the authorized training/development data. Keep the old test
   and 2026 test unopened until the model, task subset, calibration, and
   evaluation protocol are frozen.
4. Check source video IDs and near-duplicate content across splits. Keep all
   questions for the same underlying video together; audit source/channel
   and duplicated-upload overlap where metadata allows.
5. Have independent reviewers audit a fixed sample of labels and option sets.
   The released annotation has one author per item, so the correct answer is
   not independently confirmed by the paper's stated procedure.
6. Report task/category-specific metrics and audio/video/text-only and
   shuffled/stale-input controls. Report coverage and abstentions if an item
   cannot be verified; do not drop difficult cases after seeing model scores.

## Decision

Keep TRECVID VQA as a strong **candidate for future review**, not as a current
training or evaluation dataset. Its task format is promising, but a 500-item
training set, 125 audio/multihop training items, one annotator per question,
and restricted access leave the data-quality and independence gates open.
Do not use this screen to justify cross-attention, ensembles, extra heads, or
a claim that the current representation is too small. Continue looking for a
rights-cleared, group-verifiable AV Decision source; if the user later
authorizes TREC access, perform label and split audits before any model work.

## Primary sources

- [TRECVID 2025 VQA guidelines](https://www-nlpir.nist.gov/projects/tv2025/vqa.html)
- [TRECVID 2025 VQA track paper](https://trec.nist.gov/pubs/trec34/papers/Overview_vqa.pdf)
- [TRECVID 2026 data access instructions](https://www-nlpir.nist.gov/projects/tv2026/data.html)
- [TRECVID 2026 VQA guidelines](https://www-nlpir.nist.gov/projects/tv2026/vqa.html)
