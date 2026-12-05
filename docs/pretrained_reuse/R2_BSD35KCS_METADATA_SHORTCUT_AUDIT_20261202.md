# BSD35k-CS metadata-only shortcut audit — 2026-12-02

## Result and interpretation

The creator metadata alone predicts the 23-class target well above chance in a
fixed five-fold, uploader-disjoint cross-validation. This is a **shortcut
control**, not an audio model result or evidence that the source labels are
correct. The metadata fields are not available as inputs to the intended
audio-only decision model and must not be used to construct its input or
distractor text.

| Out-of-fold condition | Accuracy | Macro Accuracy | NLL | Brier | ECE-15 |
|---|---:|---:|---:|---:|---:|
| Title + tags + description only; sample weighted | 45.59% | 26.76% | 12.3431 | 1.0361 | 0.5041 |
| Title + tags + description only; class-uploader macro Accuracy | — | 24.60% | — | — | — |
| Training-fold class prior only; sample weighted | 10.69% | 3.07% | 2.9848 | 0.9494 | 0.0981 |
| Training-fold class prior only; class-uploader macro Accuracy | — | 4.35% | — | — | — |
| Uniform 23-way chance | 4.35% | 4.35% | — | — | — |

The metadata classifier is extremely overconfident when wrong (mean maximum
probability 0.960, ECE-15 0.504). Its row-weighted Accuracy is 45.59%, while
class-uploader macro Accuracy is 24.60%; the gap reflects the unequal class and
uploader support and makes sample-weighted Accuracy unsuitable as the only
summary. Fold row counts are also imbalanced despite similar uploader counts:
6,607 / 3,733 / 7,481 / 4,475 / 6,294 rows, with 443–444 held-out uploaders
per fold. Fold Accuracy ranges from 26.52% to 68.81%.

The highest metadata-only row Accuracy is on `fx-o` (79.53%), followed by
`ss-u` (71.56%), `fx-v` (69.48%), `ss-n` (65.60%), and `fx-el` (63.49%). Some
classes are much weaker; `is-k`, `is-w`, `sp-c`, and `sp-p` were never predicted
correctly by this baseline. These are diagnostics of metadata-label
association, not measurements of acoustic separability or human label
accuracy.

## Frozen protocol

- Candidate rows: 28,590, pinned by BSD35k-CS and BSD10k metadata hashes and
  candidate ID hash `49fe387534754a61ece6713bedd4af9965c820de984fec6194231bcb97fd80cf`.
- Grouping: whole uploader groups, five deterministic folds, seed 17, using
  the repository's uploader-presence-stratified assignment. Out-of-fold
  assignment SHA-256:
  `6a494bb481912ed05f49442bd34b9cc18addb03dcc0f78ae276685f9c661d1d7`.
- Shortcut features: Unicode case-folded word unigrams and within-field
  adjacent bigrams from `title`, `tags`, and `description` only.
- Classifier: fixed multinomial Naive Bayes, additive smoothing `alpha=1`;
  no hyperparameter search, model selection, or repeated split selection.
- Baseline: training-fold class prior probabilities; majority-class Accuracy
  is reported separately.
- No audio payload, precomputed feature, model checkpoint, GPU, DCASE evaluation
  data, or sealed-audit data was accessed. No audio-model fitting occurred.

The metadata is a shortcut control only. It cannot tell whether the acoustic
labels are reliable. The label column is creator-selected and its confidence
field is blank for every candidate. The separately pre-registered blinded
audio-only label screen remains required after acquisition, as do payload
hash/decode validation, exact and perceptual duplicate checks, and final
uploader-fold validation. Do not admit the corpus for fitting based on this
diagnostic.

## Execution corrections and artifacts

Attempt-01 used an overconfident one-hot majority vector for its probability
baseline. Its metadata-only classifier metrics were valid, but its baseline
NLL/Brier/ECE were not a fair class-prior comparison. Attempt-02 corrected the
class-prior probabilities but did not yet report uploader-balanced aggregates.
Both outputs remain preserved as superseded receipts; neither was used for
model selection. Attempt-03 is canonical and reports calibrated training-fold
class priors plus uploader-balanced metrics.

- Runner: `scripts/pretrained_reuse/audit_bsd35kcs_metadata_shortcut.py`
- Runner SHA-256: `5d6318b38601ca860b71d61bf9f76bc113fb790d5f2153ddce6de5ae4cacf350`
- Source commit: `789477198a950ada1840dd9e8a17c92b331bfd9d`
- Tests: 25 focused BSD35k-CS acquisition / metadata / content / corpus and
  shortcut tests passed; Ruff passed.
- Canonical result:
  `D:\CodexArtifacts\pretrained-reuse-r2-local\bsd35kcs-metadata-shortcut-audit-attempt-03\result.json`
- Result SHA-256:
  `34bc1f49d2cd243665fb082d47422b137f29ca543855026aa73a30c70aada362`
- Machine receipt:
  `manifests/pretrained_reuse/bsd35kcs-metadata-shortcut-audit-20261202.json`

This narrows the next data question: exclude creator metadata from the product
path, but separately adjudicate whether the creator-selected acoustic labels
are trustworthy before any Path A fit.
