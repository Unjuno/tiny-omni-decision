# JCommonsenseMorality frozen Japanese-BERT Path A — 2026-12-01

## Decision

**Path A execution passed on a train-only, heuristic grouped development split.**
The frozen Japanese-BERT CLS representation with a single linear readout reached
70.13% row Accuracy (69.74% macro Accuracy), 0.5952 NLL, 0.4040 Brier, and
0.0408 ECE-15 on 2,795 validation rows. A train-prior majority baseline on the
same rows reached 53.45% Accuracy, 0.6908 NLL, and 0.4976 Brier.

This is one narrow Japanese moral-permissibility text classification task. It
does not establish general Decision quality, multimodal fusion, or product
readiness. The released data has no published pair IDs or split provenance.
The new train-only split reduces identifiable near-duplicate leakage under
the stated text heuristics, but does not prove independence of authoring
scenarios or annotators. Official dev and test were not used; the official test
was not downloaded or read.

## Data integrity correction and split

The earlier attempt-01 split and Path A result are retained as historical
artifacts but **must not be used as clean validation evidence**. A follow-up
cross-fold nearest-neighbor audit found opposite-label, near-identical
sentences split across folds because the initial splitter assumed fixed even/
odd row pairs. The official release does not establish that pairing rule.
Attempt-01 BERT metrics (67.01% Accuracy, 0.6204 NLL, 0.4269 Brier) are
therefore invalidated for model-quality interpretation and are not compared as
an improvement target.

The replacement split was generated only from the pinned 13,975-row official
train CSV, with seed 17, no label stratification, and a requested 20%
validation share. It groups:

- every adjacent-row pair whose character `SequenceMatcher` ratio is at least
  0.50, independent of even/odd parity;
- exact normalized sentence duplicates;
- repeated adjacent-pair text skeletons meeting the documented literal-span
  rule; and
- candidate near-duplicate sentences with character-bigram Jaccard at least
  0.18, length difference no greater than 15%, and `SequenceMatcher` ratio at
  least 0.88.

Result: 11,180 train / 2,795 validation rows, 7,070 content-derived groups,
largest group 26 rows, and zero exact text overlap. An independent cross-fold
candidate audit evaluated 3,441,146 train/validation candidates and 6,384
precise comparisons; it found **zero** cross-fold pairs at the same stated
near-duplicate thresholds. The validation contains 1,422 inferred groups;
this is still heuristic grouping, not recovered source identity. Thresholds
and group rules are conservative screens, not proof that all semantic or
authoring-template duplicates have been removed.

A separate train-only label check found 13,975 unique normalized sentences
among 13,975 rows and no exact sentence with conflicting labels. 5,208 / 7,070
heuristic content groups (73.66%) contain both labels, but this is **not** an
annotation-error rate: the grouping rule intentionally connects contrast-like
neighbors, and the publisher did not provide pair IDs. No rows were removed
or relabeled. The machine-readable follow-up is stored outside Git at
`C:\CodexArtifacts\pretrained-reuse-r2-local\jcommonsense-morality-data-quality-followup-20261201-attempt-01\label-quality.json`
(SHA-256 `4e73d699a5528580e6e55c2547ea1d0b34de116d5fa06ae86859215fbc771435`).

The split uses no examples from official dev/test and removes no difficult
examples. The source's unknown pair IDs, annotator grouping, label ambiguity,
and source generation history remain material data-quality limits.

The original [2023 construction paper](https://www.anlp.jp/proceedings/annual_meeting/2023/pdf_dir/D2-1.pdf)
adds important context: 50 crowdworkers authored 10,000 contrast pairs; each
sentence was re-annotated by three annotators, the released hard label was a
majority vote, and the paper reports mean Fleiss' kappa 0.74. The paper says
the official dev and test contain only items where all three annotators
agreed. Our internal validation was sampled from the official **train** split,
so this unanimity guarantee does not apply. The public train CSV contains only
the resulting binary label, not the three votes; item-level disagreement and
train-specific agreement cannot be measured here. The observed absence of
exact duplicate texts is consistent with the paper's deduplication step, but
does not verify independent source scenarios.

The authors' later [JETHICS release](https://github.com/Language-Media-Lab/jethics)
contains the same 19,963-example Commonsense category and reports its kappa as
0.74. It is therefore not an independent replacement corpus for this task.
JETHICS adds other text tasks, but they have different target semantics and
their own agreement rates; they should be audited separately before mixing
them into this readout.

## Pinned model and method

- Model: `tohoku-nlp/bert-base-japanese-v3`
- Model revision: `65243d6e5629b969c77309f217bd7b1a79d43c7e`
- License: Apache-2.0
- Weight SHA-256: `e172862e0674054d65e0ba40d67df2a4687982f589db44aa27091c386e5450a4`
- Weight file size: 447,406,217 bytes
- Encoder: 110,616,576 parameters, fully frozen
- Feature: final hidden-state CLS vector, max length 128; zero truncations
- Readout: one `768 -> 2` linear layer, 1,538 trainable parameters
- Fitting: seed 17, deterministic full-batch LBFGS, strong-Wolfe line search,
  L2 weight 0.0001, 112 closure calls
- Total resident parameter count before quantization: 110,618,114
- Official dev/test: not read or used

This is a frozen-feature probe; it did not fine-tune BERT. The resulting full
resident model is not a small product artifact. The saved head alone is small,
but its task quality and the quantized deployment path have not been validated.

## Results

| Metric | Frozen BERT + linear readout | Train-prior majority |
|---|---:|---:|
| Validation Accuracy | 70.13% | 53.45% |
| Macro Accuracy | 69.74% | — |
| NLL | 0.5952 | 0.6908 |
| Brier | 0.4040 | 0.4976 |
| ECE-15 | 0.0408 | 0.0040 |
| Mean confidence | 0.7270 | 0.5386 |

Class-specific BERT recall was 75.30% for permissible (label 0) and 64.18% for
wrong (label 1). The majority baseline's low ECE is a consequence of its
constant training-prior probability matching this validation's class balance;
it is not evidence of useful calibration. The higher-confidence BERT has
non-zero calibration error and no post-hoc calibration was applied.

Train Accuracy was 72.09%, train NLL 0.5473; validation Accuracy was 70.13%
and NLL 0.5952. This single fit shows a modest train/validation gap, not a
learning curve or a proof against overfitting.

A 3,000-replicate paired bootstrap sampled the inferred content groups (seed
17012026). The frozen readout's validation Accuracy 95% interval was 68.57–
71.67%; NLL 0.5761–0.6135; Brier 0.3893–0.4181; ECE-15 0.0299–0.0582. The
paired Accuracy difference from majority was +14.81 to +18.59 points. Since
bootstrap units are heuristic text groups rather than verified independent
source entities, these intervals do not repair unknown source provenance.

## Runtime and saved artifacts

Run directory (outside Git):

`C:\CodexArtifacts\pretrained-reuse-r2-local\jcommonsense-bert-patha-seed17-20261201-attempt-02`

- Feature extraction: 272.11 seconds on CPU, 8 threads
- Linear fit: 0.63 seconds
- Total: 273.39 seconds
- Runtime: Python 3.11.9, PyTorch 2.6.0+cu124, Transformers 5.6.2
- CUDA/GPU use: none
- Head SHA-256: `7f3974a0db6ba39fd2a3abd823e43593a555ef98aee263ba4c0106326e0d3756`
- Feature cache SHA-256: `49dfc3eeadded23cef623354e5a5ddd302a84f9e302c58d355fc78a43db6ad24`
- Validation prediction JSONL SHA-256:
  `92b776d667fe30b26eb817292c00ef640acbe3473d4e62f96caef1e06463ed18`
- Validation logits reproduced exactly after saving and reloading the head.

The split used by the run has train-index SHA-256
`978aec1a4fec7a3e8967db24d5029bf929cdb90de2ed8a4fde6ac00b89486b04` and
validation-index SHA-256
`74115081fd2a8c5f2af44f200afc39773116e86c6b52a7de68069648d91b781f`.
The post-run canonical no-special-case split record has the same index hashes.

Machine-readable run and split manifest:
[`jcommonsense-morality-frozen-bert-patha-seed17-20261201.json`](../../manifests/pretrained_reuse/jcommonsense-morality-frozen-bert-patha-seed17-20261201.json).

## Interpretation and next data gate

The frozen Japanese-BERT representation provides useful signal over the
majority baseline on this internal split. The wrong-class recall gap and
unknown pair/source provenance leave substantial uncertainty about the task
labels and the generalization unit. Data remains the main qualification gate:
before more capacity or architecture work, recover source-level pair/group
IDs if possible, independently review label construction and conflicts, and
test the frozen predictor on a genuinely independent, task-appropriate
holdout. Keep the released dev as exposed reference data; do not use the
official test in iterative development.

This result does not qualify image, audio, video, sensors, multimodal
interaction, calibrated supplied-option JSON, or the 95–98% product target.
