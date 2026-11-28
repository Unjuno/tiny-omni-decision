# Read-only text-data and BERT follow-up — 2026-11-29

## Decision

**Do not start another broad BERT-family sweep.** BERT-family encoders are
promising for specific text tasks, but the latest repository evidence shows
that task fit, labels, grouping, leakage, and human/task ceilings are more
important than adding another encoder variant. Keep existing models, results,
and draft PRs unchanged. Any further BERT comparison should wait for a new
rights-cleared, source-grouped Decision task with an untouched evaluation set.

For the multimodal product, prefer compact BERT-family candidates as a text
path, not BERT-base as a resident tower: the existing four-tower proposal is
178.69M parameters with Ruri, while substituting the 110.715M BERT-base makes
it 253.19M before the readout. BERT-base is still useful as a
teacher/reference.

## Current repository and branch evidence

The active roadmap base was fetched at
`docs/pretrained-reuse-roadmap-20261010@583853d6bea34f3da424c8b8e7adfcd8e8e84af6`.
The following separate remote branches were inspected read-only; no branch,
PR, or artifact was modified:

| Branch / PR | Evidence | Status and boundary |
|---|---|---|
| `codex/r2-bert-family-reconciliation-20261123` at `3ece69aaa5974e57f1dcdcbd27680af01470db8e`; draft PR [#123](https://github.com/Unjuno/tiny-omni-decision/pull/123) | Reconciles Japanese/English BERT-family tests and records one-time BANKING77 publisher-test evaluation. MiniLM-L6 reached 91.82% Accuracy, 0.34276 NLL, 0.12861 Brier, 0.02826 ECE-15. | Test is consumed. Seven of 3,080 rows overlap original train text; stable source-person/session groups are unavailable. It is a narrow 77-intent English task, not general option reasoning. |
| `codex/r2-banking77-data-audit-20261127` at `8d082d10f4762723bbac73af8f92299f62f834a8` | Train-only audit found 31 exact duplicate groups, one conflicting label group, 786 lexical near-duplicate candidate pairs (57 cross-intent), and 42 multi-label connected components. | No user/session/conversation identity is supplied. Original test and labels stay exposed; do not tune or re-evaluate. |
| `codex/r2-boolq-source-screen-20261126` at `d20d9b926afa3d6a32d413d12cfa4bef12081592`; draft PR [#130](https://github.com/Unjuno/tiny-omni-decision/pull/130) | Social IQa train integrity audit found 28 option-order-invariant duplicate-question groups with conflicting targets (25 in train, 3 in the existing validation), and 31 incomplete answer-origin arrays. | No relabeling or filtering was performed. No supplemental dev/test or model was opened. Preserve the old run as historical evidence; this split is not suitable for another quality comparison. |
| `codex/r2-gsm8k-bert-decision-20261126` at `b3230b5641d5815fa692314c3a29ad8bf05d49e4` | A trained MiniLM cross-encoder probe was invalidated after a data-builder audit found target-position leakage: 89.56% of validation answers were option D. | The run's quality metrics are invalid. The official test was unopened. Builder was fixed and tested synthetically; exposed validation was not regenerated or rescored. |
| `codex/r2-commonsenseqa-data-screen-20261126` at `de4670aca7c4c1ef311e5fff89d2770572d2d206` | MIT text MCQA source grouped by question concept. Compact 11.17M-parameter BERT-Mini reached 31.79% alias-aware Accuracy on a fresh concept-grouped validation. Unfreezing its last layer changed Accuracy to 31.40%, with small mixed calibration changes. | Publisher validation/test and sealed audit stayed unopened. Its paper reports about 88.9% human accuracy, so 95–98% is not an appropriate expectation for this benchmark. The model-selection validation is now exposed and closed. |
| `codex/r2-patha-bert-text-tower-20261124` at `a651819f277379139c0f8a204bd9dca91f1ceede` | A four-layer LINE DistilBERT text tower was integrated into the common four-modality Path A fit. Macro Accuracy was 29.73% versus 30.71% for the matched native baseline; Video improved 5.5 pp and Audio 0.4 pp, but Image fell 8.8 pp and Text 1.3 pp. Macro NLL worsened 0.0513. | The 24,346-row common validation is exposed. This is a mixed trade-off, not an integration win; do not tune or promote it. Arithmetic model total: 179.63M pre-quantization parameters; assembled runtime/package size were not measured. |

There is also a separate MiniLM-L3 BANKING77 one-shot evaluation in the later
`codex/r2-banking77-data-audit-20261127` branch: it reported 89.94% Accuracy,
0.3735 NLL, 0.1514 Brier and 0.0095 top-label ECE on 3,080 publisher-test
rows, with 25 normalized-text matches to train (0.81%). The L6 and L3 results
are separate model runs with different pinned test-file representations and
different train-overlap counts; they must not be combined as a clean paired
comparison. Both refer to the already-exposed BANKING77 test cohort, and the
source provides no speaker/session IDs. Treat the cohort as spent for any
further model selection.

## Additional data-first candidate check: SoundActions v2

The separately inspected `codex/r2-soundactions-source-audit-20261128`
branch (`f704a54a8bf82ab18ed873a9902a9098fea8cd3e`) screened the official
CC BY 4.0 release metadata and labels without downloading media. It offers a
potentially useful narrow audio/video development question, but is not a good
next quality run: only 365 recordings are available, all are from one
recordist, 31 four-way PerceptionType labels are `unknown` and only 158 are
unanimous, while the same labels were already used in a published five-fold
study. The paper's results also suggest the task is mostly audio-solvable
(audio-only accuracy 0.66 vs audio+video 0.60); VideoPrism source overlap is
unknown. These facts do not disqualify it as an explicitly scoped diagnostic,
but they make it unsuitable for a clean cross-person or both-input quality
claim. Keep this as a screened lead, not an admitted training run.

## Physion++ observation-review status check

To verify the outstanding data-observability gate without unblinding labels,
the local train-only blinded review forms were checked read-only. The
attempt-01 `responses.csv` has 75 rows and all 75 are blank
(SHA-256 `882432f4397fcae5b2176e7b31a096e354d7342ac6ae5c5b643e55e1e9d8b4981`).
The attempt-03 `annotation-template.csv` likewise has 75 rows and all 75 are
blank (SHA-256 `d0b4bc70021ddd84c31fad121ccc5d0db9efd3b05b4be18dd6af1cb409c80c59`).
The separate answer-key files were not opened. Thus no reviewer judgments are
currently available to resolve the Physion++ visual-observability question;
its model-quality work remains gated on a completed blinded review. These
train-only forms are not an evaluation set.

The matching PR search found draft PR #123 and #130; no PR was returned for
the Banking77 audit, GSM8K, or CommonsenseQA branches. These findings update
the research decision only; they do not supersede the source branches or imply
that unrelated PRs are merged.

## Cross-task interpretation

An existing natural-image Path A probe also helps separate data availability
from useful multimodal supervision. The pinned TallyQA adaptation used 3,494
unique Visual Genome images with image-grouped, normalized-question-disjoint
train/validation splits and 801 validation questions. On that exposed
validation, image+question reached 55.93% Accuracy, while a separately trained
question-only control reached 56.30%; zeroing or shuffling the joint model's
image features reduced Accuracy to 50.56%/50.19%. Thus the joint scorer uses
visual features, but the task/data did not establish an accuracy gain over the
language shortcut. The fit overfit strongly and neither the publisher test nor
sealed audit was opened. This is useful negative evidence for data/task design,
not a fresh comparison to rerun.

- Japanese BERT-base was stronger than Ruri on selected MASSIVE intent and
  Japanese typed-decision validation tasks. Its results are task-specific;
  the typed-decision labels are synthetic teacher probabilities, and its
  110.7M text-only footprint cannot fit the 100–200M *whole multimodal model*
  budget with existing video/audio towers.
- MiniLM-L6's 91.82% BANKING77 result is useful closed-set text routing
  evidence, but its source grouping and duplicate findings prevent a broad
  generalization claim. It also remains under the 95% target and is already
  exposed.
- The source-grouped CommonsenseQA study demonstrates a compact BERT candidate
  can be tested without touching publisher test data, but its low score and
  human/task ceiling show that an encoder swap alone cannot yield the desired
  quality.
- The measured four-modality BERT integration reduced macro Accuracy and
  worsened macro NLL while substantially harming Image. Isolated text gains
  therefore do not establish better Omni fusion.
- TallyQA has distinct source-grouped images and verified rights for its narrow
  subset, yet did not beat its independently trained question-only control in
  Accuracy. A valid multimodal data source still needs a task where the second
  stream adds dependable predictive value.
- The GSM8K leak is a direct example of why benchmark construction and target
  position audits must precede training. Do not treat its 49.13% model result
  as evidence about BERT performance.
- SoundActions has clear dataset terms but too few independent recording
  sources and weak label certainty for a general audio/video claim; do not
  mistake licensing clearance for adequate data quality.

## Next useful step

Select one new text task by **data fitness first**: clear training and
derivative-use rights, a meaningful supplied-option decision, stable grouping
by the underlying source (author, conversation, document, event, or scenario),
audited target and option semantics, and a separate untouched evaluation
partition. Before any fit, test answer-position and option-only baselines,
duplicate/contradictory labels, near-duplicate source groups, and truncation.
Freeze a small BERT-family candidate and the existing compact text path on the
same split and identical readout contract; use validation-only selection and
report per-class or per-task Accuracy plus NLL/Brier/ECE. If no such task is
admitted, do not spend more compute on BERT variants.

This text-only work will not close the R2 multi-input requirement. The
modality-specific and joint-input data gates remain separate, and X-Capture's
four-point result is still weak evidence for its object-identity task.

## Verification boundary

This note was produced by reading the current roadmap branch, remote branch
contents, existing PR metadata, and their linked report/artifact summaries.
No model, validation/test labels, sealed data, media, or checkpoint was newly
loaded. No training, quantization, GPU work, branch mutation, or artifact
cleanup was performed for this audit. See each cited branch/PR report for its
own pinned revisions, hashes, commands, and detailed metrics.
