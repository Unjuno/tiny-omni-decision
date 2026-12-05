# NLVR v1 original-position baseline review — 2026-12-05

## Finding

On the pinned publisher TRAIN labels, the original presentation position alone
predicts the later final label for **10,621 / 12,410 rows (85.58%)**. The rule
is `true` for A/B (`identifier` suffix 0/1) and `false` for C/D (suffix 2/3).
The positions are documented in the pinned source README. This is a metadata
shortcut baseline, not a model result, not an estimate of label error, and not
evidence that the source labels should be changed. The released training
examples have only one validation judgment each.

| Fixed split | Rows | Position-only matches | Accuracy |
|---|---:|---:|---:|
| Train | 10,786 | 9,250 | 85.76% |
| Development | 1,624 | 1,371 | 84.42% |
| Combined publisher TRAIN | 12,410 | 10,621 | 85.58% |

The shortcut is diagnostic only. Its metadata (presentation ID, suffix,
filename, and original slot) must never enter a model feature or be shown to
independent label reviewers. Evaluation should retain the original train/dev
component split and report this baseline alongside model results.

## Data-provenance discrepancy to resolve

The paper says 8.2% of examples differed from the label inferred from original
position during collection (91.8% agreement). That sentence appears before the
paper's post-processing description, which prunes nonsensical-majority and
low-agreement examples. The pinned released TRAIN rows give 14.42% disagreement
with the position-only rule. This is consistent with a population/retention
stage difference, but the source does not provide a post-pruning, TRAIN-only
position statistic to verify that explanation. Before fitting, reconcile the
published statistic against the released TRAIN labels and confirm the precise
labeling/retention procedure; do not treat the published 8.2% as a TRAIN-
specific expectation.

## Reproduction and integrity

- Source revision: `18924841aa96d519cfb8584f0945350f07a6d860`.
- TRAIN JSON SHA-256:
  `4232e234aa1a9765206c578e60b370230d9ec07517a2b0d8973acc0176c399e2`.
- Split assignment SHA-256:
  `cc55372fd58793601134709adfab4303b62206362d6c5b028f4990d731a2dd34`.
- Extended audit receipt:
  `C:\CodexArtifacts\pretrained-reuse-r2-nlvr-20261205-position-baseline-attempt-01\audit.json`
  (file SHA-256 `115bdd9c6e5ad38b594d1ab4e30ede73e27414c4209dbb8d65ecdeef41e26930`).
- Audit code records the split-wise counts and confusion table. Four unit tests
  pass, including a fixture checking the baseline aggregation.
- Only the previously pinned TRAIN JSON/tree metadata were read. No image
  media beyond the prior 11-pair conflict review, no evaluation split, no model,
  no GPU, and no new fit were used.

## Gate decision

NLVR remains **not admitted for fitting** pending independent label-provenance
review and reconciliation of the position-statistic discrepancy. Preserve all
rows and labels. A two-reviewer blinded sample is needed to estimate how often
the final labels are semantically defensible; it cannot be replaced by this
position baseline or by the structured representation.

## Primary sources

- [Pinned NLVR v1 format README](https://github.com/lil-lab/nlvr/blob/18924841aa96d519cfb8584f0945350f07a6d860/nlvr/README.md)
- [Suhr et al., *A Corpus of Natural Language for Visual Reasoning*](https://aclanthology.org/P17-2034/)
