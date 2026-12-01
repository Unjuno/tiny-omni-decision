# JCommonsenseMorality fixed-readout official-dev reference check — 2026-12-01

## Purpose and scope

The fixed frozen-BERT readout from the train-only Path A experiment was run
once on the publisher's public validation/dev file. This was a data-quality
and transfer reference check: no fitting, checkpoint selection, threshold
change, or calibration used this split. It is public and exposed, **not** a
blind or sealed audit. The official test file was not accessed.

This checks one Japanese moral-permissibility text task only. It does not
qualify multimodal fusion, the product model, or the 95–98% stretch target.

## Data and model pins

- Dataset repository revision:
  `1d232e86b0448a2686939a5e7bc1a3731637fe37`.
- Official train CSV SHA-256:
  `46c01bdb6e2f79c2bb2c553606813bc887bda3670949a188b764ccc70b96c828`.
- Public dev CSV SHA-256:
  `28872666ba47ac057b3ffffb8554bdd692db39425089719f8e137d683e81e7f8`
  (1,996 rows; 1,058 permissible / 938 wrong).
- The publisher paper reports the official dev/test labels retain only
  sentences with agreement from all three annotators. Individual votes are
  not present in the CSV. The internal train-derived validation does not have
  that unanimity guarantee.
- Fixed encoder: `tohoku-nlp/bert-base-japanese-v3`, revision
  `65243d6e5629b969c77309f217bd7b1a79d43c7e`; frozen 110,616,576 parameters.
- Fixed readout: one linear `768 -> 2` layer, 1,538 parameters, SHA-256
  `7f3974a0db6ba39fd2a3abd823e43593a555ef98aee263ba4c0106326e0d3756`.
  It was fit on the official train file's heuristic grouped train fold only.

## Results

| Fixed readout evaluation split | N | Accuracy | Macro Accuracy | NLL | Brier | ECE-15 |
|---|---:|---:|---:|---:|---:|---:|
| Internal train-derived heuristic groups | 2,795 | 70.13% | 69.74% | 0.5952 | 0.4040 | 0.0408 |
| Publisher public dev, evaluated once | 1,996 | 71.39% | 71.10% | 0.5731 | 0.3880 | 0.0299 |

The readout did not collapse on the exposed public dev, but its roughly 71%
accuracy remains far below the stretch target. The small metric differences
cannot be attributed to annotation agreement alone: the split populations,
label construction and source identities are not fully comparable. This is
not evidence that the labels are generally clean or that model capacity is
the bottleneck.

## Data-quality findings and limits

The pinned official train/dev files have zero exact normalized sentence
overlap. A deterministic adjacent-pair/template heuristic finds three shared
candidate template skeletons, covering eight train and six dev pair
candidates. These are heuristic content flags; neither the CSV nor paper
publishes source-pair or author IDs, so independent scenario/author grouping
is still unknown. This check does not establish absence of semantic or
near-duplicate leakage.

The prior train-only audit found no exact duplicate sentence with conflicting
labels. The 2023 paper reports mean Fleiss' kappa 0.74 for its three-rater
process, but row-level votes are unavailable and this does not identify which
train rows are disputed. Thus the source remains useful for a narrow text
probe, but inadequate to support a high-confidence quality claim or a general
Decision-model conclusion.

## Reproduction and artifacts

The evaluation is implemented by
[`evaluate_jcommonsense_official_dev_reference.py`](../../scripts/evaluate_jcommonsense_official_dev_reference.py).
It pins the input CSV, encoder weights and readout hashes; loads only the
public dev file; uses the frozen encoder and fixed readout; and writes
per-row probabilities. It refuses to overwrite an existing output directory.
The official test path is not accepted by the script.

Run metadata, predictions and the train/dev overlap audit are outside Git:

- `C:\CodexArtifacts\pretrained-reuse-r2-local\jcommonsense-bert-official-dev-reference-20261201-attempt-01\`
- `C:\CodexArtifacts\pretrained-reuse-r2-local\jcommonsense-official-dev-quality-audit-20261201-attempt-01\`

Evaluation used CPU only (8 threads, PyTorch 2.6.0+cu124); total wall time
was 49.71 seconds. No GPU or paid compute was used. Hashes and full metrics
are recorded in
[`jcommonsense-morality-official-dev-reference-20261201.json`](../../manifests/pretrained_reuse/jcommonsense-morality-official-dev-reference-20261201.json).

## Decision

Keep the narrow frozen-BERT result as a reference only. Do not add capacity or
try more BERT variants on this same exposed data. The data gate remains the
priority: recover source/pair identity and row-level annotation provenance,
or move to an independently sourced task with auditable groups and labels.
This reference check does not close R2, R2-M, or any multimodal/product gate.
