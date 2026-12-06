# Snapshot Serengeti Path A development/expert overlap — 2026-12-07

## Finding

A one-shot, post-hoc join of the saved joint Path A presence predictions to
the pinned expert table found only **19 modelable expert-labeled questions**
across the full frozen development cohort of 1,990 events. The prediction
event IDs were checked against every presence-task event in that cohort; the
19 questions cover 14 camera sites and
all eight queried species, but per-species support is only 1–5 questions.
Consensus and expert labels agreed on all 19 evaluated presence targets. The
saved model predictions were correct on 18/19 (94.74%); pooled Brier was
0.0839 and NLL was 0.2858. These descriptive scores are far too small and
selected to support a model-quality claim. ECE is omitted because 19 examples
cannot support a useful calibration estimate.

| Species | n | Sites | Accuracy vs expert | Brier vs expert | NLL vs expert |
|---|---:|---:|---:|---:|---:|
| buffalo | 3 | 3 | 0.667 | 0.2717 | 0.8044 |
| elephant | 1 | 1 | 1.000 | 0.0019 | 0.0449 |
| gazellegrants | 2 | 2 | 1.000 | 0.0756 | 0.2462 |
| gazellethomsons | 2 | 2 | 1.000 | 0.0908 | 0.2834 |
| giraffe | 5 | 4 | 1.000 | 0.0225 | 0.1054 |
| impala | 3 | 3 | 1.000 | 0.0807 | 0.3070 |
| wildebeest | 2 | 2 | 1.000 | 0.0445 | 0.2234 |
| zebra | 1 | 1 | 1.000 | 0.0003 | 0.0178 |

The 94.74% result is **not comparable to** the full-cohort 83.84% development
accuracy: it is a sparse expert-overlap subset selected by annotation
availability. The Path A joint checkpoint was selected using consensus NLL
on this same internal development cohort (best epoch 6). Therefore this is a
historically exposed data-quality diagnostic, not an independent evaluation,
not a checkpoint-selection criterion, and not evidence of 95% general
decision quality. The zero observed label disagreements applies only to
these 19 question targets; it does not contradict the separate TRAIN-wide
expert audit, which found disagreements across other sites/events.

## Data and execution

- The query set is the fixed `joint/presence-development-predictions.json`
  produced by the existing Path A run. Its SHA-256 is
  `e6c67ee17572dae25bfeda86a91c4671a98102c6421d305e8b89745bbf4f4b68`.
- Joined only event IDs already present in those predictions, then verified
  event/site identity against the pinned `all_images.csv` and restricted all
  rows to publisher TRAIN sites. Publisher validation labels were not parsed.
- Excluded expert `impossible` rows and any event carrying a `human` label in
  either table. No media, checkpoint, model runtime, GPU, or sealed audit was
  loaded.
- Source hashes: consensus
  `1cffda9c0dbc71596b1d258f569d1c0fc7f46e2bde2e95e9e0378d379b4c5180`, expert
  `87aa1191eec51049473fe47bfb313838d4a726589236cdd89620ae48634a9501`,
  `all_images` `e6e130b76060d19f90fb28ef12ec81fb5a652ac894fa77f5142b2711455558ba`,
  publisher site split
  `769281406407271a9f359c2d48013eb357c88d784f1533beb5ce85f7fcb20d7e`, frozen
  development cohort
  `6999f4c0c7ac13c0225d5cb8b28a7ac7db8afdcbb0792e41b4fe8dd394173724`.
- Aggregate result is stored outside Git at
  `D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\patha-development-expert-overlap-20261207-attempt-03\result.json`,
  SHA-256 `e1cf4641d13d18d8dcf6de9016d147f14f2bcc0935a37f40388d34ff726b03f0`.
  It contains no event or media identifiers.
- Reproduce with `python -m scripts.pretrained_reuse.audit_snapshot_patha_development_expert_overlap`
  and the following pinned inputs. Output is create-only; the script rejects
  changed hashes, cohort/prediction event-set mismatch, or changed overlap
  count.

```powershell
python -m scripts.pretrained_reuse.audit_snapshot_patha_development_expert_overlap `
  --consensus D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\source-metadata-attempt-01\consensus_data.csv `
  --expert D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\source-metadata-attempt-01\gold_standard_data.csv `
  --all-images D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\source-metadata-attempt-01\all_images.csv `
  --site-split D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\source-metadata-attempt-01\SnapshotSerengetiSplits_v0.json `
  --cohort D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\multitask-pilot-cohort-scale4x-attempt-01\pilot-cohort.json `
  --predictions D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\patha-cross-attention-scale4x-run-attempt-01\joint\presence-development-predictions.json `
  --output D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\patha-development-expert-overlap-20261207-attempt-03\result.json
```

- The initial execution rejected source/model species casing before writing
  output; casefold normalization was added and tested. Attempts 01 and 02
  preserve the same aggregate metrics; attempt 03 is authoritative because it
  additionally pins the cohort and proves full development-event coverage.
  No model inference was repeated.
- Tests: focused pytest `3 passed`; focused Ruff check passed.

## Data implication

This available expert subset does **not** provide enough reference coverage
to validate Path A errors or calibrate its probabilities on the existing
development cohort. The immediate bottleneck is not another readout or fusion
layer: it is independently adjudicated, group-disjoint reference data with
adequate support per decision class and task. Do not enlarge the model or
repeat tuning on these sites to compensate for the missing reference support.
Any additional evaluation must use a newly frozen, rights-cleared group-level
source and retain source-provided validation/test and the project sealed
audit untouched.
