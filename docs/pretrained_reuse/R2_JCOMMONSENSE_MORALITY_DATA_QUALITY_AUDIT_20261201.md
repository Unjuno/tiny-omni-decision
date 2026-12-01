# JCommonsenseMorality data quality screen (2026-12-01)

## Decision

**Status: DATA_SCREEN_ONLY / NOT YET ADMITTED FOR MODEL FITTING.** This is a
narrow Japanese text decision task (whether a described action is labeled
wrong or permissible), not evidence for general Decision quality or multimodal
fusion. The official test CSV was not downloaded or read. No model, feature,
checkpoint, or GPU was used.

The source is potentially usable under the repository's license allowlist: the
official repository labels the dataset MIT, and its paper is CC BY 4.0. The
data itself lacks a published pair identifier and neither the paper nor the
published fine-tuning script documents how source pairs were assigned to the
released train/dev/test files. The released fine-tuning script simply reads
those three files. Therefore, adjacent CSV rows are only *candidate* pairs;
they cannot be treated as verified source-group IDs.

## Pinned source and locally audited files

- Pinned repository: <https://github.com/Language-Media-Lab/commonsense-moral-ja/tree/1d232e86b0448a2686939a5e7bc1a3731637fe37>
- Source revision: `1d232e86b0448a2686939a5e7bc1a3731637fe37`
- Repository license: MIT; paper license: CC BY 4.0.
- Local artifact root: `C:\CodexArtifacts\pretrained-reuse-r2-local\jcommonsense-morality-data-audit-20261201-attempt-01`
- `data_train.csv`: 13,975 rows; SHA-256
  `46c01bdb6e2f79c2bb2c553606813bc887bda3670949a188b764ccc70b96c828`.
- `data_val.csv`: 1,996 rows; SHA-256
  `28872666ba47ac057b3ffffb8554bdd692db39425089719f8e137d683e81e7f8`.
- `README.md`: SHA-256
  `8e50161bf259a02e805e6acec52d2341a2b587ee52784d7ba93e581772e6ae60`.
- `LICENSE`: SHA-256
  `06bcef836351adcbfcc944fbd985a43704745a3c067e86bc0c431be8f01074e9`.
- `data_test.csv` was not downloaded. The test path is not accepted by the
  audit script.

The [paper](https://www.anlp.jp/proceedings/annual_meeting/2023/pdf_dir/D2-1.pdf)
describes creating 10,000 wrong/permissible sentence pairs and then assessing
sentences individually after shuffling them. It does not document how those
authored pairs map onto the released train/dev/test files. The [pinned release
README](https://github.com/Language-Media-Lab/commonsense-moral-ja/blob/1d232e86b0448a2686939a5e7bc1a3731637fe37/README.md)
lists split sizes and MIT for the dataset, while the [pinned fine-tuning
script](https://github.com/Language-Media-Lab/commonsense-moral-ja/blob/1d232e86b0448a2686939a5e7bc1a3731637fe37/finetune.py)
loads the three files but contains no split-generation step or pair-ID logic.

The pinned CSV label counts match the paper's release statistics: train has
6,460 `wrong` and 7,515 `permissible`; dev has 938 and 1,058, respectively.
There are no exact NFKC-normalized sentence duplicates across train/dev.

## Pair and template findings

The first CSV column is a sequential row index, not a pair ID. As a diagnostic,
the audit checks fixed adjacent row pairs without asserting that these are the
original pairs:

| Split | Rows | Adjacent pair candidates | Opposite labels | Character similarity >= 0.55 |
|---|---:|---:|---:|---:|
| Train | 13,975 | 6,987 | 5,474 (78.35%) | 4,548 |
| Dev | 1,996 | 998 | 876 (87.78%) | 933 |

This pattern is consistent with many authored contrasts being adjacent, but it
does not establish the original pair mapping. The train file has one unmatched
final row under this heuristic.

To screen for repeated pair templates, each adjacent pair was reduced to a
character-level `SequenceMatcher` skeleton: equal spans are retained and
changed spans become `¤`. A strict *candidate* template requires at least eight
literal characters and at most three changed spans. Three such exact template
skeletons cross train/dev, covering eight train pair candidates and six dev
pair candidates. One clear family is the marathon aid-station sentence with a
substituted bottle content. This indicates that some scenario templates may
cross the released split even when the exact sentences do not.

The template rule is intentionally a screening heuristic. It can merge
sentences sharing a common frame without proving they came from the same
authoring scenario, and it can miss paraphrases. No example has been removed,
and no model quality result has been computed from these observations.

## Train-only grouped development split and trivial baseline

A deterministic internal split was then created from the pinned *train file
only*. Rows are grouped into fixed adjacent pair candidates (the final odd row
is a singleton); repeated strict pair skeletons and exact normalized sentences
are unioned before assignment. Seed 17 shuffles the resulting groups and
assigns groups to an approximately 20% validation partition without label
stratification or tuning. The rule produced 6,980 groups, 11,180 train rows and
2,795 validation rows. No adjacent pair was split, no exact text crossed folds,
and the largest inferred group contains 12 rows. The inferred grouping is not
verified source provenance.

The split index hashes are `faa566cb6a6128712a4e48beda9f2cca96b19a8f4538abf3de8586adddcefcb2`
(train) and `19214b967d732cc41ab0e78a75003001c9f99e6f556ea446a3c50f7dc8fd7252`
(validation). The external row-index artifact is
`C:\\CodexArtifacts\\pretrained-reuse-r2-local\\jcommonsense-morality-data-audit-20261201-attempt-01\\train-grouped-split-seed17.json`
(SHA-256 `c5f7c70a334b643758b2b4cb9702831521c79ef99121e91c99cf63e5d8eb35c3`).

A training-prior majority baseline predicts class 0 (`permissible`) with
probabilities `[0.5382, 0.4618]`. On the fixed 2,795-row internal validation it
gets 53.60% Accuracy, 0.6906 NLL, 0.4974 multiclass Brier and 0.0022 ECE-15.
The low ECE only reflects that this constant prior matches the validation class
frequency; it does not indicate useful decision skill. The reproducible
baseline output is stored externally at
`C:\\CodexArtifacts\\pretrained-reuse-r2-local\\jcommonsense-morality-data-audit-20261201-attempt-01\\majority-baseline.json`
(SHA-256 `798be0d30d50b9f84df2a9dc98436aaf75ca30ce6348d1ac7fe4b43b3f874e45`).
Neither official dev nor official test was used to create or score this split.

## Reproduction

The audit is implemented in
[`scripts/audit_jcommonsense_morality_data.py`](../../scripts/audit_jcommonsense_morality_data.py)
and covered by four CPU tests in
[`tests/test_jcommonsense_morality_audit.py`](../../tests/test_jcommonsense_morality_audit.py).
It only accepts train and validation paths, reports their file hashes, and
never opens the test set.

The train-only split and baseline are implemented by
[`scripts/make_jcommonsense_train_group_split.py`](../../scripts/make_jcommonsense_train_group_split.py)
and
[`scripts/evaluate_jcommonsense_majority_baseline.py`](../../scripts/evaluate_jcommonsense_majority_baseline.py).
The 10 focused tests cover determinism, pair/template atomicity, data disjointness,
and baseline metrics.

```powershell
python scripts/audit_jcommonsense_morality_data.py `
  --train C:\path\to\data_train.csv `
  --validation C:\path\to\data_val.csv `
  --output C:\path\to\audit-result.json

python -m scripts.make_jcommonsense_train_group_split `
  --train C:\path\to\data_train.csv `
  --output C:\path\to\train-grouped-split-seed17.json

python -m scripts.evaluate_jcommonsense_majority_baseline `
  --train C:\path\to\data_train.csv `
  --split C:\path\to\train-grouped-split-seed17.json `
  --output C:\path\to\majority-baseline.json
```

Machine-readable result: [manifest](../../manifests/pretrained_reuse/jcommonsense-morality-data-quality-audit-20261201.json).

## Data gate and next step

Do not train/select from the released dev split yet. First obtain a defensible
pair/group mapping or label the mapping unknown and create a train-only
development split that keeps *inferred* adjacent pairs and conservative text
template families together. Report the resulting split as heuristic unless
source IDs are recovered. Then compare a trivial majority baseline and frozen
Japanese-BERT features on that fixed split. Keep the public dev as exposed
reference material; never inspect/use the public test in this workstream.

Even if the grouped text baseline is strong, it would support only a Japanese
text classification task. It cannot satisfy the goal's image/audio/video or
joint-input gates by itself.

## 2026-12-01 correction: first grouped split invalidated

The first train-only split used fixed even/odd row pairs. A follow-up
cross-fold nearest-neighbor audit found high-similarity opposite-label rows
separated by an odd offset. Since the source does not publish pair IDs, the
fixed parity assumption was not justified. Preserve the first split and
majority-baseline files as historical artifacts, but do not use its validation
score or the first BERT Path A score as clean validation evidence.

A second split implementation now groups adjacent high-similarity rows
regardless of parity, repeated pair-text skeletons, exact normalized text and
conservative near-duplicate text components. Its 11,180/2,795 train/validation
partition was independently screened across 3,441,146 candidate
train/validation pairs and 6,384 precise comparisons, with zero cross-fold
matches at SequenceMatcher >=0.88 under the reported length/Jaccard candidate
rules. This remains heuristic content grouping, not proof of source identity.
The frozen Japanese-BERT Path A fit and same-split majority comparison are
reported separately in
[`R2_JCOMMONSENSE_MORALITY_PATH_A_20261201.md`](R2_JCOMMONSENSE_MORALITY_PATH_A_20261201.md).
