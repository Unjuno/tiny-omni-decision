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
and no performance result has been computed from these observations.

## Reproduction

The audit is implemented in
[`scripts/audit_jcommonsense_morality_data.py`](../../scripts/audit_jcommonsense_morality_data.py)
and covered by four CPU tests in
[`tests/test_jcommonsense_morality_audit.py`](../../tests/test_jcommonsense_morality_audit.py).
It only accepts train and validation paths, reports their file hashes, and
never opens the test set.

```powershell
python scripts/audit_jcommonsense_morality_data.py `
  --train C:\path\to\data_train.csv `
  --validation C:\path\to\data_val.csv `
  --output C:\path\to\audit-result.json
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
