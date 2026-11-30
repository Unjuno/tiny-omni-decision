# Clotho-AQA soft-vote label experiment — 2026-11-30

## Question and scope

Does training the small Decision readout against the three-rater vote fraction,
rather than the frozen majority label, improve grouped out-of-fold behavior on
Clotho-AQA? This is a label-policy diagnostic motivated by the 41.8% 2:1
disagreement rate in the separate TRAIN label audit. It is not a new audio
benchmark, a blind result, or evidence about other modalities.

Only the frozen original `train.json` rows were loaded: 2,312 questions, 578
audio sources, and 387 uploader groups. All rows were retained. Five folds
were assigned by normalized uploader group with seed 17. Each arm used the same
cached frozen 384-dimensional EfficientAT audio and MiniLM question features,
same 49,409-parameter scorer, seed, AdamW settings, 24 epochs and per-fold
validation-NLL checkpoint rule. The only planned factor was the training
target: majority-label cross entropy versus cross entropy against the
three-vote soft distribution. The OOF evaluation target remained the majority
label; vote-fraction NLL/Brier were reported separately.

The original calibration, validation, publisher validation/test, and sealed
audit partitions were not loaded or scored. This train pool has been used in
earlier development, so grouped CV reduces within-run group leakage but does
not make the result blind or independent of prior model development.

## Pipeline issue found and preserved

The initial direct-script invocation failed before creating an output directory
because the repository-root `scripts` namespace was not importable from the
script's nested path. The recorded working invocation uses `python -m` from the
repository root; no data or model work occurred in that failed launch.

Attempt 01 was run into a separate output directory and retained. It is
invalid: feature standardization included the two categorical option-ID
channels and normalized each option position separately, erasing the
`[No, Yes]` identity signal. Both arms consequently emitted probability 0.5.
The exact outputs remain at
`C:/CodexArtifacts/pretrained-reuse-r2/clotho-softvote-traincv-20261130-attempt-01/`.
No metric from that attempt is interpreted as model performance.
Attempt-01 `result.json` SHA-256:
`50ae0d932c8b9097e0b69be1080e4dec87432f38571536f746b1f5446bcf2c4a`.

The runner was fixed to standardize only the continuous 768 encoder features
using the fold's training rows, while passing the two option-ID channels
through unchanged. Tests now assert that option IDs survive normalization.
Attempt 02 used that correction, but inspection found its fold allocation was
skewed (held-out folds contained 19 versus 91–93 uploader groups). Its outputs
are retained at
`C:/CodexArtifacts/pretrained-reuse-r2/clotho-softvote-traincv-20261130-attempt-02/`
and are reported below as a sensitivity record, not as the primary comparison.
Attempt-02 hashes: `protocol.json` `4192c824876b0de5771e05fda9e32f3534166c2080c1cecb3f64c5269071eec3`,
`fold-assignment.json` `10fd09bb9cf0ae3fbaff35ff1c1f01a4af3230565741bfd55f5a51389ccd5c86`,
`oof-predictions.jsonl` `67a7b7626ba8e1ca6efe0dd21da61904aab2a18391dfed1d9fc317fcfa054fba`,
and `result.json` `65efb7d0d05d035d7deeb36f050802892a13158fca9310d1f1ff75ea15a5fa21`.
The allocator was then changed to fixed-target greedy group balancing and
verified before the final run: the five held-out folds contain 460/464/464/464/
460 rows and 75/78/78/78/78 groups. Attempt 03 was written to a third new
directory; neither earlier attempt was overwritten. This correction was based
on split structure, before inspecting attempt-03 metrics.

## Corrected run

Command, from repository root:

```powershell
$env:CUDA_VISIBLE_DEVICES=''
python -m scripts.pretrained_reuse.fit_clotho_soft_vote_train_cv `
  --train-json C:\CodexArtifacts\pretrained-reuse-r2\clotho-aqa-development-split-01\train.json `
  --text-feature-dir C:\CodexArtifacts\pretrained-reuse-r2\clotho-aqa-question-features-01 `
  --audio-feature-dir C:\CodexArtifacts\pretrained-reuse-r2\clotho-aqa-audio-features-01 `
  --output-dir C:\CodexArtifacts\pretrained-reuse-r2\clotho-softvote-traincv-20261130-attempt-03
```

CPU-only, no GPU, cloud, media acquisition, calibration, or external evaluation.
Python 3.11.9, PyTorch 2.6.0+cu124, NumPy 2.4.6. Wall time 34.17 seconds;
3,600 optimizer updates and 443,904 training-example presentations across
both arms and all folds. Each fold held out 75–78 complete uploader groups
(460–464 examples). The 24-epoch best checkpoints
were selected independently within each fold using that fold's majority-label
NLL.

Runner SHA-256: `bab221bd796b4223ab11015f65e3e53e03051f88cd247fcc78f2c73c852fc042`.

Input hashes:

| Input | SHA-256 |
|---|---|
| Original TRAIN JSON | `4b3ee6fe483d20e55e32de47d491d946538df82ef7ce45698ec764d6aa0f1df3` |
| TRAIN question features | `de5350436373fae94872afe58f33909d5e8408ec700828c162831a6583c74296` |
| Frozen audio features | `fe0b7adafb4841a107015a9f7ac014490bccec0f61d23b49f56fc9d6e18fc0b4` |

Attempt-03 receipt hashes:

| Artifact | SHA-256 |
|---|---|
| `protocol.json` | `b3ced2ab5b1dd78bdaf6ee9329f10c3f2a1c5a6afcac38be74e12bd99f9bad5e` |
| `fold-assignment.json` | `1edf75695ef2849965d4d0aa98e6a40a97c7d13adbf0bf2e986a38ada1f48c39` |
| `oof-predictions.jsonl` | `ecb31337a84e1471b91babbcdedad4ba5e9d03ddda1ef3edaeb8a7ae3ff525a5` |
| `result.json` | `28e786ef5a74a49e15ad179f4146909cf6dde05dc5feeccd33a7b06ec0d4c32d` |

## OOF results

All metrics below use the same 2,312 out-of-fold TRAIN predictions and frozen
majority labels, except the explicitly named fractional-vote metrics.

| Training target | Accuracy | Balanced Accuracy | NLL | Brier | ECE |
|---|---:|---:|---:|---:|---:|
| Majority | 67.86% | 65.94% | 0.6103 | 0.4202 | 0.0368 |
| Three-vote soft target | 68.47% | 66.93% | 0.5993 | 0.4107 | 0.0289 |

Paired uploader-cluster bootstrap (10,000 resamples, seed 17), soft minus hard:

| Metric | Difference | 95% percentile interval |
|---|---:|---:|
| Accuracy | +0.61 pp | −0.63 to +1.83 pp |
| Balanced Accuracy | +0.99 pp | −0.23 to +2.22 pp |
| NLL | −0.0110 | −0.0194 to −0.0027 |
| Brier | −0.0096 | −0.0167 to −0.0025 |
| ECE | −0.0079 | −0.0221 to +0.0109 |

By disagreement stratum, soft-target training improved unanimous-item
Accuracy from 73.59% to 75.37% and NLL from 0.5397 to 0.5213. On 2:1 items,
Accuracy moved from 59.79% to 58.75%; NLL improved only 0.0006 (0.7097 to
0.7091) and Brier improved 0.0019 (0.5060 to 0.5041). This mixed pattern does
not show that soft targets resolve ambiguous examples. Fold-level selected epochs and all
learning curves are in `result.json` outside Git.

For transparency, attempt 02's skewed-fold OOF table was: majority versus
soft-target Accuracy 68.47% versus 69.03%, NLL 0.6069 versus 0.5952, Brier
0.4178 versus 0.4070; its uploader-bootstrap NLL interval for the difference
was −0.0204 to −0.0032. Because the held-out fold sizes were highly unequal,
this is not pooled with the balanced attempt-03 result or treated as
replication.

## Interpretation and next step

Within this previously used TRAIN pool, soft-vote targets produced modestly
better OOF NLL and Brier, with uploader-bootstrap intervals excluding zero;
Accuracy uncertainty includes zero and ECE is inconclusive. On 2:1 examples,
Accuracy fell while NLL/Brier changed only slightly. Treat this as a
hypothesis-generating indication that preserving label uncertainty may help
overall probability quality, not as a selected training policy. Do not change
the frozen benchmark labels or tune against
exposed validation. A follow-up needs a newly admitted, rights-cleared,
uploader-disjoint cohort and a predeclared label target before it can confirm
generalization.

The result reinforces that data definition and agreement quality are central:
the task is audio-plus-question answerability under annotator votes, and
neither this experiment nor the earlier narrow probes demonstrates general
audio reasoning or multimodal capability. R2 and the 4-modality quality gates
remain open.

Focused checks: `python -m pytest tests/test_clotho_soft_vote_train_cv.py -q`
(4 passed); Ruff passed for the runner and tests.
