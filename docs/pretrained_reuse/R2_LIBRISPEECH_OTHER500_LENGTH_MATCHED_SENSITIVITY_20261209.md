# LibriSpeech Hard-Negative Length-Matched Sensitivity (2026-12-09)

## Purpose and limits

The original 352-item train-other-500 evaluation retained every option, but 13
random-condition candidates exceeded the Path A runtime's 64-token cap; no hard
candidate did. This CPU-only post-hoc analysis uses the already saved
predictions and the exact local MiniLM tokenizer to isolate 339 paired queries
whose eight options (four in each condition) all fit the cap. It does not load
model weights, run inference, train, calibrate, select a checkpoint, or access
sealed audit data. The original 352-item result remains the primary record.

The data-quality issue is real: the original random condition had a
condition-specific truncation disadvantage. On the common-length subset,
however, the hard condition's Accuracy difference remains uncertain, while its
NLL is lower under the specified paired-speaker bootstrap. This does not show
that hard distractors are generally easier or establish performance beyond
this fixed evaluation bank.

## Method and integrity

The script verifies the frozen dataset, examples, runtime bundle, original
evaluation report, and both saved prediction files against the existing
receipts. It checks every prediction row against its example ID, speaker, and
target before filtering. Token counts use the bundle-pinned tokenizer
`sentence-transformers/paraphrase-MiniLM-L3-v2@4ca70771034acceecb2e72475f72050fcdde4ddc`
on the runtime text `Candidate answer: {option}.`, without truncation.
An example is retained only if all eight candidate texts fit within 64 tokens.

This retains 339 of 352 paired queries and excludes 13; each excluded row has
an overlength random candidate. The retained sample-ID hash is
`b0b0d08ffed0a2c580fe0f83a6f943125c986d27b03d2e7f7b3462d98418014d`, and the
excluded-ID hash is
`9c61c9ccd1cf0844af2dea62ca8dfeeb016c6928ef463c28b2e70b2d68d287fd`.
Recomputed full-cohort metrics match the original receipt before the subset is
scored.

The paired bootstrap resamples 339 query speakers with replacement for 10,000
replicates (seed 17), comparing hard minus random. Its unit is the query
speaker, conditional on the fixed materialized choice banks. The donor-bank
graph is connected, so this bootstrap does not capture uncertainty from
choice-bank construction or provide independent donor cohorts.

## Results

| Condition | Cohort | n | Accuracy | NLL | Brier | ECE (15 bins) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Random distractors | Original | 352 | 0.2074 | 2.9419 | 1.1440 | 0.4706 |
| Hard distractors | Original | 352 | 0.2188 | 2.7611 | 1.1288 | 0.4955 |
| Random distractors | Length-matched | 339 | 0.2094 | 2.9433 | 1.1413 | 0.4690 |
| Hard distractors | Length-matched | 339 | 0.2242 | 2.7260 | 1.1176 | 0.4877 |

| Metric (hard minus random) | Bootstrap mean | 95% percentile interval |
| --- | ---: | ---: |
| Accuracy | +0.0150 | [-0.0324, +0.0619] |
| NLL | -0.2180 | [-0.4224, -0.0141] |
| Brier | -0.0241 | [-0.0827, +0.0356] |
| ECE | +0.0183 | [-0.0341, +0.0719] |

Only the NLL interval excludes zero in this fixed-bank analysis. Accuracy,
Brier, and ECE intervals include zero. Both conditions remain below four-choice
chance Accuracy (25%), and calibration remains poor. The matched result
therefore narrows the original interpretation: random-option truncation is a
known fairness flaw in the full-cohort comparison, but it does not explain
away the observed NLL difference. It still provides no basis for a broad
speech-quality or product claim.

## Reproduction and artifacts

The analysis script is
[`analyze_librispeech_hard_negative_length_sensitivity.py`](../../scripts/pretrained_reuse/analyze_librispeech_hard_negative_length_sensitivity.py).
Run it from the repository root with the pinned local dataset, evaluation,
and runtime bundle paths:

```powershell
$env:PYTHONPATH = "src;."
python -m scripts.pretrained_reuse.analyze_librispeech_hard_negative_length_sensitivity `
  --dataset-dir C:/CodexArtifacts/librispeech-other500-audio-hardneg-20261209-attempt-01 `
  --evaluation-dir C:/CodexArtifacts/librispeech-other500-audio-hardneg-eval-20261209-attempt-01 `
  --bundle-dir C:/CodexArtifacts/pretrained-reuse-r2/path-a-audio-multiquery-runtime-bundle-v2 `
  --output-dir C:/CodexArtifacts/librispeech-other500-hardneg-length-sensitivity-20261209-attempt-01
```

The machine-readable result is stored outside Git at
`C:/CodexArtifacts/librispeech-other500-hardneg-length-sensitivity-20261209-attempt-01/result.json`.
Its SHA-256 is
`05cfe595dffe777db4004e55c36a24e57c91a821c32c09833f68877e513a51ef`.
The input and script hashes are recorded in
[`librispeech-other500-hardneg-length-sensitivity-20261209.json`](../../manifests/pretrained_reuse/librispeech-other500-hardneg-length-sensitivity-20261209.json).
No media, model weights, or prediction files are copied into Git.
