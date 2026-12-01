# Fixed FLEURS audio probability-mixture diagnostic — 2026-12-01

## Question and scope

The user proposed combining multiple outputs, potentially with a learned fusion
layer. Before adding trainable architecture, this diagnostic checks whether a
simple fixed probability mixture of two already-saved readouts is useful on the
existing audio task. The mixture is defined as the arithmetic mean of the
expanded joint readout and the prior joint reference, with weights fixed at
0.5/0.5. This is a post-hoc diagnostic on outputs that had already been
observed, not a preregistered experiment. There was no weight fitting,
calibration, temperature tuning, model
loading, training, or checkpoint selection.

The input was the previously observed LibriSpeech dev-clean prediction file:
1,938 utterances, 40 target speakers, with the same four options in both arms
for each sample and distractor condition. This cohort is exposed development
data; the diagnostic is post-hoc and exploratory, not blind validation. It does
not establish quality on unseen audio or general multimodal decisions.

## Results

| Distractors | Readout | Accuracy | NLL | Brier | ECE-15 | Mean confidence |
|---|---|---:|---:|---:|---:|---:|
| Random | Expanded joint | 46.75% | 1.6301 | 0.7640 | 0.2764 | 0.7439 |
| Random | Prior joint | 46.18% | 1.7267 | 0.7923 | 0.2908 | 0.7525 |
| Random | Fixed 50:50 mixture | 49.02% | 1.4240 | 0.6979 | 0.1872 | 0.6767 |
| Hard | Expanded joint | 44.12% | 1.7098 | 0.7981 | 0.2749 | 0.7160 |
| Hard | Prior joint | 39.01% | 1.9809 | 0.8877 | 0.3417 | 0.7317 |
| Hard | Fixed 50:50 mixture | 43.24% | 1.5782 | 0.7635 | 0.2248 | 0.6543 |

Speaker-cluster paired bootstrap (40 speakers, 2,000 resamples, seed 17) for
mixture minus expanded joint:

| Distractors | Accuracy difference (95% CI) | NLL difference (95% CI) | Brier difference (95% CI) | ECE difference (95% CI) |
|---|---:|---:|---:|---:|
| Random | +2.27 pp `[+0.39, +4.31]` | -0.206 `[-0.259, -0.155]` | -0.066 `[-0.090, -0.044]` | -0.089 `[-0.110, -0.067]` |
| Hard | -0.88 pp `[-2.61, +0.94]` | -0.132 `[-0.180, -0.083]` | -0.035 `[-0.053, -0.017]` | -0.050 `[-0.070, -0.033]` |

The mixture reduced confidence and improved NLL, Brier, and ECE on both
conditions. Accuracy improved on random distractors; on hard distractors the
point estimate was 0.88 percentage points lower than the expanded readout, with
an interval spanning zero. Thus, the fixed combination is a promising
calibration/robustness observation on this exposed task, not a uniformly better
classifier and not evidence that a learned cross-attention fusion layer is
needed. Hard-condition accuracy remains 43.24%, far below the project's
aspirational 95–98% target.

The bootstrap resamples target-speaker clusters and pairs identical sample
IDs. Reused distractor text may create residual dependence. Since these results
were observed before this post-hoc mixture, they cannot support model selection
or a claim of generalization. Any future learned ensemble needs a new untouched
speaker/source evaluation set and a predeclared selection protocol.

## Reproduction and artifacts

- Prediction input SHA-256: `7858a35561138fa513451c5bae7ad4bc13a036fd85d13376c655c0a3d08350b0`.
- Script: `scripts/pretrained_reuse/analyze_fixed_audio_probability_ensemble.py`;
  CPU tests: `tests/test_fixed_audio_probability_ensemble.py`.
- Command: `python -m scripts.pretrained_reuse.analyze_fixed_audio_probability_ensemble --predictions C:/CodexArtifacts/pretrained-reuse-r2-active/fleurs-patha-librispeech-transfer-20261201-attempt-01/predictions.jsonl --output C:/CodexArtifacts/pretrained-reuse-r2-active/fleurs-fixed-ensemble-20261201-attempt-01/results.json --expected-predictions-sha256 7858a35561138fa513451c5bae7ad4bc13a036fd85d13376c655c0a3d08350b0 --replicates 2000 --seed 17`.
- Result SHA-256: `890338f6d72e5a105756a54fe66329529c3d606e9089ac20afac51906744423d`.
- CPU tests: 5 passed for this diagnostic; Ruff clean. No GPU, model load,
  training, or cloud compute used.

See the [machine-readable receipt](../../manifests/pretrained_reuse/fleurs-fixed-probability-ensemble-20261201.json).
