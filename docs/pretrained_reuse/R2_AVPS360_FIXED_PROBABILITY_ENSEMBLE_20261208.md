# AVPS-360 fixed probability ensemble diagnostic — 2026-12-08

## Question and disposition

The user proposed combining modality-specific outputs, either by ensembling or
by learning a cross-attention integration layer. Before adding another model
or loss, this CPU-only diagnostic tested the least expensive fixed candidate:
the arithmetic mean of the existing audio-only and video-only eight-sector
probabilities (`0.5 * audio + 0.5 * video`). No weight was searched or selected.

**Do not adopt this 50:50 ensemble for this task.** On the existing 2,606
source-TRAIN out-of-fold (OOF) decisions, adding audio probability reduced
modal-sector Top-1 accuracy by 11.55 percentage points compared with the
video-only branch. Its Brier and ECE improved, but a fixed `0.5 * video + 0.5
* uniform` comparator preserved Top-1 and improved NLL, Brier and ECE more.
This is not evidence that a learned fusion is impossible; it shows this data
and fixed readouts do not justify cross-attention or an audio output-loss
branch yet.

## Data and integrity

- Source task and frozen folds: the existing AVPS-360 fixed-sector Path A
  study; source-TRAIN only, leave-one-room-out across six rooms and 49
  recordings. It is an exposed development diagnostic, not a blind result.
- Input file: `C:/CodexArtifacts/pretrained-reuse-r2/avps360-sector-path-a-v1-attempt-03/oof-predictions.jsonl`.
- Expected and observed SHA-256:
  `d432e00ceb1ae8f4393761084cabb8807f50f886ebffd4272be3fdb147f6fb56`.
- Five arms were present: audio-only, video-only, additive audio+video,
  additive audio-shuffled, and additive video-shuffled. The IDs, room,
  recording, and soft target distributions matched exactly across arms;
  each arm had 2,606 rows. Every prediction/target vector had eight finite,
  nonnegative values summing to one.
- All reported aggregates were recomputed from those saved per-example
  probabilities using the existing Path A metric implementation. No source
  media, feature arrays, evaluation annotations, or model weights were loaded.
- No training, inference, calibration, hyperparameter search, or GPU use.

The target is the distribution of visible active-person mask-area centroid
sectors for a five-second sound-class query. It is not a generic audio-visual
Decision target. A separate source-track audit found that 2,067/2,606 (79.3%)
decisions have only one visible track for the queried class; the aggregate-mask
target usually does not identify a particular acoustic event. This task
construction is a major reason not to interpret the ensemble as a broad test
of audio-video complementarity. See
[`R2_AVPS360_SOURCE_TRACK_TARGET_QUALITY_AUDIT_20261208.md`](R2_AVPS360_SOURCE_TRACK_TARGET_QUALITY_AUDIT_20261208.md)
and the original [Path A protocol/results](R2_AVPS360_SECTOR_PATH_A_RESULTS_20261208.md).

## Fixed results

All probabilities are evaluated against the soft mask-derived target.
“Top-1” compares the predicted top sector with the target's modal sector;
“occupancy” is the target probability assigned to the predicted top sector.
Lower is better for NLL, Brier and ECE.

| Output | Top-1 | Expected occupancy | NLL | Brier | ECE |
|---|---:|---:|---:|---:|---:|
| Audio only | 15.43% | 14.95% | 6.2130 | 1.2979 | 0.6330 |
| Video only | **39.26%** | **38.39%** | **2.6571** | 0.8581 | 0.3522 |
| Existing additive audio+video | 30.35% | 29.54% | 7.0808 | 1.1178 | 0.5648 |
| Fixed probability mean, audio/video 50:50 | 27.71% | 26.81% | 2.6962 | **0.8269** | 0.2573 |
| Fixed video/uniform mean, 50:50 | **39.26%** | **38.39%** | **1.7858** | **0.6883** | **0.0777** |
| Existing additive fusion, audio shuffled | 30.28% | 29.63% | 6.9844 | 1.1184 | 0.5666 |
| Existing additive fusion, video shuffled | 23.98% | 23.74% | 8.9670 | 1.2461 | 0.6259 |

Relative to video-only, the fixed 50:50 ensemble changed Top-1 by `−11.55 pp`,
occupancy by `−11.58 pp`, NLL by `+0.0391`, Brier by `−0.0312`, and ECE by
`−0.0949`. A 5,000-replicate paired bootstrap resampling the six rooms gave
the ensemble-minus-video Top-1 interval `[-17.10, -7.46] pp` and occupancy
interval `[-16.44, -7.64] pp`; the room-level NLL and Brier intervals included
zero. The ECE interval favored the ensemble, but the video/uniform comparator
improved ECE further without changing its decisions. With only six room
clusters these intervals are fragile development diagnostics.

## Audio-content control

To check whether the mean improved because of audio information, a deterministic
cross-recording permutation moved audio-only prediction vectors within the
same room and sound-class stratum. The control covered 2,594/2,606 rows; 12
rows in three sparse strata were omitted because no complete different-record
donor assignment was possible. Across 1,000 fixed-seed valid permutations,
the shuffled-ensemble means were Top-1 `28.01%`, occupancy `27.57%`, NLL
`2.6959`, Brier `0.8227`, and ECE `0.2479`. The unshuffled ensemble on the same
2,594 rows was `27.79%`, `26.90%`, `2.6984`, `0.8259`, and `0.2561`. The
unshuffled predictions did not outperform the cross-recording audio shuffle
distribution. This does not support useful audio-specific contribution for
this task, and the permutation distribution is not a population confidence
interval.

## Interpretation and next data work

This completes one narrowly scoped ensemble comparison, not the multimodal
quality gate. The data/label contract is poorly matched to a claim that both
audio and video are required: most queried classes have a single visible source
track, five classes are imbalanced, clapping has only nine examples, and there
are six rooms. More architecture or a separate audio loss cannot fix that
target mismatch. Do not continue tuning this exposed OOF set.

Before a learned cross-attention or multi-output-loss experiment, require a
newly admitted, source-grouped task with enough independent rooms/recordings,
targets that can be independently checked, and a predeclared both-input-needed
contrast against audio-only, video-only, missing, stale, and shuffled inputs.
For an integrated product claim, this same data gate applies before any
architectural promotion.

## Reproduction and artifacts

Command:

```powershell
python -m scripts.analyze_avps360_probability_ensemble `
  --predictions C:\CodexArtifacts\pretrained-reuse-r2\avps360-sector-path-a-v1-attempt-03\oof-predictions.jsonl `
  --output-dir C:\CodexArtifacts\pretrained-reuse-r2\avps360-probability-ensemble-20261208-attempt-01
```

- Reproducer: `scripts/analyze_avps360_probability_ensemble.py`.
- Focused tests: `tests/test_avps360_probability_ensemble.py` (3 passed).
- Local output: `C:/CodexArtifacts/pretrained-reuse-r2/avps360-probability-ensemble-20261208-attempt-01/`.
- `ensemble-predictions.jsonl` SHA-256:
  `d88ac6e19ad18cd7a8a11ce5d05f9ab3fca6765da2498bc2c2bb6276587158dd`.
- `result.json` SHA-256:
  `b36061d2bfdf0f2b620a59db4fa54e75f8d79e04c5bdac0ca948628317efea1a`.
- Machine-readable protocol and result: [manifest](../../manifests/pretrained_reuse/avps360-fixed-probability-ensemble-20261208.json).
- Wall time was about 21 seconds on Python 3.11.9 / NumPy 2.4.6 CPU. No cloud or paid compute.
- Existing Path A model weights, feature caches, predictions, corpus and all
  other runs were read-only. The new prediction/result artifacts are stored
  outside Git.
