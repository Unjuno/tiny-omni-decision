# RoboCasa365 five-task raw target support audit — 2026-12-08

## Finding

The frozen 194-train-group / 49-validation-group split was checked directly
against the five pinned LeRobot archives, rather than relying only on the
earlier metadata aggregation. All five archive SHA-256 values matched the
frozen receipt. Across all task/split cohorts, observations contain 16 state
dimensions (14 vary) and actions contain 12 dimensions (7 or 11 vary,
depending on the task). This is real dense action supervision for a narrow
video+state+instruction-to-action pilot.

It is **not** a high-quality Decision benchmark. Rewards are positive in only
about 0.9–3.9% of frame rows, although every selected episode contains at least
one positive reward. `done` is true at the episode terminal row for every
selected episode, so it does not supply a balanced success/failure label.
There are no supplied action alternatives or option-probability targets.
Validation remains only 8–14 scene groups per task. The evidence supports a
carefully scoped action-prediction probe after task semantics and controls are
fixed; it does not justify a shared-latent multimodal quality claim or product
fit.

## Exact split support

| Task | Split | Episodes / scene groups | Frames | Variable state dims / 16 | Variable action dims / 12 | Reward-positive frames | Episodes with reward / terminal |
|---|---|---:|---:|---:|---:|---:|---:|
| ChooseRipeFruit | train | 43 / 42 | 18,474 | 14 | 7 | 3.724% | 43 / 43 |
|  | validation | 8 / 8 | 3,258 | 14 | 7 | 3.929% | 8 / 8 |
| GetToastedBread | train | 52 / 48 | 80,160 | 14 | 11 | 1.038% | 52 / 52 |
|  | validation | 11 / 11 | 18,168 | 14 | 11 | 0.969% | 11 / 11 |
| MultistepSteaming | train | 48 / 46 | 80,823 | 14 | 11 | 1.351% | 48 / 48 |
|  | validation | 10 / 10 | 18,571 | 14 | 11 | 0.937% | 10 / 10 |
| PortionOnSize | train | 46 / 45 | 56,259 | 14 | 11 | 1.310% | 46 / 46 |
|  | validation | 9 / 9 | 10,835 | 14 | 11 | 1.329% | 9 / 9 |
| SizeSorting | train | 36 / 35 | 21,609 | 14 | 7 | 2.675% | 36 / 36 |
|  | validation | 14 / 14 | 8,104 | 14 | 7 | 2.764% | 14 / 14 |

Frame counts are correlated observations, not independent sample counts.
Across each split the raw data carries 12 action columns, but several are
constant zero for some task families. Reward-positive episode counts do not
mean all episodes are successful: the source documentation and current audit
do not establish that interpretation. The `done` flag is an episode boundary,
not a quality label.

`MultistepSteaming` is especially weak for instruction generalization: 41
instruction IDs appear in 46 train scene groups, 9 IDs appear in 10 validation
groups, and only 3 IDs occur on both sides. Most validation instruction IDs
therefore lack train support. The existing group split must remain frozen;
this is a data limitation to report, not a reason to reshuffle after seeing
the result. Other task families have much denser instruction-ID overlap, but
their validation group counts are still small.

## Reproduction and provenance

- Dataset revision: `522e4ffa3bb9d9729f79b241c65fc9e589f2659c`, CC BY 4.0.
- Split source artifact SHA-256:
  `e058665a2f2065e82c48769d99cb5d7884ff4ba45fefcef86a6e7c6fac375722`.
- Canonical split SHA-256:
  `9afcd483248ecf37eb549e4bdbdcd95039163201c30bde0c9b3fda80ad5ba09d`.
- Full target support artifact (kept outside Git):
  `D:/CodexArtifacts/pretrained-reuse-r2-local/robocasa365-five-task-union-20261208-attempt-05/target-support-audit.json`.
- Artifact SHA-256:
  `3f39abbb05634f7a8b0697078f1feeae84530cea90c5d2a18264382586884fec`.
- Runtime: Python 3.11.9, PyArrow 25.0.1, NumPy; CPU only. No package was
  installed or upgraded. All five source tarballs were rehashed against the
  pinned receipt before the selected split episodes' Parquet targets were
  read. No media decoder, model, GPU, or cloud compute was used.
- Tests: 4 focused CPU tests pass; Ruff passes.

The earlier split note correctly records that its selected Python runtime
lacked PyArrow. A later check found a separate existing Python 3.11 runtime
with PyArrow already installed; that runtime was used for this direct audit.
No historical report or frozen artifact was overwritten.

## Next data gate

Before fitting, define one primary action target (including temporal sampling,
action normalization, loss, and episode-level aggregation) and compare it with
simple controls that omit image, state, or instruction input. Keep all splits
scene-grouped. Report scene-level uncertainty and do not treat the small
validation set as a 95–98% general benchmark. Sparse rewards and terminal flags
may be auxiliary targets only after the intended prediction point and label
meaning are specified. Do not add audio/video branches or loss-balancing
machinery until a rights-cleared paired-input task provides the corresponding
targets and a split with enough independent groups.

No model fitting or checkpoint selection was performed in this audit.
