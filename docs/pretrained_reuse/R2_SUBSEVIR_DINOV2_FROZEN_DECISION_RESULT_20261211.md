# sub-SEVIR frozen DINOv2 Decision result — 2026-12-11

## Data-provenance qualification added 2026-12-11

A follow-up coordinate-only audit found that the Zarr `n_samples` CF absolute
timestamps mostly fall outside the original catalog event windows: 2,563 / 60,000
TRAIN rows (4.27%) and 499 / 11,527 validation rows (4.33%) match a catalog
offset within 60 seconds. Using the pinned upstream reader's canonical
-120-to-+120-minute frame offsets instead yields 2,780 TRAIN rows (4.63%) and
477 validation rows (4.14%). Only 173 / 5,000 TRAIN events and 31 / 1,000
validation events have all rows matching the event-specific catalog offsets.
Relative 5-minute coordinate steps are present for most events, but the
absolute-time provenance is unexplained.
No feature or label array, prediction, checkpoint, or source dataset was
modified during this audit. See the
[coordinate provenance recheck](R2_SUBSEVIR_CF_TIME_PROVENANCE_RECHECK_20261211.md).

The metrics below remain the observed result on publisher Zarr rows. Read them
as **per-row classification of publisher lightning-labels**; verified
same-time meteorological detection, sequence modeling, and forecasting are
not established. The audit also does not independently verify feature-to-label
alignment against original source timestamps.

## Result

A frozen-feature Path A experiment completed on the publisher TRAIN and
publisher validation partitions. A fixed 385-parameter logistic readout was
fitted separately on each of three input views from the same pinned DINOv2-S
encoder. This is a **per-row binary lightning-label classification** probe;
it is not a verified forecast task or a general multimodal Decision benchmark.

The combined satellite-plus-radar view was best on validation Accuracy, NLL
and Brier, while its ECE was slightly worse than both single-family views. The
validation result is development evidence, not a blind test or product-quality
claim. No validation metric was used to tune the readout, select checkpoints,
or calibrate probabilities.

| View | Train Accuracy | Validation Accuracy | Validation NLL | Validation Brier | Validation ECE (15 bins) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Satellite only | 0.8849 | 0.8815 | 0.2832 | 0.0864 | 0.0241 |
| Radar only | 0.9075 | 0.8811 | 0.2767 | 0.0852 | 0.0252 |
| Combined | 0.9112 | **0.8949** | **0.2531** | **0.0774** | 0.0256 |
| Train-prevalence baseline | — | 0.5583 | 0.6922 | 0.2495 | 0.0542 |

Combined validation accuracy is 1.38 percentage points above radar-only and
1.35 points above satellite-only. Its train-to-validation Accuracy gap is
1.62 points; train NLL is 0.2206 versus validation NLL 0.2531. These values
show a modest, task-specific benefit from combining source families, with
some calibration degradation and ordinary development-set uncertainty.

## Dependence-aware uncertainty

The initial paired bootstrap by individual event was superseded as the primary
uncertainty estimate. A metadata-only pass reconstructed the frozen source
groups used by the split-integrity audit: same NOAA episode, or source event
windows overlapping within four hours and with zero spatial bounding-box gap.
Validation has 1,000 events in 512 such candidate groups. We resampled those
512 groups with replacement 2,000 times (seed 17), retaining every frame in
each sampled group. This reduces the chance that nearby events from one storm
are treated as independent evidence.

| Paired contrast (combined minus single view) | Accuracy difference, 95% CI | NLL difference, 95% CI |
| --- | ---: | ---: |
| Combined − satellite only | +0.0133 [0.0031, 0.0233] | −0.0300 [−0.0482, −0.0117] |
| Combined − radar only | +0.0140 [0.0017, 0.0263] | −0.0238 [−0.0483, +0.0003] |

This is a paired comparison on an already-inspected publisher validation set.
It is not a new blind evaluation. The metadata rule may still fail to capture
all physical storm dependence. ECE and Brier confidence intervals were not
estimated.

## Data quality and task limits

- Source: sub-SEVIR v0.1, CC BY 4.0. The outer archive SHA-256 is
  `3c8f89da9f28485dfa0b47f6f3394abe92cbf9be02f5c7bb6ca2deb2d6d05856`;
  the nested publisher validation archive SHA-256 is
  `55fd330d58f13eefbdc6c14113faa2746691c4597219138931d6aef177fe53fe`.
- Publisher TRAIN contains 60,000 rows across 5,000 events (12 rows each).
  Publisher validation contains 11,527 rows across all 1,000 events. Its 87
  incomplete event sequences and four duplicate-timestamp events were
  retained; the frame-level task does not assume 12-frame completeness.
- The pinned metadata audit found 2,911 candidate source groups and zero
  groups crossing publisher TRAIN and validation. This is a source-leakage
  check, not proof of physical-storm independence.
- The binary target `label_1d_class` matches “any positive pixel” in the
  publisher's spatial label mask exactly on the 60,000 TRAIN rows and 11,527
  validation rows. This verifies internal label consistency only; it is not
  independent human adjudication of lightning truth.
- The original SEVIR paper describes aligned GOES-16 imagery, NEXRAD VIL and
  GLM lightning events ([paper](https://papers.neurips.cc/paper_files/paper/2020/file/fa78a16157fed00d7a80515818432169-Paper.pdf)).
  The publisher's [reader code](https://github.com/MIT-AI-Accelerator/neurips-2020-sevir/blob/master/src/data/utils.py)
  defines each lightning frame as flashes from the preceding five-minute
  interval, with a special first-frame duplication. A coordinate-only follow-up
  found that the declared CF timestamps mostly fall outside both the catalog
  event windows and the pinned upstream reader's canonical frame offsets.
  Absolute time is unusable until the publisher transform is explained. Treat
  this result as a per-row classification probe, not verified contemporaneous
  detection; do not design a forecast target from these timestamps. The reader
  implementation is pinned at
  [`eie-sevir/generator.py@eb061805`](https://github.com/MIT-AI-Accelerator/eie-sevir/blob/eb061805d61daba07572da4753a165b0ad64d5c3/sevir/generator.py); this still
  does not establish how sub-SEVIR was transformed.
- Validation positive prevalence is 55.83%, versus 50.41% in TRAIN. This
  shift is reported, not corrected by validation tuning. No records were
  dropped to simplify the evaluation.
- Because the target is derived from a spatial mask and the radar VIL field is
  an input, future work should include target provenance review and a
  separately frozen past-to-future task before making claims about temporal
  world representations.
- The received release has no publisher test partition. The validation labels
  have been inspected; this split cannot be called sealed or blind.

## Frozen encoder and readouts

- Encoder: `facebook/dinov2-small@ed25f3a31f01632728cabb09d1542f84ab7b0056`,
  Apache-2.0, 22,056,576 parameters, weight SHA-256
  `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1`,
  88,249,960 bytes.
- Input map: train-only calibration on 512 deterministic events, with fixed
  clipping percentiles, source-channel renderings and the pinned DINOv2 image
  processor. The exact input-map SHA-256 is
  `c1f856569a7f707a6fb1f5751470e16bdf66247d435a34757c46fd4b24b8308c`.
- For each view, the readout used train-only feature standardization followed
  by binary logistic regression, seed 17, L2 coefficient `1e-4`, and at most
  100 full-batch LBFGS iterations. The same settings were used for all views;
  no validation-based tuning or temperature fitting occurred.
- Each separate readout has 385 parameters and a 5,116–5,122-byte compressed
  artifact. The combined-view model plus the frozen encoder has 22,056,961
  parameters. This is below the project's approximate 100–200M planning
  target, but model-size success does not make the narrow task representative.
- Recomputed probabilities from saved weights and normalization match the
  persisted predictions within `4.77e-7` maximum absolute error.

## Execution and reproducibility

The data extraction implementation is from source commit
`c5cd373879494f517bfac2a9bd282d9b381a8aaf`. Train feature extraction used the
local CUDA device for 672.57 seconds (60,000 rows × three views, 267.63
view-rows/second, 514,243,072-byte peak CUDA allocation). Validation feature
extraction used it for 130.70 seconds (11,527 rows × three views, 264.58
view-rows/second, same measured peak allocation). Readout fitting used about
7.11 seconds summed across the three views; peak CUDA allocation was
294,000,128 bytes. No paid or cloud compute was used. Electricity cost was not
measured.

Runtime recorded by feature extraction: Python 3.11.9, PyTorch 2.6.0+cu124,
Transformers 5.6.2, NumPy 2.4.6, Zarr 2.18.7, float32, RTX 3080 Laptop CUDA.
The full frozen DINO encoder remains required at inference; the tiny readout
alone is not an Omni model.

The readout evaluator source SHA-256 at execution was
`3c678e95a4729b7a3963b5f5d97111b9af2dc82652a2af16c34ca119ed7d56d4`. After
that run, its array conversion was changed to make an explicit tensor copy
instead of passing a read-only NumPy memory map to PyTorch; this removes a
runtime warning and does not alter the saved fit or predictions. The exact
command, feature-manifest hashes, output hashes and execution receipt are in
the external artifact directory below.

Repository verification on this research worktree: Ruff passed for the new
scripts/tests; the full CPU suite passed with 3,467 passed and 11 skipped in
56.17 seconds. The two focused readout-metric/bootstrap tests also passed.

External artifacts (kept out of Git):

- `C:\CodexArtifacts\pretrained-reuse-r2-local\sevir-dinov2-path-a-20261211-attempt-01\train-features-full`
- `C:\CodexArtifacts\pretrained-reuse-r2-local\sevir-dinov2-path-a-20261211-attempt-01\validation-features-full`
- `C:\CodexArtifacts\pretrained-reuse-r2-local\sevir-dinov2-path-a-20261211-attempt-01\validation-source-groups-20261211-attempt-01`
- `C:\CodexArtifacts\pretrained-reuse-r2-local\sevir-dinov2-path-a-20261211-attempt-01\readout-evaluation-20261211-attempt-01`

## Decision and next data gate

This run supports a limited claim: with this rendering and this publisher
label definition, a frozen pretrained visual representation plus a tiny linear
Decision readout transfers to publisher validation, and the combined view
improves Accuracy over either single view. It does not establish temporal
reasoning, task robustness, high-confidence calibration, or 95% quality.

Do not add a shared Lens or merge models on this result. The next useful gate
is to audit target provenance and pre-register a future-lightning task using
past-only inputs, an independently defined horizon and the same source-group
split discipline. It must retain all incomplete sequences through explicit
masks or define a cohort before opening its labels. Any expansion should be
justified by TRAIN coverage and label quality first. No sealed test is
available from this release, and none was accessed.
