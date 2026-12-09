# A2D2 camera/LiDAR/vehicle-bus source screen — 2026-12-09

## Disposition

`REVIEW_NOT_ADMITTED_FOR_QUALITY_FIT`. A2D2 is the strongest candidate in
this screen for a real paired visual/sensor task: synchronized camera, LiDAR,
and timestamped vehicle-bus signals include steering, throttle, brake, and
vehicle state. The publisher states CC BY-ND 4.0 and permits commercial use
subject to its terms. But the high-volume supervised segmentation data and
the sequential bus data are different subsets. The bus-aligned camera/LiDAR
subset has only three continuous city drives and no source-verified
train/validation/test split. This is not sufficient evidence for an independent
quality evaluation or the full multimodal Decision goal.

Do not start feature extraction or fitting from this screen. A narrow
engineering probe may be considered only after the exact sequential release,
license interpretation for derived model artifacts, group plan, and task
contract are resolved. CC BY-ND requirements have not been legally interpreted
for trained model weights here.

## Official source facts

- Official A2D2 data site:
  <https://a2d2-dataset.github.io/>.
- Official AWS Open Data entry:
  <https://registry.opendata.aws/aev-a2d2/>.
- Dataset paper: Geyer et al., *A2D2: Audi Autonomous Driving Dataset*,
  arXiv:2004.06320, <https://arxiv.org/abs/2004.06320>.
- Data license as stated by Audi and the AWS registry: CC BY-ND 4.0; Audi
  states commercial use is permitted subject to the license terms.
- The current public documentation does not state a versioned archive or
  dataset revision identifier. The source content revision and full checksum
  inventory were not accessed. Treat those as `UNKNOWN`.

## Data shape and split mismatch

The paper and current Audi site describe six cameras and five LiDAR units,
with timestamped signals and calibration. Vehicle-bus channels include
translational and rotational speed, acceleration, steering angle, throttle,
brake, odometer, GPS, pitch, and roll.

The paper separates two data populations:

1. **Non-sequential labeled frames:** 41,277 semantic/instance-labeled images,
   of which 12,497 also have 3D boxes. The paper's segmentation experiment
   reports 40,030 images split into 28,015 train / 4,118 validation / 7,897
   test. These are image segmentation records, not a demonstrated paired
   camera-plus-bus Decision split.
2. **Sequential camera/LiDAR/bus data:** 392,556 unannotated images across
   six cameras from three urban drives in Gaimersheim, Munich, and Ingolstadt.
   The paper gives per-drive frame counts and says the bus signals are
   timestamped, with units. This is only three drive-level groups, and no
   official train/validation/test partition for this sequence population was
   found.

The existence of both populations does not establish that the segmentation
labels can be joined to the bus sequence split. Do not infer that join from
matching timestamps or camera names. There are only three sequence-level
groups for the aligned bus data, so any leave-one-drive-out results would have
high uncertainty and cannot support broad quality claims.

## Decision-task potential and data risks

A narrowly scoped task could predict discretized future steering/brake intent
from prior video and vehicle state, with image-only, state-only, fused,
missing, shuffled, and time-offset controls. That target would need an explicit
action binning/option policy, prediction horizon, stale/missing-signal rule,
and safe group split fixed before model fitting. The recorded bus values are
behavioral traces, not independently adjudicated optimal actions or general
Decision labels. State persistence could be a shortcut; compare against
state-only and previous-value baselines.

The paper also describes calibration procedures, including ego-motion
correction and LiDAR-to-camera mapping. Timing IDs across views cannot be
assumed equal. Any future audit must use timestamps and calibration and test
for repeated/overlapping frames, sequence leakage, label delay, and missing
bus signals. The source documentation alone does not establish the quality of
those joins in a selected payload subset.

## Admission gates

1. Verify current exact source files, sizes, and checksums from the official
   release without downloading the full corpus.
2. Establish whether CC BY-ND permits the specific intended model training,
   derivative weight distribution, and product use; otherwise keep the source
   out of fitting.
3. Inventory the three sequential drive groups and verify camera/LiDAR/bus
   timestamp joins, calibration validity, signal units, and data gaps on a
   bounded sample.
4. Decide whether three independent drives can answer the intended question.
   If not, do not substitute frame-random splits.
5. Pre-register one bounded task and input-necessity controls before any
   fitting. Treat it only as an autonomous-driving subtask, not generic
   multimodal Decision quality.

## Access boundary

This was a documentation-only source/task screen. No S3 object listing,
dataset payload, image, point cloud, vehicle-bus record, model, checkpoint,
validation/test label, or GPU was accessed. No license was accepted and no
data were added to the workspace.
