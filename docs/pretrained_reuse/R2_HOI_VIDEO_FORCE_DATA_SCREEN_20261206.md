# Hoi! video/force/tactile data screen — 2026-12-06

## Decision

Hoi! is **not admitted for fitting or model selection**. It is a promising,
task-specific source for testing sensor-derived auxiliary targets from video,
but current evidence does not establish a clean training/validation split, a
target suitable for the general four-modality Decision product, or an input
task where video and force/tactile are both necessary at inference.

This screen inspected public metadata only. It downloaded no media, loaded no
checkpoint, and ran no model or GPU computation.

## Pinned metadata and license

- Official project page: <https://hoi-dataset.ethz.ch/>.
- Public download index:
  <https://timengelbracht.github.io/Hoi-Dataset-Website/static/data/manifest.json>.
- The index was fetched on 2026-12-06. Its SHA-256 is
  `736625d38c093ab45e8e414a5348121e7c33f9309ae10fc251bbe5e20a4fd609`.
- The index has 4,769 rows totaling 3,186,202,640,224 bytes (3.186 TB
  decimal). It describes 20 recording locations. The project page and the
  metadata README state CC BY 4.0 / CC-BY; credit and source-specific rights
  still need to accompany any future derived release.
- The metadata index is mutable; its content hash, not a version tag, pins this
  screen. Re-run the audit before any acquisition.

## Synchronized-stream candidate coverage

The index can be structurally grouped by location and interaction-range
recording name. Matching `gripper/aria_gripper/camera_rgb` to the same named
`gripper/gripper/force_torque` and `digit` streams yields:

- 22 recording groups across 18 locations;
- 65,713,039,258 bytes across the matched camera/force/tactile archives;
- smallest group: `wardrobe_2_1-4_gripper`, 1,320,390,758 bytes, comprising
  1,245,683,978 bytes of camera RGB, 3,399,195 bytes of force/torque, and
  71,307,585 bytes of tactile data.

This is a *path and size* match, not a verified temporal join. The project
describes the streams as synchronized, but sample timestamps and calibration
have not been checked against the media. The smallest group spans only the
named 1–4 interaction range at one location and cannot alone provide
independent train, validation, and audit partitions. Repeated embodiments and
views of the same physical object must be grouped together. Participant-level
identity coverage remains unverified.

The reproducible metadata-only calculation is in
[`scripts/audit_hoi_multimodal_manifest.py`](../../scripts/audit_hoi_multimodal_manifest.py);
its machine summary is in
[`manifests/pretrained_reuse/hoi-video-force-data-screen-20261206.json`](../../manifests/pretrained_reuse/hoi-video-force-data-screen-20261206.json).

## What the labels support

The metadata README describes session-level interaction-splitting files. One
inspected file, `bedroom_4/gripper/interaction_splitting_info_12-14.json`
(Dataverse file 49104; 1,023 bytes), contains eight time windows with start,
end, and duration values. It is useful for segmentation, but does not itself
provide semantic decision targets. The sole `labels.json` entry in the index
is `oven_2/gripper/aria_gripper/oven_2_1-5_gripper_vrs/labels.json` (file
54293; 212,178 bytes); the inspected structure contains face boxes/scores for
anonymization, not interaction labels. Other object/axis annotation streams
exist and have not been audited here.

The project’s 2026 workshop challenge defines more concrete targets:

- articulation estimation from head-mounted RGB: revolute/prismatic joint
  type and 3-D axis direction;
- force prediction from gripper RGB: peak contact force and mechanical work
  derived from synchronized force/torque measurements.

These are useful physically grounded, sensor-derived prediction targets for
testing distinct output losses. Both tracks use RGB as the model input; force
and tactile data are supervision for the force task, not a second required
inference input. The challenge’s hidden evaluation consists of 40 interactions
from two locations. It is not opened or used here, and must remain excluded
from tuning. See the [official workshop task description](https://timengelbracht.de/Hoi-Dataset-Website/workshop.html).

## Data-quality disposition and next gate

Hoi! is a better match for a **video-to-physical-prediction auxiliary task**
than for a four-modality option-selection benchmark. The data are real,
synchronized sensor recordings, and force/work targets have physical units.
However, metadata-level stream pairing does not establish temporal
correspondence, label correctness, independence, or model utility. The source
has no audio stream, and the current challenge tasks do not test whether both
video and force/tactile inputs are needed to make one Decision.

Before fitting, a separate read-only gate must establish:

1. exact recording-to-object mapping and train/validation grouping by
   environment, physical object, embodiment, and participant where available;
2. a label-generation audit for joint type/axis and force/work targets,
   including units, coordinate frames, contact windows, missingness, and
   cross-view consistency;
3. exact timestamp alignment for the selected camera and force/tactile streams;
4. enough independent groups per target class/region for training and a
   non-selected evaluation split;
5. a bounded acquisition and derived-storage plan. The matched streams total
   about 65.7 GB across the current index, so no media was downloaded in this
   screen.

Until these gates pass, use Hoi! only as a source lead. Do not claim its sample
count as independent examples, do not evaluate on the hidden challenge split,
and do not use it to justify a general multimodal quality claim.

## Reproduction and limits

Run `python scripts/audit_hoi_multimodal_manifest.py` to fetch and summarize
only the official JSON index. `--manifest-file PATH` audits a saved copy. The
script intentionally does not access Dataverse media. A passing local parser
test proves the grouping logic on fixtures; it does not prove the published
streams are synchronized or the labels are correct.
