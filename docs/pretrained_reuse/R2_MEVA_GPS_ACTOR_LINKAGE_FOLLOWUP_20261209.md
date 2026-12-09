# MEVA GPS-to-video actor linkage follow-up — 2026-12-09

## Decision

MEVA does include time-aligned GPS logs and activity video, so the previous
video-only characterization is incomplete. However, the inspected public
metadata does not link a GPS logger ID to a person track in the activity
annotations. Without that identity join, a GPS-plus-video Decision target
cannot be constructed without inventing matches. Keep MEVA unadmitted for a
multimodal fit; the existing video-only class and grouping limitations also
remain.

## Pinned evidence and scope

- Official MEVA annotation repository: `421841a75577b697c314e952e585aecbb1b99e17`.
- Read `metadata/gps/README.md`, `metadata/README.md`,
  `metadata/clip-table-readme.md`, and the pinned training annotation README.
- Read one pinned training activity-YAML example to confirm its actor field is
  a clip-local integer `id1`; no media, GPX archive, validation/test
  annotations, model, or GPU was accessed in this follow-up.
- The GPS README states that logs are sampled every 10 seconds, GPX files
  cover five-minute wall-clock slots, and slots correspond to video entries in
  the clip-time table. GPX timestamps are UTC while video filenames use local
  MUTC (UTC-4). Logger IDs use `Gnnn` and persist within the March session
  across days; they are not stable between March and May.
- Activity YAML describes person/vehicle tracks with integer `id1` values and
  activity timespans. The inspected metadata defines time synchronization but
  no logger-to-`id1` identity crosswalk. This is a missing linkage in the
  inspected files, not proof that no separately held mapping exists.

## Why the task gate remains closed

Time synchronization alone is not sufficient for actor-level sensor fusion.
GPS-only location could reveal the location target, while video-only activity
recognition could reveal an activity target; neither demonstrates a target
that requires both. A valid cross-modal association task would first need an
authoritative logger-to-person-track mapping, then a prespecified task and
controls that show both inputs matter.

Earlier metadata audits found 1,443 training clips across only 28 conservative
date/site groups; participant identity across those clips remains unknown.
Thus those labels do not provide a defensible participant-disjoint quality
evaluation for a general model. The paper reports 108 unique GPS loggers for
the full GPS corpus; this does not repair the missing mapping or establish
independent groups in the audited training annotations.

## Disposition

Do not retrieve the GPS zip or video for model fitting at this stage. Reopen
only if the publisher supplies a lawful, auditable logger-to-track linkage and
a group-disjoint split with enough independent participants or scenes. Until
then, MEVA can inform synchronization and task-design requirements, but it
cannot support an audio/video/sensor Decision-quality claim.

## Sources

- [Pinned MEVA GPS README](https://gitlab.kitware.com/meva/meva-data-repo/-/blob/421841a75577b697c314e952e585aecbb1b99e17/metadata/gps/README.md)
- [Pinned MEVA clip-time README](https://gitlab.kitware.com/meva/meva-data-repo/-/blob/421841a75577b697c314e952e585aecbb1b99e17/metadata/clip-table-readme.md)
- [MEVA dataset paper](https://openaccess.thecvf.com/content/WACV2021/papers/Corona_MEVA_A_Large-Scale_Multiview_Multimodal_Video_Dataset_for_Activity_Detection_WACV_2021_paper.pdf)
