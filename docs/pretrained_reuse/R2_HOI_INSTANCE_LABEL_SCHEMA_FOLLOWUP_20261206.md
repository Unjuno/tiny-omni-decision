# Hoi! instance-label schema follow-up — 2026-12-06

## Scoped result

A read-only inspection of one small official 3D instance-annotation archive
confirmed that Hoi! contains useful static object supervision, but it did not
confirm the dynamic articulation-axis or temporal-state labels needed for the
proposed shared-latent experiment.

The selected archive is for `wardrobe_2`, setup `001`, an environment also
present in the public camera/force/tactile index. Its
`instance_annotations_3d/instances.json` contains four instances, all labeled
`prismatic`, with object descriptions, segmentation polygons, 3D bounds,
handle points, and point-cloud counts. The schema has no numeric axis field and
no field named for joint position, angle, displacement, or state. The archive
contains four PLY point clouds; they were not opened. This one setup is not a
representative class-distribution sample, and four same-class instances do
not establish adequate task support.

Hoi! remains a plausible *task-specific* multi-output source: candidate heads
could predict static articulation type/geometry and video-derived physical
force/work targets, with sensor measurements used as supervision. The
publisher describes synchronized video and force/tactile streams and 3,048
sequences over 381 objects and 38 environments. However, the pinned public
file index yields only 22 path-matched gripper camera/force/tactile groups
across 18 locations (65.7 GB), and same-location recording chunks must stay in
one split. The official data license is CC BY 4.0; the public processing-code
repository has no declared license in GitHub metadata, and its source is not
included or executed here.

This source does **not** supply audio, and the proposed force prediction uses
video as input with force as a target; it therefore does not show that two
inference modalities are jointly necessary. It could probe whether distinct
supervised outputs shape a shared video/sensor representation, but only after
the actual target labels, per-object support, camera-force alignment, and
object/environment split are pinned. The hidden challenge split was not
opened. The 65.7 GB stream cohort was not downloaded; free C: space was about
3.37 GB, so acquisition is currently infeasible on this disk without a new
storage plan.

## Provenance

- Official Hoi! download index SHA-256:
  `736625d38c093ab45e8e414a5348121e7c33f9309ae10fc251bbe5e20a4fd609`.
- Official data file ID `53964`, path
  `wardrobe_2/leica/001/instance_annotations_3d.zip`, 2,362,091 bytes.
- Archive SHA-256:
  `219c5c0d94c0ecc742f6363e553c5687a248d2cecfc6715986ef0463428d682e`.
- Extracted JSON member SHA-256:
  `541fbf5dd1950a8650299050d8d287a2e2f105d7380b3c22cb23a1e9d6e94d1b`.
- Result JSON is retained at
  `C:\CodexArtifacts\pretrained-reuse-r2-local\hoi-metadata-schema-audit-20261206-attempt-01\result.json`,
  SHA-256
  `843e454278e43737cf7acccd694099ef9ab97e686b03e9966af0d1541b1cddd25`.
- Reproduction script:
  [`audit_hoi_instance_annotation_zip.py`](../../scripts/audit_hoi_instance_annotation_zip.py),
  pinned in the manifest. It verifies the complete ZIP hash and reads only the
  `instances.json` member; no extraction to disk is required.
- Official Hoi processing-code revision inspected read-only:
  `timengelbracht/hoi-dataset-tools@f60ef1669859e2b3ac71743923292ccbedb0e1df`.
  Its README describes extract, time-align, spatial-register, interaction-split,
  and package stages; this documents intended processing, not an independent
  validation of the released files.
- No recorded video, force/tactile payload, point cloud, checkpoint, model,
  validation/test label, or sealed audit was opened. No GPU, training, or
  inference was run.

The next valid data gate is to inspect only the small public label/index
metadata needed to establish object IDs, target schema, and group support. Do
not acquire the stream archives until the task labels and split are feasible,
and do not use the hidden challenge labels for model selection.
