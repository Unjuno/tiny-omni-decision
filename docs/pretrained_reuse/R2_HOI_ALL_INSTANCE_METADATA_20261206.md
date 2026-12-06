# Hoi! all indexed static instance annotations — 2026-12-06

## Result

The pinned official file index lists 20 `instance_annotations_3d.zip` archives
(35,418,003 compressed bytes). All 20 archives were downloaded to a new
external attempt directory, byte-count checked against the index, hashed, and
read only for their `instance_annotations_3d/instances.json` members. PLY
point-cloud payloads were neither extracted nor opened.

The JSONs contain 191 **instance entries**: 95 `prismatic` and 96 `revolute`.
These are near-balanced aggregate counts, not 191 verified unique physical
objects: each JSON uses setup-local instance indices, and cross-view / across-
setup identity joins have not been established. All 20 index locations have
static instance labels; 18 also have path-matched video/force/tactile groups.
Those 18 locations contain 168 entries (74 prismatic, 94 revolute). Each class
appears in multiple independent location groups (prismatic in 12, revolute in
16), but only 10/18 locations have both classes. Six sensor-matched locations
have no prismatic instance and two have no revolute instance.

Every `instances.json` schema has static class, masks/polygons, 3D bounds,
handle points, and point-cloud counts. None contains an axis-named field or
dynamic joint angle/state. This is better label coverage than the previous
single-setup sample suggested, and it supports a possible narrow video-to-
articulation-type experiment. It does **not** establish a complete world-state
or multi-output Decision task. The index-level location match is not proof that
a specific instance label corresponds to a particular video, tactile window,
or force trace. The 22 video/force/tactile recording groups collapse to 18
location groups; any split must assign all chunks and embodiments from one
location together. Only 10 such groups have both static classes, so class-wise
held-out estimates will be low-powered.

Hoi! remains a metadata/data candidate, not admitted for fitting. Before a
model run, establish stable physical-object IDs across views/embodiments and
join instance labels to actual interaction windows. If force/work outputs are
considered, audit the public training targets, units, temporal aggregation,
and per-location support without opening the hidden challenge split. Force and
tactile are prospective supervision targets in that design, not evidence that
they must be runtime inference inputs. The archive license is CC BY 4.0; cite
the dataset and retain attribution. The processing-code license is separate
and was not assumed or bundled.

## Reproduction and retained artifacts

- Official download index SHA-256:
  `736625d38c093ab45e8e414a5348121e7c33f9309ae10fc251bbe5e20a4fd609`.
- Result: `C:\CodexArtifacts\pretrained-reuse-r2-local\hoi-all-instance-metadata-20261206-attempt-03\result.json`,
  SHA-256
  `5fc6b33ed9e295f5b3584a000ec89cb5af3a3f1c4e2d6c1d4644a5def12c66b8`.
  The result binds every archive path, official file ID, expected byte count,
  archive SHA-256, JSON-member SHA-256, class counts, and instance rows.
- All 20 compressed annotation ZIPs remain under the adjacent `archives/`
  directory (35.42 MB total); no existing attempt was overwritten. Two failed
  preflight attempts are also preserved separately.
- Reproduce with
  [`audit_hoi_all_instance_annotations.py`](../../scripts/audit_hoi_all_instance_annotations.py)
  and the pinned manifest hash in the companion machine manifest. The script
  rejects an existing output directory, checks each downloaded size, and reads
  only the JSON member.
- The matched camera/force/tactile index has 22 groups across 18 locations,
  totaling 65,713,039,258 bytes. None of those streams was acquired. No
  recorded video, force/tactile series, PLY payload, hidden challenge label,
  checkpoint, or model was opened; no GPU or training was used.

## Decision

The improved result changes Hoi! from a weak single-sample lead to a
**scoped, class-supported static articulation candidate**, but it still does
not pass data-to-task binding or independent evaluation gates. Do not train
from the 191 instance entries as if they were 191 independent video examples.
The next useful step is a label-blind mapping of location/setup/object IDs to
the public interaction-window inventory and an audit of public training
force/work target schemas. Keep the 18 locations as indivisible groups; do not
split the same environment's recording chunks across folds. If target joins
remain unavailable or support collapses below a useful group count, reject
this source for the multi-output fit without expanding model capacity.
