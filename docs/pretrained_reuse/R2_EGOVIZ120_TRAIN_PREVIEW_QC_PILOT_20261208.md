# EgoViz-120 train-only preview QC pilot — 2026-12-08

## Result and scope

This is a small manual data-quality spot check, not a model evaluation, label
accuracy estimate, or admission decision. It covers 12 preview clips from 12
already fixed train groups. The prior sealed-audit partition remains
invalidated after its category names were materialized from path columns; no
validation or audit media, sidecars, targets, or scores were opened for this
pilot.

The source is pinned to the publisher card commit
`9c91b23a66fcaa1fee083b679d5993fdfff9a64e` and Hugging Face card revision
`7a84ecd3411b9f219b02f273c438f1ea12d74f52`. Selection used the first 12 IDs
from the previously frozen deterministic 24-group train-only list. The
external download receipt records the index SHA-256
`c83126637cc24a7ac2b3600724b50cf9c53966b9b098acc57d5534e14ade1074`, split
assignment SHA-256
`1f09ac58ed9b87f5d76a1f060f26885fa17bd00789745cc4fc6ab307d1cdb1a1`, file
sizes, publisher Xet hashes, local SHA-256 values, and review notes:

`D:\CodexArtifacts\pretrained-reuse-r2-local\egoviz120-train-preview-qc-20261208-attempt-01\manual-qc-receipt.json`

Receipt SHA-256: `2a894bb0818db2208784bea337253c86b22e09457fbbd7bdbf9eda42e68d9baa`.
The companion `source-files.json` SHA-256 is
`a7945cfff36cc0403e026b17c0c469e108fcee561263757556bcda8037cb568a`.
All 24 downloaded files (12 MP4 previews and 12 JSON sidecars) matched the
publisher-listed byte sizes; total transferred size was 1,018,350,810 bytes.
Files and frames remain outside Git on D:. No MCAP, model, or GPU was used.

## Manual spot-check observations

For each clip, one representative dashboard frame near its midpoint was
compared with the sidecar title and visible action-phase text. This cannot
verify the whole clip or temporal boundaries.

| Group | Sidecar task title | Spot-check observation |
|---|---|---|
| g162 | Cleaning toilet bowl and seat | Brushing the toilet bowl is visible; broadly plausible. |
| g032 | Mopping floor with flat mop | Worker carries a mop while walking; compatible with the broader task, though this frame is not active mopping. |
| g110 | Cleaning bathroom sink | Cloth handling at the sink is visible; broadly plausible. |
| g016 | Mopping cafeteria floor | Mopping is visible; broadly plausible. |
| g006 | Chopping onions | At 24.0 s the dashboard phase says “cut the white cabbage,” and the image shows cutting a white vegetable. This conflicts with the sidecar's object-level title and needs human adjudication. |
| g088 | Mopping bathroom floor | Moving toward the mop/supply area is visible; plausible as a task phase. |
| g071 | Preparing cleaning cloth | Wringing a cloth is visible; broadly plausible. |
| g059 | Making meat dumplings | Handling/folding dough is visible; broadly plausible. |
| g064 | Mopping tiled floor | Mopping is visible; broadly plausible. |
| g138 | Cleaning table surface with mop | Tool repositioning on a surface is visible; broadly plausible. |
| g046 | Grating ingredient onto noodles | The exact 7.5 s frame shows a grater over noodles; visible phase says “grate cheese.” |
| g037 | Storing and retrieving food from refrigerator | At 8.0 s food is being placed in a refrigerator, matching one described phase. |

The g006 discrepancy is a concrete reason to treat the publisher's
model-generated action labels as unverified. It may reflect a coarse task
title versus a phase-level object label, an annotation error, or an incorrect
object recognition; this pilot cannot determine which. The other 11 examples
looking broadly plausible does not establish label accuracy.

## Data-first disposition

Keep EgoViz-120 as a narrow video-plus-sensor research lead, **not admitted
for quality-bearing fitting**. Before fitting, the data gate still requires:

- independent validation groups above the provisional 200-group floor. The
  entire source has only 180 capture groups (125 train + 32 validation + 23
  audit in the prior assignment), so this source cannot meet a 200-group
  validation floor under any split. Its 32-group validation partition is also
  not eligible for blind evaluation;
- evidence of worker/site disjointness across groups;
- human adjudication of a train-only sample with explicit object/action
  criteria and temporal-boundary checks;
- a new, independently built split without reusing the invalidated audit;
- a frozen Decision task and a separate blind evaluation cohort.

This source has no audio, is single-geography, and its full media footprint is
large. It cannot by itself support the project's four-modality target. The
appropriate next action is to prioritize a different rights-cleared source
with adequate independent groups and auditable labels, rather than spend more
on expanding EgoViz previews or add model branches/losses based on this pilot.

## Reproduction and integrity

- External attempt directory:
  `D:\CodexArtifacts\pretrained-reuse-r2-local\egoviz120-train-preview-qc-20261208-attempt-01`
- Selection: first 12 of a frozen train-only list; 12 distinct groups; no
  validation or audit records included.
- Acquisition: preview MP4 plus small JSON sidecar only; all sizes checked
  against the pinned public index listing; local SHA-256 values retained in
  the external receipt.
- Human review: one midpoint frame per clip; no full annotation adjudication.
- Model/training/GPU: none.
- Benchmark metrics: none.
- Audit partition: remains invalidated and must not be described or used as
  sealed/blind.

