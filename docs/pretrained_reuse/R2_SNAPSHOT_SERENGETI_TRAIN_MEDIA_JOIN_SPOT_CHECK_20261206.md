# Snapshot Serengeti train media join spot check — 2026-12-06

## Result and scope

**One preselected train-only wildlife image was retrievable, decodable, and
matched the same single-species label across the pinned LILA metadata, Dryad
image index, and Dryad consensus row.** This verifies one end-to-end media
join; it is not a label-quality estimate or evidence that the source is ready
for fitting.

The probe used a wildlife row already chosen by the earlier media HEAD screen,
not selected by model output or validation performance. Its location `B04` is
in the publisher's train split. No validation or sealed-audit records were
used. The image bytes remained in memory and were not written to disk.

## Pinned row and cross-source join

| Field | Observed |
|---|---|
| Season / site | S1 / B04 (`B04` is a publisher train site) |
| LILA sequence ID | `SER_S1#B04#1#12` |
| Dryad `CaptureEventID` | `ASG0002kjs` |
| Relative media path | `S1/B04/B04_R1/S1_B04_R1_PICT0012.JPG` |
| LILA COCO label | `zebra` |
| Dryad consensus label | `zebra`; count bin `1`; one image |
| Human label | absent from the matched species set |
| S1 metadata archive SHA-256 | `5b0b004c58e05f97cc23d0b572bfd3e63b6d52c9297cb031ef81eb700f762c29` |

The exact relative path occurs once in `all_images.csv`; the associated
consensus event occurs once. The LILA image row and annotation agree on the
path and zebra label, and the Dryad consensus event has the same label. This
single-row agreement does not independently verify the animal identity; the
source's broader expert-subset agreement and limitations are in the
[`label-quality audit`](R2_SNAPSHOT_SERENGETI_LABEL_QUALITY_AUDIT_20261206.md).

## Media availability and integrity

The official LILA Azure object returned HTTP 200 for both HEAD and GET. The
server reported 635,647 bytes and `image/jpeg`; Pillow verified the image
without saving it. Dimensions were 2048 × 1536. SHA-256 of the bytes received:
`274135175afa70b369042dd2803c9b60d1587edd4cf5364eb55e5ccd6065ba4a`.

The project page states CC BY 4.0 for images, and the LILA page identifies its
release as CDLA-Permissive. This probe does not resolve attribution/obligation
handling for a derived model or the broader image rights review; see the
source-level license notes in the label-quality audit.

## Disposition

This closes only the **single-object existence and decodability** check. The
source remains `NOT_ADMITTED_FOR_FIT`: one sample cannot validate the full
candidate corpus; 1,430 train events still have LILA/Dryad species-set
mismatches after human-event exclusion; class support is long-tailed; the
public validation has already been exposed; and exact encoder pretraining
overlap and product-directed rights handling remain to be established. Do not
generalize the one matched `zebra` example into a media-availability or quality
rate.

The pinned machine-readable details are in
[`snapshot-serengeti-train-media-join-spot-check-20261206.json`](../../manifests/pretrained_reuse/snapshot-serengeti-train-media-join-spot-check-20261206.json).
