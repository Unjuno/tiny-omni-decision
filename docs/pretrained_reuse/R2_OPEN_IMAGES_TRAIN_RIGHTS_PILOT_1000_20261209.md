# Open Images TRAIN rights and label-support pilot — 1,000 uploader groups

## Decision

This expanded metadata-only screen makes Open Images TRAIN more promising as a
possible future image-task source, but it does **not** admit the source for
feature extraction or fitting. The frozen seed-17 cohort contains 1,000 unique
images from 1,000 uploader profiles. Flickr pages displayed CC BY 2.0 for 809
items; 162 pages were unavailable, 21 had no machine-readable CC license, and
8 displayed a different CC license. A displayed page license does not prove
that the uploader controls the image or clear privacy, publicity, or other
third-party rights. Keep every item outside model fitting until those rights
and attribution obligations are reviewed.

The rights-matching candidate subset has 4,109 human-verified TRAIN image/class
rows. A deterministic uploader-group split yields 10 classes with at least five
verified positives and five verified negatives on **each** side. No class
reaches ten per side in both splits. This is enough support to justify a
task-definition and item-rights review, not enough to claim a useful benchmark
or model quality. Missing class rows remain unknown, never negatives. The
validation partition here is a label-support diagnostic only; it has not been
used for fitting or model selection.

The ten minimally supported classes include Person, Woman, Man, House, Plant,
Tree, Vehicle, Clothing, Footwear, and Building. They are not ten independent
tasks: the ontology has nested concepts (for example Person with Woman/Man,
House with Building, and Plant with Tree). A later task should use a
predeclared, nonredundant class subset and make target semantics explicit.

## Pinned inputs and scope

- Source branch commit before this screen: `4e6bb48cf0e5fbc17e694ff1a9a9769ed9e848cc`.
- Open Images TRAIN metadata CSV: 638,407,721 bytes, SHA-256
  `05f3d68dbbb03728d1a37e51479f4f35c062b871e1a6cae8c4cefbe0e0c80ed0`,
  pinned Google Cloud Storage generation `1526567626302755`.
- Human-verified TRAIN labels CSV: 376,764,810 bytes, SHA-256
  `f9bec2d40b4e12d67c9f726292b5db88285713267fc3dc6496ae72839b2fd9de`.
- Official boxable class-description CSV: 12,011 bytes, SHA-256
  `2fa47fb1b87e71c90b9fbee2dc1184eb8c59601bb811ea4424b200653cedff8e`.
- 1,000-row seed-17 sample SHA-256
  `aca63feb72037d361b9a33605bac0c2a0f779fc3725168351cdffb8c108344bd`.
- Incremental 900-row tail SHA-256
  `4f1aca8b9944f0b2056e2e9f9d2de84893fbcdce2c502a0efe5c9555dff16f94`;
  page-results JSONL SHA-256
  `8866db3cab508bacf376fb627c98147e06d22074483b761dcf971da804947120`.
- Aggregated rights summary SHA-256
  `ec2ef65a088df563e5741602cb97b73afbb10406a603e87a93984aa2c5ffaa8a`;
  label-support result SHA-256
  `a1f65db65ead6280b1b6cd62a4bba892687d87247ad3778b6c0ed95b452e7393`.

The 1,000 rows were selected by minimum SHA-256 rank of `17:ImageID` within
each uploader profile among metadata rows whose license field is exactly CC BY
2.0. The prior frozen 100-image pilot is preserved and reused by ID; only the
remaining 900 landing pages were fetched. All 1,000 image IDs and uploader
profiles are unique. The 900-row results join exactly to the fixed sample tail.
The label-support diagnostic assigns each uploader group to validation iff
`int(SHA256("17:" + AuthorProfileURL)[:8], 16) mod 5 == 0`; all other groups are
train. The split is deterministic and group-disjoint.

Only TRAIN metadata, Flickr landing-page HTML, and human-verified TRAIN labels
were read. No image pixels, media files, validation/test/audit labels, model,
GPU, fitting, or model evaluation was used. URL- and image-level records stay
outside Git under
`C:/CodexArtifacts/pretrained-reuse-r2/open-images-rights-pilot-20261209-attempt-03/`.
The 900-page request run took about 27 minutes at a 1.5-second inter-request
delay. A finalization bug in the external runner attempted `fsync` after the
file had closed; all 900 rows had already been flushed and persisted. The
runner was corrected and its aggregate regenerated from the saved rows without
re-fetching pages.

## Reproduction

The repository script verifies the pinned hashes, cohort boundaries, unique
image/uploader identities, result joins, verification-label schema, and
grouped split before writing two external JSON artifacts:

```powershell
uv run python scripts/pretrained_reuse/audit_open_images_rights_pilot_1000.py `
  --prior-rights-summary C:\CodexArtifacts\pretrained-reuse-r2\open-images-rights-pilot-20261208-attempt-02\rights-pilot-100-summary.json `
  --full-sample C:\CodexArtifacts\pretrained-reuse-r2\open-images-rights-pilot-20261209-attempt-03\sample-top1000.json `
  --incremental-sample C:\CodexArtifacts\pretrained-reuse-r2\open-images-rights-pilot-20261209-attempt-03\sample-next900.json `
  --incremental-results C:\CodexArtifacts\pretrained-reuse-r2\open-images-rights-pilot-20261209-attempt-03\rights-next900-results.jsonl `
  --labels C:\CodexArtifacts\pretrained-reuse-r2\open-images-rights-pilot-20261209-attempt-03\train-human-imagelabels.csv `
  --rights-output C:\CodexArtifacts\pretrained-reuse-r2\open-images-rights-pilot-20261209-attempt-03\rights-pilot-1000-summary-reproduced.json `
  --support-output C:\CodexArtifacts\pretrained-reuse-r2\open-images-rights-pilot-20261209-attempt-03\label-support-1000-reproduced.json
```

## Next gate

Before any pixels or model are loaded, choose a small, task-relevant class set
from the support table, map IDs through the pinned class ontology, and review
per-item rights, attribution and privacy/publicity concerns. Keep the source
unadmitted if those checks cannot be completed. Even if admitted later, this
source can support only a narrow image-object Decision probe; it cannot validate
video, audio, sensor, or cross-modal fusion. Do not download the full corpus.

## Sources

- [Official Open Images V5 download page](https://storage.googleapis.com/openimages/web/download.html)
- [Official class descriptions](https://storage.googleapis.com/openimages/v5/class-descriptions-boxable.csv)
- [Official Open Images license and per-image disclaimer](https://storage.googleapis.com/openimages/web/factsfigures_v4.html)
