# C2S–Microsoft Floods source/task screen — 2026-12-07

## Decision

**`EXPLORATORY_ONLY; NOT_ELIGIBLE_FOR_PRODUCT_QUALITY_EVALUATION`.** C2S–Microsoft Floods is a concrete optical-plus-radar sensing source with water/cloud masks and event IDs. Its canonical release README, DOI metadata, and AWS Open Data registry identify CC BY 4.0. The technical PDF contains an internally inconsistent license name (“Attribution-ShareAlike 4.0” paired with “CC BY-4.0”); the canonical README and DOI URI agree on CC BY 4.0. This screen records the discrepancy without making a legal determination.

The release has only 900 near-coincident Sentinel-1/Sentinel-2 pairs across 18 flood events. The roadmap's minimum for a task-level PASS is 1,000 examples and 200 independent source groups. The documented image-labeling method is `Unknown`; no annotator agreement or independent ground-truth audit is reported. Thus this dataset cannot pass product-quality evaluation as released. It may be useful only for a clearly labeled, low-power exploratory sensor task after target and event split are frozen. It is not evidence for text/audio/video capability or for the final Omni Decision model.

## Pinned official metadata

- Dataset: Cloud to Street – Microsoft Flood and Clouds Dataset, DOI [10.34911/rdnt.oz32gz](https://doi.org/10.34911/rdnt.oz32gz), version 1.0, valid imagery dates 2016-08-12 through 2020-10-22.
- Official dataset prefix: `s3://radiant-mlhub/c2smsfloods/` (public listing only; no data object was read).
- Official release README: `README.md`, 1,308 bytes, SHA-256 `8980cc6973f9b6ca809a2a014aad58fdbd175e9bda225dc8a71315681319f593`.
- Official technical document: `Documentation.pdf`, 216,014 bytes, SHA-256 `a973114dab0c73f58b31f3799b9bb37b61251c7a9254e51059bebc8512d7b53f`.
- Additional official PDFs: `ms-dataset_README.pdf` SHA-256 `7e4dfad9645aa5cf35fb7a95bbeae99fcce90dc18ba77a3bfed317c3267380b8`; `data-processing.pdf` SHA-256 `8f179dbecae3e4d5ee88d5c0bb71b79daa72fbb04fbc3df13fcc442d8fae0a3b`.
- DataCite DOI record reports rights `CC BY 4.0` with URI `https://creativecommons.org/licenses/by/4.0/`; the AWS Open Data Registry also reports CC BY 4.0.

## What the data can and cannot test

The release describes 900 near-coincident pairs (1,800 chips), 512×512 pixels each, grouped under 18 event UUIDs. Sentinel-1 provides a water mask; Sentinel-2 provides a separate water mask plus cloud/cloud-shadow mask. The PDF says labels are sensor-specific because acquisition times and detectable water differ. It identifies Sentinel-1 GRD backscatter and Sentinel-2 Level-1C reflectance. S1/S2 date ranges overlap, but the pairs are not guaranteed to be temporally identical.

A possible narrow target is a JSON decision over a requested area: report radar water evidence and optical cloud obstruction as separately supervised outputs. Another derived target might ask whether a cloud-obscured optical region has radar water evidence, but this must not be called a same-time water truth without resolving temporal differences. These are new task definitions, not official calibrated option-probability tasks. Per-pixel masks can support auxiliary losses; they do not by themselves prove that a shared representation or cross-modal gate improves a Decision output.

The technical document labels the imagery-annotation method `Unknown`. It does not report annotator identities, inter-annotator agreement, or independent field truth. The 18 event UUIDs provide a natural event-level grouping key, but are far below the 200-group quality floor. The 900 examples are also below the 1,000-example floor. A custom event split cannot make either gap disappear. Any model selected on an 18-event split would be low-power exploratory evidence and must be reported as such.

## Storage and access boundary

A read-only S3 `ListObjectsV2` inventory of the `c2smsfloods/` prefix returned 61,203 object metadata entries totaling 10,738,985,356 bytes (10.00 GiB using the local binary GiB convention), including release documentation and a baseline notebook. The inventory showed 18 event UUID prefixes. It did not fetch the objects themselves. At the check, D: had 40.78 GiB free and C: had 1.86 GiB free. Storage appears feasible on D: under the current reserve, but no download is justified by the quality limitations.

No imagery, masks, notebook contents, labels, or model weights were downloaded/opened; no model was loaded; no GPU or training was used. Existing runs and artifacts were untouched.

## Reconsideration gate

Use only for a bounded exploratory study if it answers a specific sensor-input question. Before any fitting, freeze an event-level split and a target contract, inspect train-only label coverage and the S1/S2 time offsets, document how masks were made, compare S1-only/S2-only/fused and shuffled/missing-input controls, and audit the selected pretrained encoder's source overlap. Do not call the result a product-quality pass; an additional source with substantially more independent events and validated labels is still required.

## Primary references

- [AWS Open Data Registry](https://registry.opendata.aws/c2smsfloods/)
- [Official dataset README](https://radiantearth.blob.core.windows.net/mlhub/c2smsfloods/README.md)
- [Official technical documentation](https://radiantearth.blob.core.windows.net/mlhub/c2smsfloods/Documentation.pdf)
- [Canonical DataCite DOI metadata](https://api.datacite.org/dois/10.34911/rdnt.oz32gz)

