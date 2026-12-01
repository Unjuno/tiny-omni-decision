# PASTIS-R temporal optical/radar source gate — 2026-12-02

## Disposition

`PROMISING_SOURCE_LEAD; NOT_ADMITTED_FOR_FIT_OR_QUALITY_SELECTION`.

PASTIS-R is a useful new data lead for testing pretrained temporal and
multisensor representation reuse. It pairs Sentinel-2 multispectral time
series with spatially aligned Sentinel-1 ascending/descending radar series,
and provides crop-class and parcel-instance annotations. The dataset is
licensed CC BY 4.0 at its pinned Zenodo record. This is a narrow Earth
observation task; it does not cover natural-language, audio, or ordinary
camera-video quality.

No archive payload, image, parcel mask, crop target, or model feature was
downloaded or read. The official ZIP is 53,695,489,854 bytes. The official
preview says it is too large to preview. Bounded byte ranges totaling 301
response bytes (241 unique ZIP bytes) exposed only the initial directory
headers and the first file name, `PASTIS-R/DATA_S2/S2_30000.npy`; no payload
byte was requested or retained. A bounded request for bytes 180-240 first
returned HTTP 500, then a request for bytes 150-240 succeeded. The earlier
bounded end-of-file central-directory request returned HTTP 500 and a
separate 22-byte end probe timed out. The archive has not been locally
written. Do not repeat the same end-range request or fall back to downloading
the full archive without a storage plan.

A public Hugging Face copy, `nextav/PASTIS-HD` at revision
`ff4c6267c31028ed11c12a24f2497742413db10a`, is not an acceptable substitute:
it is an expanded PASTIS/PASTIS-R release with SPOT imagery, and its card says
all IP in the hosted dataset repository (including curation, alignment,
annotations and split definitions) is exclusively owned by NextAV. It does not
establish that its `metadata.geojson` is the original Zenodo file under the
original CC BY 4.0 grant. Only the public card was read; no file was accessed.
Do not use this copy to bypass the official metadata retrieval gate.

## Pinned publisher evidence

- Official dataset record: [Zenodo 5735646](https://zenodo.org/records/5735646),
  DOI `10.5281/zenodo.5735646`, version 1, published 2021-12-01.
- The record declares Creative Commons Attribution 4.0 and lists one file,
  `PASTIS-R.zip`, 53,695,489,854 bytes, publisher MD5
  `4887513d6c2d2b07fa935d325bd53e09`.
- The authors' [benchmark repository](https://github.com/VSainteuf/pastis-benchmark/tree/43a0eceb9f40a6e6b0863b1a591407877812efcc)
  was pinned at `43a0eceb9f40a6e6b0863b1a591407877812efcc` (2024-08-20).
  Its README reports 2,433 patches, 124,422 parcels, 18 crop types, optical
  series with 38–61 acquisitions, and about 70 acquisitions in each radar
  orbit for every patch. The repository documents semantic and instance
  segmentation, parcel classification, and five official folds.
- The repository credits annotations to the French land-parcel identification
  system and imagery to Theia/CNES processing of Copernicus data.
- The [authors' 2022 paper](https://arxiv.org/abs/2112.07558) studies optical,
  radar, and fused systems on parcel classification, semantic segmentation,
  and panoptic segmentation. It reports that optical/radar fusion can improve
  task performance and cloud robustness; this is prior work, not a result for
  a pretrained-reuse Decision model.
- The [official 2021 supplement](https://openaccess.thecvf.com/content/ICCV2021/supplemental/Garnot_Panoptic_Segmentation_of_Satellite_Image_Time_Series_ICCV_2021_supplemental.pdf)
  says the source spans four Sentinel tiles/regions. The five official folds
  include all four tiles, with adjacent patches kept out of different folds.
  Therefore official fold evaluation does not establish held-region
  generalization. The paper selected its 18 classes for support across at
  least two of the four tiles; per-region class support still needs direct
  metadata/label auditing.

## Data-quality assessment and next gate

This source has several properties that address the current data gap:

1. Two genuinely different physical sensors observe the same location over
   time, so optical-only, radar-only, fused, and time-order interventions are
   meaningful matched controls.
2. The same observation has both crop-class and parcel-instance targets,
   allowing a bounded multi-output training study after label and split
   checks. These are segmentation/classification targets, not evidence for a
   generic multi-output Omni assistant.
3. The publisher supplies a location-aware five-fold grouping and describes
   an adjacency buffer, but its folds mix all four regions. A fresh spatial
   holdout should be derived from location metadata before any target labels
   are inspected.
4. Four regions are only four top-level geographic groups. Any regional
   result must report each region separately; four clusters do not support a
   precise region-level uncertainty claim. Spatial blocks within regions may
   be useful only after measuring their separation and label support.
5. The compressed archive alone is about 53.7 GB. The full extracted size,
   member-level hashes, and metadata-member size are unknown. The current C:
   volume has little headroom, so do not extract the archive wholesale.

Before admission, the next data-only step is to obtain only the publisher's
`metadata.geojson` (or a publisher-approved standalone equivalent), pin its
hash, and inspect only patch ID, fold, tile, geometry, and sensor acquisition
dates. Do not read semantic/instance arrays during this step. Report patch
counts by tile/fold, cross-fold adjacency, spatial-block counts, optical/radar
time coverage, and missing or duplicate patch IDs. Then define a spatially
held-out task split without target-label inspection. Only after that passes
should train-side crop and parcel-label support be inspected. Use an
independent R1 audit for an appropriate pretrained optical/radar encoder
before feature extraction. No fit or quality claim is authorized by this
source screen alone.

## Retrieval attempt record

- Zenodo API metadata and the official record were read; record size, version,
  checksum, and license agree with the rendered record.
- A request for byte range `0-0` against the official `/content` endpoint
  returned HTTP 206 and `Content-Range: bytes 0-0/53695489854`.
- Later bounded header probes returned HTTP 206 for ranges `0-29`, `0-70`,
  `71-100`, `101-149`, `150-179`, and `150-240`. These exposed the top-level
  directory, `DATA_S2/`, and the first member name `S2_30000.npy`; the member
  payload begins after byte 240 and was not requested. The `180-240` request
  returned HTTP 500 (228-byte JSON error body), not ZIP content. Total HTTP
  response bytes across successful probes were 301, with 241 unique ZIP bytes;
  none was written to disk.
- The ZIP reader's bounded end-of-file central-directory request returned
  HTTP 500. A direct 22-byte end-of-file request timed out after 15 seconds.
- No successful payload bytes were retained; no fallback mirror, login, or
  access control was used. No GPU, model, training, or paid compute was used.
- The PASTIS-HD third-party card was read to assess the apparent metadata
  alternative; its metadata/data files were not accessed.
- No existing code, data, checkpoints, or runs were changed.

## Sources

- [Zenodo record and CC BY 4.0 license](https://zenodo.org/records/5735646)
- [Pinned authors' repository](https://github.com/VSainteuf/pastis-benchmark/tree/43a0eceb9f40a6e6b0863b1a591407877812efcc)
- [Authors' PASTIS-R paper](https://arxiv.org/abs/2112.07558)
- [ICCV supplement: regions and split construction](https://openaccess.thecvf.com/content/ICCV2021/supplemental/Garnot_Panoptic_Segmentation_of_Satellite_Image_Time_Series_ICCV_2021_supplemental.pdf)
- [Zenodo file preview](https://zenodo.org/records/5735646/preview/PASTIS-R.zip?include_deleted=0)

Machine-readable evidence: [`pastis-r-source-gate-20261202.json`](../../manifests/pretrained_reuse/pastis-r-source-gate-20261202.json).
