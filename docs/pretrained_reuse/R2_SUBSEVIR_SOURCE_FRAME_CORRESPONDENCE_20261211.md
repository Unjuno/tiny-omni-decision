# sub-SEVIR source-frame correspondence audit — 2026-12-11

## Finding

A bounded source check read one training event (`R18082521517266`) from the
publisher TRAIN Zarr and fetched the corresponding source event blocks from the
four original SEVIR image HDF5 files using HTTP byte ranges. For each source
channel, a simple block-mean reduction to 48×48 was compared with the 12 local
Zarr rows. Every row's best-matching source frame was in the same consecutive
sequence, frames **27 through 38**, across `ir069`, `ir107`, `vil`, and `vis`.
This is evidence that the *relative image sequence order and cross-channel
frame mapping* are intact for this one event.

The result does not repair the Zarr absolute timestamps. The original catalog
center is 2018-08-25 21:50:00 UTC for the satellite channels and 21:51:15 UTC
for VIL. Under the pinned reader's five-minute frame schedule, source frames
27–38 are +15 through +70 minutes from those centers. The Zarr CF coordinate
for these rows instead declares 2018-08-25 00:15 through 01:10 UTC. The time
coordinate remains inconsistent by many hours. Do not use it for physical
time, forecasting, or temporal-offset labels.

## Measurements

| Source channel | Catalog file index | Source event bytes | Event SHA-256 | Best source frame for Zarr rows 0–11 | Pearson range after simple block mean |
| --- | ---: | ---: | --- | --- | ---: |
| `ir069` | 846 | 3,612,672 | `bd221e93000da7fd9b30d6719fa3574da9803cfcb4a22ccd3ed1780665f05bc0` | 27–38, consecutive | 0.99829–0.99857 |
| `ir107` | 846 | 3,612,672 | `8ebf40c80571897ad83ed42c336018f1ad982ebfc9775917bdef768d1bdf42e5` | 27–38, consecutive | 0.99752–0.99806 |
| `vil` | 894 | 7,225,344 | `fa8923217d06d5e0c89bc69b183c6456207fdcb0bb1de1857e559f45c1595faf` | 27–38, consecutive | 0.66308–0.77669 |
| `vis` | 106 | 57,802,752 | `3583acdb68256b21917cc51754a3b36d78caa4462863fff66bbc20a735c709f5` | 27–38, consecutive | 0.96595–0.98214 |

The total selected event payload was 72,253,440 bytes. The byte ranges were
accepted only after the HDF5 dataset was found contiguous and uncompressed and
the server returned HTTP 206 with the requested `Content-Range`. HDF5 metadata
reads also used remote byte ranges; their aggregate network transfer is not
known. No complete source HDF5 file was downloaded, and the event payload
blocks were held in memory only. Their hashes and range offsets are in the
manifest and external receipt.

The lower VIL correlation reflects that this check used only an 8×8 block mean
and did not reproduce the publisher's VIL rendering or value transform. It
still selected the same frame index for every row. The correlations are a
mapping diagnostic, not a pixel-equivalence or data-quality score.

## Data-quality boundary

This is one event, selected from the beginning of the frozen TRAIN Zarr, not a
random or representative sample. It verifies neither all 5,000 TRAIN events
nor any validation event. It also does **not** compare the publisher lightning
mask to the original GLM flash records. The prior publisher-mask consistency
check only showed that `label_1d_class` agrees with “any positive pixel” in
`label_2d_class`; it is not independent label validation.

Accordingly:

- The earlier frozen DINOv2 readout remains a publisher-label, per-row
development result.
- The coordinate defect still blocks physical-time and forecasting claims.
- The one-event image match reduces concern that all four Zarr image channels
  were arbitrarily shifted relative to each other, but does not clear the
  corpus for a temporal model or prove the labels are source-aligned.
- Do not launch architecture or temporal-model comparisons on this evidence.

## Next data gate

Before further model comparisons, audit a predeclared TRAIN-only sample across
multiple events: verify all four source-frame mappings and independently
reconstruct the publisher lightning mask from the corresponding original GLM
records using the pinned reader's projection and five-minute binning rules.
Record unmatched rows, duplicate times, missingness, and failures; do not
repair timestamps by inference. If the GLM-to-mask transform cannot be
reproduced, use a source with auditable labels/timestamps instead. Keep the
publisher validation labels out of this audit and do not open any sealed audit.

## Reproduction and artifacts

- Original SEVIR repository revision: `eb061805d61daba07572da4753a165b0ad64d5c3`.
- Original catalog SHA-256: `3209386cde96ffa80ccec3c1919090ffc601333cc651116f9fc48f224a5c2f57`.
- sub-SEVIR outer archive SHA-256: `3c8f89da9f28485dfa0b47f6f3394abe92cbf9be02f5c7bb6ca2deb2d6d05856`.
- Upstream frame schedule and per-row time behavior: pinned
  [`generator.py`](https://github.com/MIT-AI-Accelerator/eie-sevir/blob/eb061805d61daba07572da4753a165b0ad64d5c3/sevir/generator.py).
- External raw measurement receipt:
  `C:\CodexArtifacts\pretrained-reuse-r2-local\sevir-source-alignment-20261211-attempt-01\channel-alignment.json`,
  SHA-256 `7eec9d258b912c3644616e6c108c21b1501bb0ca7c2706db43606fa40eca715a`.
- The measurement scripts are stored alongside that receipt. Runtime was
  Python 3.11.16, NumPy 2.4.6, h5py 3.16.0, fsspec 2026.2.0, and Zarr 2.18.7.
- No model, GPU, validation feature, validation label, sealed audit, source
  corpus, or legacy artifact was modified or used.

The machine-readable summary is
[`subsevir-source-frame-correspondence-20261211.json`](../../manifests/pretrained_reuse/subsevir-source-frame-correspondence-20261211.json).
