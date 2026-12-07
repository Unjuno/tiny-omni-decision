# BigEarthNet v2 parent-scene split audit — 2026-12-08

## Decision

Do not use the publisher's patch split to claim generalization to unseen
Sentinel-2 scenes. In the pinned metadata, every validation and test parent
scene also occurs in train. A newly grouped split would have at most 115
Sentinel-2 parent scenes, below the project's provisional 200-group screening
threshold. Keep this as a possible narrow SAR/optical land-cover task, not as
evidence for audio-video Decision quality or a general Omni model.

## Source and method

The publisher describes BigEarthNet v2.0 as 549,488 Sentinel-1/Sentinel-2
paired image patches, 115 optical Sentinel-2 tiles, 312 radar scenes, and 19
multi-label CORINE land-cover classes. Its page declares CDLA-Permissive-1.0.
The screened official metadata file is 3,616,349 bytes with SHA-256
`408911df2da7092da9ecc72071972a808ec486ba09f6cb048f7716793d14ded6`.
It contains 480,038 rows; the publisher notes separate exclusions for
seasonal snow, clouds, and cloud shadows.

The audit reads only `patch_id` and `split`. The parent Sentinel-2 scene key
is the patch ID with its final row and column grid coordinates removed. It
counts exact parent-key overlap between the publisher's train, validation,
and test assignments. It does not inspect labels, raster imagery, or model
outputs. Reproduce it with:

```powershell
py -3.11 scripts/pretrained_reuse/audit_bigearthnet_v2_parent_scene_splits.py `
  --metadata D:\CodexArtifacts\pretrained-reuse-r2\bigearthnet-v2-metadata-screen-20261207\metadata.parquet
```

## Results

| Publisher split | Metadata rows | Parent S2 scenes |
|---|---:|---:|
| Train | 237,871 | 115 |
| Validation | 122,342 | 111 |
| Test | 119,825 | 100 |

All 111 validation scenes and all 100 test scenes also occur in train. There
are 111 train/validation, 100 train/test, and 100 validation/test shared
parent scenes. This is patch-neighbor scene overlap; it does not mean the
exact same patch IDs occur across splits. It can still make the public split
measure interpolation within known acquisitions rather than generalization to
unseen acquisitions.

The source may support a narrowly defined multisensor classification study:
paired SAR and optical observations of land cover. It does not supply the
audio/video signals, action/decision options, or verified joint-input
necessity needed for the broader project target. The official publisher's 115
optical parent scenes also leave too few independent scene groups for the
current provisional screening threshold. No data was admitted for fitting.

## Scope and limits

- Pinned release: BigEarthNet v2.0.0, Zenodo record 10891137.
- Official metadata SHA-256 is recorded in
  `manifests/pretrained_reuse/bigearthnet-v2-parent-scene-split-audit-20261208.json`.
- Official publisher: [BigEarthNet v2.0](https://bigearth.net/).
- Official release record: [Zenodo 10891137](https://zenodo.org/records/10891137).
- Official metadata file: [metadata.parquet](https://zenodo.org/records/10891137/files/metadata.parquet?download=1).
- Only IDs and split names were read. No label values, image pixels, sealed
  audit data, model, or checkpoints were accessed. No GPU or paid compute was
  used.
- The screen does not prove the dataset unusable for every task. It rejects
  the published split for a previously unseen-scene quality claim and records
  the small number of available parent optical scenes as a constraint.
