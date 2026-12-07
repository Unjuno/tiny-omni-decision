# TreeSatAI TRAIN-only sensor data screen — 2026-12-08

## Decision

`PROMISING_SENSOR_DATA_NOT_ADMITTED_FOR_PATH_A_FIT`. TreeSatAI v1.0.1 is a
rights-pinned source with aligned aerial, Sentinel-1 SAR, and Sentinel-2
optical inputs. The official TRAIN filename list contains 45,337 unique rows,
including 7,223 BI-source rows and 38,114 WEFL-source rows. This is a useful
data candidate for a narrow sensor-fusion Decision task. It does not establish
independent spatial support, label correctness, or useful multimodal gains.

No Sentinel/airborne imagery, label or geometry member payload, publisher
validation/test list, model, feature cache, or sealed audit was opened. No
training, inference, or GPU work occurred.

## Pinned source and what was inspected

- Zenodo record: [TreeSatAI Benchmark Archive v1.0.1](https://zenodo.org/records/6780578),
  DOI `10.5281/zenodo.6780578`, record revision `6780578`.
- The live Zenodo API identified version `1.0.1`, license `CC-BY-4.0`, and
  `train_filenames.lst` at 1,661,374 bytes with publisher MD5
  `a1a0148e8120b0268f76d2e98a68436f`.
- The downloaded TRAIN-only list SHA-256 is
  `6c4db86a1a30498b3f59681e1fdb2a2a5c0c57e974434ff8a1bc7010ef3d1501`.
- The official [data-description paper](https://essd.copernicus.org/articles/15/681/2023/essd-15-681-2023.html)
  describes 50,381 aligned aerial/S1/S2 image patches and labels for 20 tree
  species / 15 genera. It says labels are derived from two forest
  administration sources: BI ground-inventory points (13 m radius, on a 100 m
  grid) and WEFL stand polygons. It describes BI as more precise, and warns
  that WEFL labels can be outdated or mislabeled. It also says multiple WEFL
  samples can be drawn within a polygon and are at least 20 m apart, while
  each patch is 60 m across. Consequently, WEFL rows can share a parent stand
  and overlapping image area.
- `labels.zip` (581,109 bytes) and `geojson.zip` (8,067,442 bytes) were later
  fetched from the same pinned record and verified against its published MD5
  values. Their ZIP central directories only were inspected; no member payload
  was extracted or read. `labels.zip` contains one undivided
  `TreeSatBA_v9_60m_multi_labels.json`; `geojson.zip` contains three undivided
  GeoJSON files (`bb_200m.GeoJSON`, `bb_60m.GeoJSON`, `p.GeoJSON`). The archive
  member layout does not provide a clearly TRAIN-only label or geometry file,
  so neither archive was used for label or spatial analysis. The publisher test
  filename list, S1/S2 imagery, and aerial imagery were not fetched or opened.

## TRAIN filename audit

The parser matched all 45,337 nonempty lines to
`<label>_<age-class>_<unique-sample-id>_<BI|WEFL>_NLF.tif` with no duplicate
filenames or parse failures.

| Source token | TRAIN rows | Meaning and limitation |
|---|---:|---|
| BI | 7,223 | Ground-inventory source; this is the stronger label stratum, but rows are not proven spatially independent. |
| WEFL | 38,114 | Administrative stand-polygon source; a polygon may contribute multiple nearby/overlapping patches, and the paper notes possible stale labels. |

The 20 filename label tokens include the non-genus token `Cleared`. BI support
is concentrated in a small number of genera: Pinus 2,532; Fagus 1,522; Picea
954; Quercus 587; Pseudotsuga 335; Acer 289; Larix 244; Betula 242; and
Fraxinus 233. Other BI genus counts range from 16 to 115. These are filename
label counts, not verified independent-group counts or the multi-label target
values in the unopened label archive. WEFL carries 3,701 `Cleared` rows;
there is no BI `Cleared` row.

Every `(source, sample_id)` pair appears once. The paper calls this field a
unique sample ID; it is not a stand/polygon key or geographic coordinate.
Therefore uniqueness of sample IDs does not solve spatial leakage, and the
BI source's 100 m grid alone does not provide enough information to create a
spatially blocked split from this file list.

## Data-quality and task implications

1. A reasonable future task is to score whether a supplied genus is present,
   using the publisher's TRAIN-only multi-label proportions and a
   predeclared threshold/uncertainty rule. Do not infer an absent label from a
   filename token until the target contract is checked against the official
   multi-label data.
2. BI-only training/evaluation is preferable for a first label-quality
   result, but nine genera have at least 200 BI filename rows before any
   train/calibration/development split. Rare genera cannot support the same
   quality claim without more independent support.
3. A group audit needs a TRAIN-only parent or spatial key. The filename list
   does not contain one. Obtain only train geometry or a publisher-provided
   training group map, if the official archive provides it; otherwise do not
   claim independent scene generalization.
4. The publisher's fixed split is train/test, not a ready train/calibration/
   development partition. Do not inspect or tune on the publisher test list or
   labels. Construct project splits from TRAIN only after spatial groups and
   class-wise support are verified.
5. TreeSatAI tests aerial/SAR/optical sensor fusion. It does not test the
   required text, natural-image, speech-audio, or video tasks, and it cannot
   establish the general Omni Decision target.
6. No pretrained sensor checkpoint was assessed against these data in this
   screen. R1 checkpoint compatibility and pretraining-overlap review must
   precede feature extraction.

The small metadata archives do not resolve the TRAIN-only gate. In particular,
their undivided member layout provides no safe evidence that reading a member
would exclude publisher-test labels/geometries. A documented official filtering
procedure keyed by `train_filenames.lst`, or a publisher-provided TRAIN-only
export, is required before these contents can be analyzed.

The current evidence therefore supports further TRAIN-only spatial/label
audit, not model fitting, checkpoint selection, or a broad quality claim.

## Reproduction

From the repository root:

```powershell
python scripts/pretrained_reuse/audit_treesatai_train_file_list.py `
  --train-list D:\CodexArtifacts\pretrained-reuse-r2-local\treesatai-train-metadata-screen-20261208-attempt-01\train_filenames.lst `
  --output D:\CodexArtifacts\pretrained-reuse-r2-local\treesatai-train-metadata-screen-20261208-attempt-01\aggregate-v2.json
```

The script enforces the official byte count, publisher MD5, and observed
SHA-256; it rejects duplicates and unknown filename forms, writes a
machine-readable report to a new path only, and explicitly does not call
unique sample IDs independent groups. The external aggregate SHA-256 and
metadata archive hashes are recorded in
[`treesatai-train-data-screen-20261208.json`](../../manifests/pretrained_reuse/treesatai-train-data-screen-20261208.json).

The small CPU tests cover filename parsing, source counts, duplicate and
unknown-row rejection, spatial-independence caution, hash enforcement, and
JSON serialization. No image or label payload is stored in Git.
