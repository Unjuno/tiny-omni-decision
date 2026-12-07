# TreeSatAI TRAIN-only sensor data screen — 2026-12-08

## Decision

`PROMISING_SENSOR_DATA_NOT_ADMITTED_FOR_PATH_A_FIT`. TreeSatAI v1.0.1 is a
rights-pinned source with aligned aerial, Sentinel-1 SAR, and Sentinel-2
optical inputs. The official TRAIN filename list contains 45,337 unique rows,
including 7,223 BI-source rows and 38,114 WEFL-source rows. This is a useful
data candidate for a narrow sensor-fusion Decision task. It does not establish
independent spatial support, label correctness, or useful multimodal gains.

No Sentinel/airborne imagery, non-TRAIN geometry, publisher
validation/test list, model, feature cache, or sealed audit was opened. The
label JSON was streamed through an exact TRAIN filename allowlist; values for
non-TRAIN keys were skipped without JSON decoding. No training, inference, or
GPU work occurred.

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
- `labels.zip` (581,109 bytes) and `geojson.zip` (8,067,442 bytes) were fetched
  from the same pinned record and verified against published MD5 values. The
  ZIP member listings show one label JSON and three GeoJSON files, with no
  split-specific names. The official record describes the label JSON as the
  multi-label mapping for training patches. The label audit below used the
  pinned TRAIN list as an exact key allowlist and skipped all other values
  without decoding them. GeoJSON payloads remain unopened. The publisher test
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

The exact TRAIN filename list and each GeoJSON feature's `SPLIT` / `IMG_ID`
fields resolve the train-only spatial filter. Only feature geometries marked
`train` and matching a TRAIN filename were decoded; all 5,044 non-TRAIN
geometries were skipped. The geometry contains `ID`, `IMG_ID`, `SOURCE`,
`YEAR`, `SPLIT`, and class-description fields, but no parent stand/polygon ID.
Therefore the audit can enforce patch-overlap groups, not same-stand grouping.

The current evidence still does not admit model fitting or checkpoint
selection: label semantics/version and parent-stand independence remain
unresolved, and no pretrained sensor checkpoint has passed R1 review.

## TRAIN-only multi-label integrity audit

The pinned `labels/TreeSatBA_v9_60m_multi_labels.json` mapping was scanned with
the 45,337 exact TRAIN filenames as the only value-decoding allowlist. All
45,337 TRAIN names matched; 5,044 other keys were skipped without decoding
their values. No publisher test list or test metrics were opened or computed.

Observed TRAIN-only findings:

- Per-file label component counts after collapsing repeated genus names:
  1: 17,567; 2: 18,313; 3: 7,617; 4: 1,619; 5: 203; 6: 18.
- 1,548 rows repeat a genus across component entries. For genus support counts,
  components were grouped by genus; no values were altered.
- The values are described by the publisher as proportions, but 35 individual
  components exceed 1 (maximum 2.0), 51 rows sum above 1.005, and 8,166 rows
  sum below 0.995. The observed sum range is 0.005–2.0. No row was clipped or
  renormalized. The `Fagus_sylvatica_8_29283_WEFL_NLF.tif` TRAIN example has a
  raw `Fagus` component of 1.77931, illustrating why these cannot be treated
  as calibrated probabilities as-is.
- The Zenodo landing page mentions a v1.0.2 multi-label JSON bug fix, but the
  pinned record API reports v1.0.1 and its versions endpoint lists v1.0.1 / v1.0.0
  records only. A corrected v1.0.2 artifact was not identified or substituted.

These findings are a data-contract blocker, not a model result. The sensor task
remains unadmitted until the publisher clarifies the intended target semantics
and provides a verifiable corrected revision or the anomaly is independently
resolved. This report does not infer that every value outside [0,1] is an error;
it records the contradiction with the publisher's proportion example.

## TRAIN-only GeoJSON and overlap-group audit

The official `geojson.zip` hash and exact member list were verified. Each
FeatureCollection has 50,381 features and EPSG:25832 coordinates. The parser
reads `SPLIT` and `IMG_ID` to select features; it materializes geometry only
when `SPLIT == "train"` and the `IMG_ID` stem exactly matches a name in the
pinned TRAIN list. For the other 5,044 features, geometry values are skipped
without JSON decoding. All three members matched all 45,337 TRAIN filenames.

The registered TRAIN feature properties are the same 14 fields in each
member: `AKL`, `BT_BOT`, `BT_DEU`, `BT_ENG`, `BT_GEN`, `ID`, `IMG_ID`,
`SOURCE`, `SPLIT`, `YEAR`, `l0`, `l1`, `l2`, and `l3`. There is no parent
stand/polygon identifier, so we cannot claim same-stand independence from this
archive.

Positive-area intersection of actual TRAIN patch bounding boxes yields:

| Patch extent | Connected overlap groups | TRAIN samples in groups >1 | Largest group |
|---|---:|---:|---:|
| 60.8 m (observed) | 36,239 | 15,064 | 23 |
| 200 m | 11,025 | 40,367 | 525 |

The 60.8 m observed box width is retained from geometry rather than rounded to
the nominal 60 m. These are overlap components, not parent stands. The
publisher TEST geometries were not decoded, so no cross-split overlap claim is
made. Any project split using this candidate must keep each TRAIN overlap
component together; a product-quality claim would still need parent-stand
grouping or a clearly stated limitation.

## Reproduction

From the repository root:

```powershell
python scripts/pretrained_reuse/audit_treesatai_train_file_list.py `
  --train-list D:\CodexArtifacts\pretrained-reuse-r2-local\treesatai-train-metadata-screen-20261208-attempt-01\train_filenames.lst `
  --output D:\CodexArtifacts\pretrained-reuse-r2-local\treesatai-train-metadata-screen-20261208-attempt-01\aggregate-v2.json

python -m scripts.pretrained_reuse.audit_treesatai_train_label_json `
  --train-list D:\CodexArtifacts\pretrained-reuse-r2-local\treesatai-train-metadata-screen-20261208-attempt-01\train_filenames.lst `
  --labels-zip D:\CodexArtifacts\pretrained-reuse-r2-local\treesatai-train-structure-audit-20261208-attempt-01\labels.zip `
  --output D:\CodexArtifacts\pretrained-reuse-r2-local\treesatai-train-structure-audit-20261208-attempt-01\train-label-audit-v2.json

python -m scripts.pretrained_reuse.audit_treesatai_train_geojson `
  --train-list D:\CodexArtifacts\pretrained-reuse-r2-local\treesatai-train-metadata-screen-20261208-attempt-01\train_filenames.lst `
  --geojson-zip D:\CodexArtifacts\pretrained-reuse-r2-local\treesatai-train-structure-audit-20261208-attempt-01\geojson.zip `
  --output D:\CodexArtifacts\pretrained-reuse-r2-local\treesatai-train-structure-audit-20261208-attempt-01\train-geojson-audit-v3.json
```

The scripts enforce the official byte counts, publisher MD5 values, and
observed SHA-256 hashes; they reject duplicate/unknown filenames, refuse output
overwrites, skip non-TRAIN label values without decoding, and explicitly do not
call unique sample IDs independent groups. External audit hashes are recorded in
[`treesatai-train-data-screen-20261208.json`](../../manifests/pretrained_reuse/treesatai-train-data-screen-20261208.json).

The small CPU tests cover filename parsing, train-only label value skipping,
train-only geometry selection, overlap grouping, duplicate and unknown-row
rejection, hash enforcement, and JSON serialization. No media or raw label
payload is stored in Git.
