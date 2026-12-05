# TreeSatAI TRAIN metadata screen — 2026-12-06

## Decision

`SCREENED_NOT_ADMITTED_FOR_FIT`. The pinned publisher TRAIN metadata is large
enough to examine a shared representation with two classification heads
(species and stand age), and the dataset has synchronized aerial, Sentinel-1,
and Sentinel-2 inputs. It is not yet suitable for a quality claim or a Path A
fit: the official geometry does not expose stable stand/site ancestry, the
stronger BI source has sparse species support, and the weaker WEFL targets
were partly derived from aerial-photo interpretation. No pretrained encoder
for these exact inputs has been selected or run.

This is a source screen and split-support diagnostic, not an experiment result.
No model, checkpoint, media payload, GPU, or official test metric was used.

## Pinned source and data handling

- Publisher record: [TreeSatAI Benchmark Archive on Zenodo](https://zenodo.org/records/6780578), version **1.0.1**, record DOI `10.5281/zenodo.6780578`.
- The record lists **CC BY 4.0**. Attribute the record and authors if the
  source is used. The article says the aerial and forest-administration data
  were supplied by Lower Saxony State Forests; rights for those underlying
  assets still need source-level confirmation before a product-directed fit.
- The pinned metadata files are `train_filenames.lst` (1,661,374 bytes,
  publisher MD5 `a1a0148e8120b0268f76d2e98a68436f`, SHA-256
  `6c4db86a1a30498b3f59681e1fdb2a2a5c0c57e974434ff8a1bc7010ef3d1501`) and
  `geojson.zip` (8,067,442 bytes, publisher MD5
  `aa749718f3cb76c1dfc9cddc2ed201db`, SHA-256
  `c73d6143a2e635fb673924aea7015260c8ee00c5864da7a5a6702392f5c5d4d9`).
- The TRAIN list has 45,337 unique filenames: 7,223 `BI` and 38,114 `WEFL`.
  The numeric sample ID plus source identity joins exactly to 45,337 TRAIN
  records in each of the three geometry entries. All geometry uses
  `urn:ogc:def:crs:EPSG::25832`.
- Only the TRAIN list and GeoJSON archive were downloaded to
  `D:\\CodexArtifacts\\treesatai-train-metadata-20261206-attempt-01`. No
  imagery, `labels.zip`, or `test_filenames.lst` was downloaded. Filename
  tokens encode species and age, so they must never become model input; use
  opaque IDs and the image bytes only.

### Test-data handling disclosure

The GeoJSON archive itself contains TRAIN and TEST features. During initial
format reconnaissance, a temporary `json.loads` inspection parsed the full
GeoJSON documents in order to print only property-key names. It did not print,
aggregate, or use TEST label values, and no model selection or test metric was
performed. However, this means TEST properties were technically deserialized
in that reconnaissance process; this project will not describe the publisher
TEST as untouched/blind or use it as the sealed audit. The committed reader
now checks the raw `SPLIT` marker before deserializing a feature and only reads
TRAIN identities, source, year, and geometry.

## Train-only support and grouping

The audit parses labels only from publisher TRAIN filenames and reads
TRAIN-only `p.GeoJSON`, `bb_60m.GeoJSON`, and `bb_200m.GeoJSON` geometries. It
does not inspect GeoJSON label fields. The 60 m boxes measure 60.8 m in each
dimension in the published geometry; the 200 m boxes measure 200 m.

| Source | TRAIN rows | Species classes / minimum rows | Age classes / minimum rows | 5 km spatial cells | Minimum class cells |
|---|---:|---:|---:|---:|---:|
| BI | 7,223 | 19 / 16 | 10 / 96 | 384 | 12 (species), 54 (age) |
| WEFL | 38,114 | 20 / 166 | 12 / 282 | 899 | 31 (species), 108 (age) |

BI is the stronger target source: the paper describes permanent inventory
points on a 100 m grid and field-collected main-species and stand-age data.
Nevertheless, one BI species has only 16 samples; one of five deterministic
5 km-cell folds has no sample for that class. WEFL improves apparent class
coverage, but its labels originate from administrative surveys and
interpretation of aerial imagery, with the publisher warning that labels can
be outdated or wrong. This creates a potential input/label dependence for
aerial-only experiments. Do not mix BI and WEFL without recording source and
running source-stratified controls.

The five-fold screen assigns complete 5 km EPSG:25832 cells using a stable
SHA-256 cell hash and excludes TRAIN records whose 200 m sensor footprints
overlap a held-out footprint. In each BI fold, 1,262–1,639 rows are held out;
64–79 nearby training rows are removed by the overlap guard. Each WEFL fold
holds out 6,455–8,191 rows and removes 282–399 nearby training rows. This
addresses sampled patch overlap only. The publisher geometry exposes sample
points and patch boxes, not a stable stand/polygon ID; 5 km cells are therefore
spatial proxies, not verified independent sites. A valid task split still
needs a publisher-level source/stand lineage or a more conservative spatial
protocol justified before fitting.

Prior-use screening found no TreeSatAI reference in repository commit history
before this screen. This cannot establish non-overlap with all encoder
pretraining corpora or opaque feature caches; audit the chosen checkpoint's
provenance before quality selection.

## What the branch-loss proposal means here

This dataset could support two task-specific probability heads from a shared
frozen multimodal latent: species and age, each with its own cross-entropy
loss. It cannot validate speech, drawing, human action imitation, video
temporal reasoning, or a general Omni claim. The species and age targets are
also related labels from the same forest source, so separate heads do not by
themselves demonstrate independent capabilities.

The repository has already implemented the key architecture mechanism on a
different, narrow task. The existing RoboCasa experiment uses frozen DINOv2
and MiniLM features, temporal input encoders, shared cross-attention latents,
and separate action, future-state, future-video, and stage outputs with
different losses. Its measured evidence is mixed:

- On the same 443 train / 117 validation windows, the multi-task action head
  had 60.7% Accuracy versus 57.3% for the action-only control, but NLL was
  slightly worse (0.7855 vs 0.7843). A scene-group interval for Accuracy
  difference was −3.8 to +10.3 percentage points. The source had 79 training
  scenes and 20 validation scenes, so this is weak development evidence.
- The expanded, exposed scene validation found cross-attention better than
  late fusion on action/future-state errors. Adding auxiliary losses did not
  consistently beat the matched action-only head. Future-state and future
  DINO-feature predictions both lost to persistence baselines.
- A fixed 50:50 ensemble of cross-attention and late-fusion models improved
  some narrow point metrics on the same exposed simulator validation, while
  requiring two readouts. No output was fed back as a future observation;
  no speech/drawing branch or human-rated world outcome was trained.

These records are in
[`R2_ROBOCASA_SHARED_LATENT_MULTITASK_20261130.md`](R2_ROBOCASA_SHARED_LATENT_MULTITASK_20261130.md),
[`R2_ROBOCASA_SHARED_BRANCHES_RESULTS_20261130.md`](R2_ROBOCASA_SHARED_BRANCHES_RESULTS_20261130.md),
and [`R2_ROBOCASA_MULTITASK_ENSEMBLE_20261202.md`](R2_ROBOCASA_MULTITASK_ENSEMBLE_20261202.md).
The fit summary hash and history hash still match the documented artifacts;
the ensemble JSON hash also matches. The proposal therefore does not need a
duplicate RoboCasa run. The next useful test is a new data source with
independent, trustworthy targets.

If a future TreeSatAI study clears the source gates, compare in order and on
one frozen TRAIN-only spatial split:

1. Each single input and late-fusion features with a shared readout and
   separate species/age probability heads.
2. The same frozen features and losses with one small cross-attention fusion
   layer. Compare against the parameter-matched late-fusion arm.
3. A fixed prediction ensemble only if validation improves the predeclared
   per-task quality and calibration enough to justify its extra inference cost.

Record input ablations, group-paired uncertainty, calibration, parameter
count, package bytes, latency, and loss-gradient norms. Add PCGrad or tune task
weights only if a reproducible gradient conflict is observed and the change is
predeclared. Do not feed generated outputs back into future inputs without
real time-aligned action/outcome data and an explicit closed-loop test.

## Reproducibility and cost

- Audit code: `scripts/pretrained_reuse/audit_treesatai_train_metadata.py`.
- Unit tests: `tests/test_audit_treesatai_train_metadata.py` (5 passed).
- Machine-readable summary: `manifests/pretrained_reuse/treesatai-train-metadata-screen-20261206.json`, SHA-256
  `bc46058b3a2c0bfeb9ccda89024497db52d3491af42dbd732f771435210780c2`.
- External summary copy: `D:\\CodexArtifacts\\treesatai-train-metadata-20261206-attempt-01\\audit.json`, SHA-256 above. Dataset inputs remain outside Git.
- Source commit: `db5966b00043fdaf7fb116303d50e72c7bf0a5d1` (`codex/r2-data-next-20261202`).
- Runtime: local Python/stdlib parser, CPU only; approximately 14 seconds for
  the full metadata join and spatial screen after download. No model, GPU,
  cloud compute, or cost.
- The new parser was tested to ensure a TEST feature is rejected before its
  JSON object is decoded. Ruff passes.

## Next gate

Do not train from this screen. First verify source-level rights for the media
payloads, resolve or conservatively bound the missing stand/site identity,
decide whether the BI class floor is adequate for the defined task, and audit
pretraining overlap for the selected encoder. In parallel, continue finding
product-relevant sources for audio, natural video, and text; this one
image/sensor taxonomy cannot meet the overall Omni objective.
