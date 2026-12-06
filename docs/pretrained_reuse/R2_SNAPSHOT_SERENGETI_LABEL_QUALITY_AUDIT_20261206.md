# Snapshot Serengeti label quality audit — 2026-12-06

## Decision

**`DATA_QUALITY_SCREEN_COMPLETE; NOT_ADMITTED_FOR_FIT`.** Snapshot Serengeti
has a large, useful multi-label image dataset and public site-held-out
train/validation data. Consensus labels agree well with the mapped expert
subset for species and count, but behavior labels have no expert check and the
validation and expert labels have now been inspected and are development-only.
The LILA image release explicitly removes human-tagged images and applies the
CDLA-Permissive variant; its image path can therefore support an image-only
multi-output probe after exact media/index matching. This dataset has no
synchronized audio or sensor channels, so it cannot demonstrate general Omni
or fusion quality.

No image/video media was downloaded, no encoder or model was loaded, and no GPU
was used. The source remains unadmitted for model fitting pending a separate
privacy-safe media-sampling and encoder/provenance review, plus resolution of
the LILA-to-consensus label discrepancies described below.

## Data and split integrity

The audit hash-validated the Dryad/Zenodo metadata and labels plus the
publisher's train/validation site split. Its 179 train sites and 46 validation
sites are disjoint and exactly reconcile with all 225 sites in the previously
screened `search_effort.csv`. Every consensus capture event maps to one site;
all species labels belonging to an event stay together. The source's
expert-gold table contains 4,149 event IDs: 4,089 map to a site through the
publisher image index and 60 do not. Those 60 were reported as unmapped rather
than silently assigned or dropped into a metric.

| Split | Sites | Consensus events | Species labels | Multi-species events |
| --- | ---: | ---: | ---: | ---: |
| Train | 179 | 238,162 | 249,697 | 11,442 |
| Validation | 46 | 81,753 | 84,974 | 3,195 |

Multi-species means 2 or more species in the event. Keep a multi-label target;
turning each event into one mutually exclusive class would discard valid
labels. The validation labels and expert subset are public and were exposed
during this audit. The official split is site-disjoint, but there are only 46
validation sites, so site-level uncertainty is low-power. Coordinates in the
consensus metadata show the nearest validation site is 1.10 km from any train
site; 3 of 46 validation sites are within 1.5 km and 14 are within 2 km. Two
sites have small coordinate updates (maximum spread 188 m). The publisher
split is site-disjoint, not a wide geographic-buffer split. This is not a
blind or sealed test.

## Consensus versus expert subset

The comparison excludes expert rows marked `impossible`, reported separately.
It compares the full species set per capture event and does not collapse
multi-species records to a single class.

| Measure | Train | Validation |
| --- | ---: | ---: |
| Mapped expert events compared, excluding impossible | 3,045 | 1,015 |
| Exact event species-set matches | 2,972 | 982 |
| Exact set match rate | 97.60% | 96.75% |
| Mean event-level species-set Jaccard | 0.9837 | 0.9719 |
| Micro precision / recall / F1 | 0.9904 / 0.9783 / 0.9844 | 0.9754 / 0.9699 / 0.9726 |
| Impossible expert events | 21 | 8 |
| Expert events with a human label | 61 | 13 |

These are agreement statistics between publisher crowd consensus and the
source's expert subset, not model accuracy. They do not establish that every
label is correct or that the model can achieve the same values. The audit
does not infer quality from only the exact-match score: per-species support
ranges from 13–77,506 train events and 4–23,154 validation events, with a
substantial long tail. Any later task must specify its species/target scope
from train data and report per-class metrics and abstention/unknown handling.

Count is an ordinal 12-bin target (`1` through `10`, `11-50`, `51+`), not a
continuous number. On matched species-event pairs, train exact-bin agreement
is 76.65% (2,459/3,208) and within one ordinal bin is 91.52%; validation is
75.73% (780/1,030) and 87.48%. On single-species events only, the corresponding
within-one-bin values are 91.97% (2,789 pairs) and 88.47% (945 pairs). This is
crowd-versus-expert agreement, not model accuracy. The wide upper bins make
ordinal distance imperfect; never treat the category indices as equal-width
counts.

The same species-event rows contain six crowd-aggregated behavior fractions
(Standing, Resting, Moving, Eating, Interacting, Babies). Across train rows,
the mean annotation fractions are 0.453, 0.097, 0.431, 0.310, 0.0269, and
0.0357, respectively; validation values are 0.481, 0.113, 0.383, 0.313,
0.0257, and 0.0330. At least half of annotators selected Interacting on only
0.84% of rows and Babies on 2.21% of train rows (0.84% and 2.00% of validation
rows). The values are soft multi-label vote fractions, not verified
probabilities or expert-validated truth. In particular, the rare outputs need
per-label support and loss/threshold analysis; no arbitrary resampling or
weighting is justified by this screen alone.

## Annotation concentration and privacy checks

Eight consensus rows have more than 100 `NumClassifications`; all eight exceed
600, with the largest at 701 classifications and 619 species votes. The source
paper defines `NumClassifications` as the total number of users who classified
that capture event, while `NumVotes` counts users selecting that species
([Swanson et al., 2015](https://doi.org/10.1038/sdata.2015.26)). These are
annotation-effort metadata, not duplicate species votes or evidence of a
malformed aggregate. Keep them in the source statistics; do not cap or remove
events based on this field or on model performance. This definition does not
establish independence between users or explain the reason for unusually high
review effort on these particular rows.

Human is a publisher species label in 7,360 train and 2,491 validation
consensus events. It appears in 61 train and 13 validation expert events.
The LILA image release states that human-class images are removed for privacy
while the labels remain in metadata. Excluding every human-tagged capture event
under that rule would retain 230,802/238,162 train events and 79,262/81,753
validation events, removing 19,923/6,651 image files. Only 78 train and 27
validation human-tagged events also contain a wildlife label; retain this
event-level exclusion policy to avoid images from those mixed captures. These
figures are metadata-derived eligibility counts; they do not yet prove each
image-to-label URL match or file absence.

## LILA v2.0 crosswalk and privacy-object spot check

Downloaded and SHA-256-verified all six official LILA v2.0 COCO metadata
archives (about 3.20 million image rows and 1.18 million sequence IDs in
total); image bytes were not downloaded. The COCO labels are sequence-level,
so multiple image rows from the same sequence must remain one grouped example.
Across all six seasons, sequence IDs stay within one site and the publisher's
site split; no train/validation subject overlap or cross-season subject ID
reuse was found.

The crosswalk to Dryad consensus is strong but not exact. Of 319,915 consensus
capture events, 317,408 IDs occur in LILA metadata; 2,507 do not. Of those
317,408 matched IDs, the per-event species set agrees exactly after the single
`monkeyvervet`/`vervetMonkey` alias normalization on 315,386 (99.36%). There
are 2,022 species-set mismatches: 1,466 train and 556 validation. These may be
version or mapping differences; they are not silently corrected. LILA also has
8,252 non-empty subject IDs absent from the Dryad consensus file. Empty-only
unmatched sequences are expected because the consensus table omits blanks.
Do not join labels and images by ID alone; require the exact path-set check and
apply an explicit policy for mismatched or unmatched events.

Under the existing event-level human exclusion rule, the matched wildlife-only
crosswalk contains 307,660 events: 305,688 exact species-set matches (99.36%)
and 1,972 mismatches (1,430 train, 542 validation). Human-tagged events were
excluded before this figure; mixed human/wildlife events are excluded as whole
events. These counts identify a possible clean join for a future probe, but do
not resolve the non-empty LILA-only events or prove image object identity.

The image-path identity check now compares each matched event's complete
`all_images.csv` path set with the LILA COCO `file_name` set. Exactly
317,407/317,408 matched consensus event IDs have identical path sets. The only
path mismatch is train event `ASG0000abz`: Dryad lists the same frame both with
and without a duplicate-copy `(2)` suffix; LILA contains only the unsuffixed
path. This event is human-labeled and is excluded by the existing privacy
policy. After that event-level human exclusion, all 307,660 Dryad/LILA-matched
events have exact path sets. Combining exact species-set agreement and exact
path sets leaves a metadata-clean candidate cohort of 227,538 train and 78,150
validation events. It is not proof that every remote image object is available
or authorized for local extraction.

For human-excluded, exact-species-set events, target-by-target LILA versus
Dryad agreement was also measured on species-event rows. Count bins match
exactly on 225,156/238,841 train rows (94.27%) and 77,054/81,289 validation
rows (94.79%). Behavior values are compared within an absolute tolerance of
0.005, consistent with the apparent two-decimal LILA representation; the mean
absolute error (MAE) is shown to avoid hiding larger deviations:

| Target | Train within 0.005 | Train MAE | Validation within 0.005 | Validation MAE |
| --- | ---: | ---: | ---: | ---: |
| Standing | 86.30% (206,118/238,841) | 0.00598 | 85.42% (69,434/81,289) | 0.00640 |
| Resting | 95.61% (228,351/238,841) | 0.00161 | 94.55% (76,861/81,289) | 0.00206 |
| Moving | 88.99% (212,556/238,841) | 0.00461 | 88.40% (71,860/81,289) | 0.00486 |
| Interacting | 97.14% (232,017/238,841) | 0.00102 | 96.74% (78,639/81,289) | 0.00112 |
| Young present / Babies | 97.16% (232,060/238,841) | 0.00104 | 97.23% (79,041/81,289) | 0.00099 |
| Eating | no values (0/238,841) | — | no values (0/81,289) | — |

These are cross-file target consistency statistics, not model scores and not
expert behavior accuracy. Count categories are exact strings, not a distance
metric. Only the count target is currently suitable as a clean secondary
supervision candidate; behavior labels remain crowd-derived auxiliary targets
with feature-specific disagreement and no independent gold. The validation
labels are public and exposed, so none of these values are blind evaluation.

The LILA behavior fields do not fully match the proposed six-output target:
`eating` has zero non-null annotation values in both splits in these COCO
archives; LILA uses `young_present` where the Dryad source calls the related
behavior `Babies`. The remaining behavior values are crowd-derived, and this
audit found no independent expert behavior gold. Thus a species multi-label
head and ordinal count head are plausible image-only tasks after exact
crosswalk and privacy gates; behavior heads are exploratory auxiliary targets,
not verified accuracy tasks. This dataset provides no action feedback or
future-state labels, so it does not validate a closed perception-action loop
or a world-model prediction head.

As a narrow privacy check, HTTP `HEAD` requests were made for one human-labeled
and one wildlife image path per season. All six human paths returned 404 and
all six wildlife paths returned 200. No response body or image bytes were
read. This supports the publisher's human-image-removal statement but is only
a 12-object spot check, not a proof over the full release.

The attempt-09 LILA audit receipt records per-season split, exact image-path
crosswalks, target-level cross-file agreement, and the human-excluded subset.
Its SHA-256 is
`6cd5531336aac2f138b6c5adf0384085f8a190bf435fc32aa2de0f035ac4ee68`; the
separate 12-object HEAD receipt SHA-256 is
`07cec39f99b68fdae2a5cc5c101a6c61b34a1e69aff049ca04700940128885c2`.

## Rights, exposure, and limits

- The Dryad metadata/label record is represented as CC0 in the matching
  Zenodo deposit. The project identifies the images as CC BY 4.0; attribute
  the original image source and pin its applicable terms before media use.
- The benchmark has historical public competition exposure; validation and
  expert labels are now explicitly exposed development data. Do not describe
  them as blind or use this source for a sealed claim.
- General pretrained-encoder exposure to these images is unknown. Before
  feature extraction, audit the exact encoder checkpoint, revision, license,
  runtime dependencies, and known pretraining overlap under R1.
- The publisher site split is suitable for a first site-held-out probe, but
  only has 46 validation sites. A future uncertainty analysis should resample
  sites, disclose the small cluster count, and report a predeclared spatial
  buffer sensitivity. At 2 km, 14 validation sites would be removed, leaving
  only 32 validation sites; do not quietly switch the benchmark split.
- This is camera-trap imagery with sequence organization and multi-label
  targets. It does not test audio, video temporal understanding, sensors, or
  cross-modal fusion.
- The associated species/count rows may support separate heads (multi-label
  species and ordinal count) sharing a frozen image representation, once exact
  image-label joins and remaining source discrepancies are resolved. Behavior
  heads should remain exploratory because they lack independent gold and LILA's
  `eating` field is empty. They do not support a future-prediction head: there
  is no reliable same-animal identity or adjudicated next-state target.

## Reproduction and pinned inputs

The CPU audit is implemented in
`scripts/pretrained_reuse/audit_snapshot_serengeti_train_quality.py`; its
regression tests are in
`tests/test_audit_snapshot_serengeti_train_quality.py`.

Inputs are stored outside Git under
`D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\source-metadata-attempt-01\`.
SHA-256 values:

| Input | SHA-256 |
| --- | --- |
| `consensus_data.csv` | `1cffda9c0dbc71596b1d258f569d1c0fc7f46e2bde2e95e9e0378d379b4c5180` |
| `gold_standard_data.csv` | `87aa1191eec51049473fe47bfb313838d4a726589236cdd89620ae48634a9501` |
| `all_images.csv` | `e6e130b76060d19f90fb28ef12ec81fb5a652ac894fa77f5142b2711455558ba` |
| `SnapshotSerengetiSplits_v0.json` | `769281406407271a9f359c2d48013eb357c88d784f1533beb5ce85f7fcb20d7e` |
| `search_effort.csv` | `9010ae2ca6b3b9e67d7f49e9c0075301654be23d5a5f1cc7909ee72207a98e71` |

The machine-readable receipt is
`manifests/pretrained_reuse/snapshot-serengeti-label-quality-audit-20261206.json`.

```powershell
python -m scripts.pretrained_reuse.audit_snapshot_serengeti_train_quality `
  --consensus D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\source-metadata-attempt-01\consensus_data.csv `
  --gold-standard D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\source-metadata-attempt-01\gold_standard_data.csv `
  --all-images D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\source-metadata-attempt-01\all_images.csv `
  --site-split D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\source-metadata-attempt-01\SnapshotSerengetiSplits_v0.json `
  --search-effort D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\search_effort.csv `
  --output D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\source-metadata-attempt-01\train-quality-audit.json
```

The output path is create-only; this preserves the first audit result.

The pinned LILA metadata and crosswalk audit is implemented in
`scripts/pretrained_reuse/audit_snapshot_serengeti_lila_index.py`, with CPU
regression tests in `tests/test_audit_snapshot_serengeti_lila_index.py`. It
validates the six archive hashes, site/sequence grouping, event/species/target
agreement, and exact image-path sets against `all_images.csv` without opening
media files:

```powershell
python -m scripts.pretrained_reuse.audit_snapshot_serengeti_lila_index `
  --metadata-directory D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\lila-coco-metadata-attempt-01 `
  --download-manifest D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\lila-coco-metadata-attempt-01\download-manifest.json `
  --site-split D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\source-metadata-attempt-01\SnapshotSerengetiSplits_v0.json `
  --consensus D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\source-metadata-attempt-01\consensus_data.csv `
  --all-images D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\source-metadata-attempt-01\all_images.csv `
  --output D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\lila-coco-metadata-attempt-01\index-audit-attempt-09.json
```
