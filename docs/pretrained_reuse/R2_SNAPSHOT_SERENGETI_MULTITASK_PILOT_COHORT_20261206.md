# Snapshot Serengeti image-question pilot cohort — 2026-12-06

## Frozen cohort

Built a deterministic, site-disjoint exploratory cohort using only the
publisher's TRAIN sites. A seed-17 internal holdout reserves 36 of 179 sites
for development; 143 sites remain for fit. Species selection uses fit support
only, choosing the eight most-supported species. For each species and fold,
the cohort contains 128 positive and 128 negative image-question presence
decisions, sampled round-robin across the available sites with SHA-256 ranking
for ties.

Count is a separate auxiliary Decision task with the source's original 12
ordered options. It reuses sampled positive events only when the Dryad and LILA
count bins agree; this leaves 118–128 count queries per species per fold. The
agreement filter is a cross-file consistency check, not independent truth.
Count-bin support is highly skewed, and a few bins have very few examples, so
count quality will be descriptive and will not drive model selection.

| Fold | Sites in split | Selected unique events | Unique images | Presence queries | Count queries |
|---|---:|---:|---:|---:|---:|
| Fit | 143 | 2,030 | 5,300 | 2,048 | 992 |
| Development | 36 | 1,990 | 5,106 | 2,048 | 992 |

Every event and all of its media paths stay within one fold. The site-balanced
selector covers all 36 development sites; per-species development positives
cover 20–36 sites. Attempt 01 used a global event hash and concentrated some
species positives on fewer sites (for example, Impala on 9 of 20 eligible
development sites). That attempt is preserved locally but superseded; attempt
02 fixes the selection rule before fitting. No cohort output was chosen based
on model metrics.

## Planned model comparison

This is an image-plus-question Decision probe, not an Omni model. A frozen
DINOv2-small image representation is averaged across all images belonging to
the event; frozen MiniLM-L3 encodes the question and each supplied option. A
small shared fusion readout scores the options. Compare three fixed arms with
the same event/query cohort and seed-17 initialization:

1. presence-only (`no` / `yes`),
2. count-only (all 12 original bins),
3. joint shared latent with separate presence and count option-scoring heads
   and a loss for each task.

Report presence Accuracy/NLL/Brier/ECE by species and macro across species.
Report count Accuracy/NLL/Brier/ECE, each species' count-bin support, and
macro-by-species values separately. Compare the joint arm's presence scores
against the presence-only arm on identical query IDs. Cluster uncertainty by
capture site. These development results are for diagnosis only: the split is
not publisher validation, the latter has been exposed, and DINOv2 LVD-142M
overlap remains UNKNOWN.

The small image sample shows in-image camera/time overlays. The first fit will
mask the bottom 12% of every frame, with the exact same rule in both folds, to
avoid relying on those overlays. This can also hide animals at the image edge;
report this as a limitation. Raw media will be streamed in memory and not
stored. The separate unmasked robustness condition will be considered only if
the masked run yields interpretable results; it must use the same frozen query
IDs and must not replace the primary condition after seeing scores.

## Provenance and storage

The machine cohort is stored outside Git at
`D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\multitask-pilot-cohort-attempt-02\pilot-cohort.json`
(SHA-256 `b82c49ba9027feffa6118f3c63c35793ada36bb84745067bc0d5f1ab2dd806e3f`).
It includes per-query event/site IDs, media paths, options, targets, source
hashes, task/class support, and overlap checks. Raw images were not part of
this cohort build. No model, GPU, validation labels, or sealed audit was used.

The fixed cohort contains 10,406 unique image paths. A separate 44-image,
8-worker transfer probe measured 1.75 MB/s on the same LILA endpoint. Applying
that rate and the small-sample mean image size gives an **approximate** transfer
time of 74 minutes; actual size and speed must be measured during extraction.
Feature caches are expected to remain small; raw media will not occupy the
workspace. Existing C-drive free space is under 2 GiB, so all pilot outputs
must remain on D.

## Reproduction

```powershell
python -m scripts.pretrained_reuse.build_snapshot_serengeti_multitask_pilot_cohort `
  --consensus D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\source-metadata-attempt-01\consensus_data.csv `
  --all-images D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\source-metadata-attempt-01\all_images.csv `
  --site-split D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\source-metadata-attempt-01\SnapshotSerengetiSplits_v0.json `
  --metadata-directory D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\lila-coco-metadata-attempt-01 `
  --download-manifest D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\lila-coco-metadata-attempt-01\download-manifest.json `
  --output D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\multitask-pilot-cohort-attempt-02\pilot-cohort.json `
  --seed 17 --development-site-count 36 --top-species-count 8 `
  --fit-per-class 128 --development-per-class 128
```

The cohort and event hashes are registered in the accompanying manifest. This
is not yet a feature extraction, learned model, or quality result.
