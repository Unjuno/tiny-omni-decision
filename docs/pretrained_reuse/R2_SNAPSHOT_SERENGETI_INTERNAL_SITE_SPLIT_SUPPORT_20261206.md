# Snapshot Serengeti internal train-site split support — 2026-12-06

## Result

The official train set contains enough support for an **exploratory**
event-level image Decision pilot on common species, without consuming the
publisher validation. Of the 179 publisher-train sites, a deterministic
seed-17 hash split holds out 36 sites for development and leaves 143 fit sites.
After the pinned exact species/path match and human-event exclusion, the split
contains 180,437 fit events and 47,101 development events. Event and site IDs
are disjoint; their ordered-set hashes are recorded in the receipt.

The eight species below were selected using fit-site event counts only. Each
has development support across 20–36 independent camera sites, so the
candidate is not limited to one or two held-out sites.

| Species selected from fit support | Fit positives / sites | Development positives / sites |
|---|---:|---:|
| wildebeest | 62,032 / 141 | 14,578 / 36 |
| zebra | 43,151 / 141 | 12,310 / 36 |
| Thomson's gazelle | 20,955 / 134 | 6,029 / 36 |
| buffalo | 8,867 / 118 | 2,071 / 30 |
| elephant | 6,739 / 123 | 1,408 / 29 |
| impala | 5,600 / 76 | 1,777 / 20 |
| giraffe | 5,277 / 116 | 1,013 / 28 |
| Grant's gazelle | 4,268 / 134 | 1,041 / 32 |

This support justifies testing a narrow, camera-site-held-out **image plus
question** Decision task with a small frozen-feature readout. It does not
justify broad wildlife recognition, count quality, video reasoning, or
multimodal fusion. Counts across sites are not independent examples within a
species; uncertainty must be clustered by site. The internal development
sites are part of the publisher's train split, but are no longer used for
fitting in this pilot. They are development data, not blind validation.

## Data handling and limits

- Only official publisher train sites were aggregated. Publisher validation
  labels were not used for split selection, class selection, or support counts.
  LILA archives contain records from both splits and were decoded in memory;
  aggregation filtered to official train sites.
- The official train subset has 7,360 events with a human tag; every such
  event is excluded. A further 1,834 events failed the exact image-path set
  join and 1,430 failed the exact species-set join. These counts are specific
  to the pinned, case-normalized parser in the receipt.
- Labels remain event/sequence-level. The separate 16-event sample showed
  blurred, occluded, night, and visually empty individual frames, plus
  embedded camera/time overlays. Keep all images of an event together and
  aggregate at event level; do not copy the event label to each frame as an
  independent target.
- A 44-image, eight-worker fetch probe took 18.62 seconds for 32,605,186 bytes
  (2.36 images/s, 1.75 MB/s). This estimates only transfer on that small sample;
  it is not an end-to-end feature-extraction estimate.
- The exact/near overlap between Snapshot media and DINOv2 LVD-142M remains
  `UNKNOWN`. Any resulting model comparison is exploratory and must say so.
- No raw images were accessed by this split-support audit, no model was loaded,
  and no GPU was used.

## Reproduction

```powershell
python -m scripts.pretrained_reuse.audit_snapshot_serengeti_internal_site_split `
  --consensus D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\source-metadata-attempt-01\consensus_data.csv `
  --all-images D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\source-metadata-attempt-01\all_images.csv `
  --site-split D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\source-metadata-attempt-01\SnapshotSerengetiSplits_v0.json `
  --metadata-directory D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\lila-coco-metadata-attempt-01 `
  --download-manifest D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\lila-coco-metadata-attempt-01\download-manifest.json `
  --output D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\internal-site-split-attempt-01\split-support.json
```

The machine-readable output SHA-256 is
`15f080a5da8f08aa48ab49ea1a1062e302cdb907f3f33463d6e03b6315264038`. The
tracked summary receipt records its source hashes, event/site hashes, and
support table. This audit creates a usable train/development protocol; it does
not itself fit or evaluate a Decision model.
