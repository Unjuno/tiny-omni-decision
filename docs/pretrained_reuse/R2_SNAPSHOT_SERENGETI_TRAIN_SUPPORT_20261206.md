# Snapshot Serengeti train target-support follow-up — 2026-12-06

## Result

This CPU-only follow-up refines the previously recorded metadata-clean train
cohort; it does not admit the source for fitting. After excluding every
human-tagged capture event and requiring an exact Dryad-to-LILA image-path set
and species-set match, the pinned train split contains **227,538 events across
179 independent camera sites**. Its 238,841 species-event rows cover 47
species. The six LILA archives and source tables were hash checked. Validation
labels were ignored during aggregation; prior work has already exposed the
public validation and expert labels, so this source cannot serve as a blind
audit.

| Check | Observed |
| --- | ---: |
| Publisher train sites | 179 |
| Train consensus events | 238,162 |
| Events with any human label, excluded as a whole | 7,360 |
| Remaining wildlife events | 230,802 |
| Wildlife events with exact media-path set | 228,636 |
| Exact media-path and species-set events | 227,538 |
| Eligible independent camera sites | 179 |
| Eligible species-event rows | 238,841 |
| Dryad/LILA count-bin agreement | 225,156 / 238,841 (94.27%) |
| Dryad/LILA count-bin disagreement | 13,685 / 238,841 (5.73%) |

The count agreement is cross-file consistency, **not independent ground truth**.
Within the 47 species, support ranges from 12 events at 12 sites to 76,610
events at 177 sites. Thirteen species have fewer than 200 events; one occurs at
fewer than 10 train sites. For 281 species × count-bin combinations, 101 have
fewer than 20 events and 72 occur at fewer than five sites. A future task must
predefine its supported labels and group-level metrics from train data instead
of treating every count bin as equally learnable.

The metadata records 38,862 eligible events with one image, 66 with two, and
188,610 with three or more. LILA frame records yield the same distribution in
this join. These counts do not establish useful temporal variation, visual
quality, or pixel identity. This is an image/camera-trap source, not evidence
for audio/video/sensor fusion or closed-loop prediction.

## Interpretation for the multi-output proposal

The source does provide distinct labels attached to shared capture events:
species presence and a 12-bin ordinal count. That makes a shared representation
with separate output losses a testable **image-only** hypothesis. It does not
show that multiple heads help: the count labels disagree across two metadata
releases on 5.73% of otherwise eligible species-event rows, and the small
species/count tails are weakly supported. A multi-output model should therefore
be compared against a species-only readout and a count-only readout on the same
site-grouped development split, with task weights fixed before evaluation.
Behavior heads remain unsuitable for a quality claim because they lack
independent gold and have previously documented label-contract gaps.

This follow-up does not download image bytes, load a pretrained encoder, fit a
model, use a GPU, or inspect any blind/sealed audit. Admission remains blocked
on the separate privacy-safe media availability review and pinned checkpoint /
encoder-pretraining overlap audit. No Path A implementation or measured model
evaluation is completed here; the roadmap's R1/R2 model gates remain open.

## Reproduction and provenance

The exact run command was:

```powershell
python scripts/pretrained_reuse/analyze_snapshot_serengeti_train_support.py `
  --consensus D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\source-metadata-attempt-01\consensus_data.csv `
  --all-images D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\source-metadata-attempt-01\all_images.csv `
  --site-split D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\source-metadata-attempt-01\SnapshotSerengetiSplits_v0.json `
  --metadata-directory D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\lila-coco-metadata-attempt-01 `
  --download-manifest D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\lila-coco-metadata-attempt-01\download-manifest.json `
  --output C:\CodexArtifacts\snapshot-serengeti-train-support-20261206-attempt-01\train-support.json
```

The analysis validates the publisher train/validation site split and requires
the exact known input hashes. It parses the six metadata archives but
aggregates only events whose site is in the publisher train split. Existing
source and crosswalk audits remain the authority for licensing, privacy policy,
and validation exposure. See
[`R2_SNAPSHOT_SERENGETI_LABEL_QUALITY_AUDIT_20261206.md`](R2_SNAPSHOT_SERENGETI_LABEL_QUALITY_AUDIT_20261206.md)
and [`R2_SNAPSHOT_SERENGETI_LILA_INDEX_AUDIT_20261206.md`](R2_SNAPSHOT_SERENGETI_LILA_INDEX_AUDIT_20261206.md)
for those limits.

The result JSON is local and is not committed. Its SHA-256 is
`F2FF7FB6A886CF834D30549B04B01E080ECDE144EF36CF4AF8D6D1A577EA5684`; the
tracked summary receipt is
[`snapshot-serengeti-train-support-20261206.json`](../../manifests/pretrained_reuse/snapshot-serengeti-train-support-20261206.json).
