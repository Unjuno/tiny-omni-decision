# CAP consented activity video data gate — 2026-12-01

## Decision

CAP is the strongest newly screened lead for a **video-only fine-grained
activity Decision task**, but it is **not admitted for fitting yet**. Its
official source describes visually grounded, atomic activities, a tree-structured
label space, non-overlapping actions, and consented subjects, with 512 fine
classes and 780 collectors. The authors publish CC BY 4.0 terms. This is much
closer to a data-rich video Decision task than the sparse Open Images
four-choice construction.

This is not an Omni or audio-video dataset: the direct target is activity from
video, and it does not establish audio necessity. It also does not yet establish
the independent group key needed for a fresh train/development split or the
label-support distribution after such a split. The paper reports aggregate
counts of 905,369 activity-classification train/validation clips, 132,271
sequestered classification test clips, and 416,900 activity-detection clips;
these aggregates were read as source documentation only. No test labels or
media were accessed.

## Pinned source and local feasibility

- Official source repository `visym/cap`, branch `main` observed at
  `8a04fd865667cd80c661e552e260ea0de8ab41d5`.
- Official project page and WACV 2023 paper describe the source and CC BY 4.0
  license. The page says every subject consented to public sharing for advancing
  computer vision research; confirm that intended product-model development is
  within the consent scope before using identifiable video.
- Read-only `HEAD` and S3 object-list requests found two monolithic train
  archives: classification clip is 308,736,485,473 bytes and padded
  classification is 414,871,950,280 bytes. Both support byte ranges, but the
  bucket exposes only these archive objects under `train/`, not per-example
  shards. Their multipart ETags are not file SHA-256 hashes.
- At inspection, C: had 0 free bytes and D: had 236,098,232,320 free bytes.
  The smaller archive alone exceeds D: headroom by about 67.6 GiB, before any
  extracted media or feature cache. No download, partial range probe, AWS job,
  media listing beyond object names, model, or GPU work was started.

## Required next gates

1. Establish a supported small acquisition unit or provide adequate local
   storage; do not begin a 309 GB transfer into a smaller free volume.
2. Using the exact archive manifest, verify per-record collector/subject,
   collection, activity-instance and video identity fields. Build a
   collector-disjoint split and report class support and identity leakage
   before reading evaluation labels.
3. Freeze a supplied-option activity task and answer policy from the ontology;
   preserve the activity hierarchy and avoid selecting only easy classes after
   inspecting validation performance.
4. Use a development subset with enough independent collectors and define the
   test boundary before media/feature extraction. Keep the sequestered test
   sealed.
5. Only then evaluate a pinned frozen video encoder and matched video-removed,
   label-prior, shuffled-video and source-group controls. This remains a
   video-only task, not evidence that audio or joint AV helps.

## Machine record

See [`cap-video-source-gate-20261201.json`](../../manifests/pretrained_reuse/cap-video-source-gate-20261201.json).
The screen did not modify or consume any dataset files.
