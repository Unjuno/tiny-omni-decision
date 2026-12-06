# Snapshot Serengeti fit-site expert coverage — 2026-12-06

## Decision

The count target is **not ready for another fit or count-balanced resampling**.
Across the eight species in the frozen scale4x cohort and the full 143-site fit
population, the 4x cohort's small expert-overlap result (25/27 exact count
queries) does not describe the population. A fit-site-only comparison found
2,104 comparable species/event count pairs, of which 1,540 (73.2%) exactly
matched the exposed expert table. This is a coverage diagnostic, not a
representative label-error estimate: expert rows are sparse, exposed, and not
probability-sampled by species or count bin. They do not establish which source
is correct without image adjudication.

The current scale4x positive sample is also compositionally different from the
eligible fit population. Count bin `1` is 36.6% of eligible pairs but 57.1% of
selected positive pairs. Bins `5` through `10` together are 18.2% of eligible
pairs and 10.0% of selected positive pairs. The cohort's 3,930 count queries
include only cross-file-agreeing labels; 166 of its 4,096 selected positive
species/event pairs were excluded from the count task for Dryad/LILA count
disagreement. Do not call the 4x sampler count-bin-balanced.

Keep the existing Path A runs and cohort unchanged. Before fitting count again,
obtain a blinded, site-stratified review with enough independent fit sites in
the weak bins, then freeze any revised sampling policy using fit data only.
Treat species-presence and ordinal-count targets separately. Do not apply
expert-agreement rates as loss weights: the expert subset is not a random
sample. This image-only audit does not admit Snapshot Serengeti for multimodal
quality claims, and does not close its media-rights or DINOv2 overlap gates.

## Scope and isolation

- Source: frozen Snapshot Serengeti publisher TRAIN metadata, LILA v2.0
  metadata, the already-frozen seed-17 internal site split, the scale4x fit
  cohort, and `gold_standard_data.csv`.
- Fit population: 143 locked fit camera sites, 180,437 eligible capture
  events, 156,889 species/event pairs for the eight selected species.
- Group rule: all events from a camera site remain together. The 36 internal
  development sites were identified from the frozen split but their labels
  were not parsed or aggregated. The parser rejects non-fit sites before
  accessing consensus species/count fields; LILA and expert rows are filtered
  to fit event IDs only.
- Eligibility: event has no human label; complete Dryad/LILA image-path sets
  match; full species sets match. Source count bins are retained for coverage;
  count supervision in the pre-existing cohort still requires exact Dryad/LILA
  count-bin agreement.
- The cohort inputs and hashes are pinned. The output contains only aggregate
  event/site counts and count-bin confusion, no event IDs or media.
- No publisher validation labels, sealed audit, image bytes, model, or GPU was
  used. The unrelated RTX 3080 workload remained untouched.

## Fit-only support and sample mix

Percentages in the first two share columns use 156,889 eligible pairs and 4,096
selected positive pairs, respectively. The expert exact rate is descriptive
within the available exposed expert pairs for that bin. Cells with no
comparable experts remain unknown.

| Source count bin | Eligible pairs | Eligible share | Selected positive pairs | Selected share | Count queries | Expert comparable | Exact | Expert exact rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 57,387 | 36.6% | 2,338 | 57.1% | 2,313 | 661 | 606 | 91.7% |
| 2 | 25,331 | 16.1% | 610 | 14.9% | 588 | 324 | 266 | 82.1% |
| 3 | 16,471 | 10.5% | 336 | 8.2% | 305 | 235 | 162 | 68.9% |
| 4 | 11,597 | 7.4% | 185 | 4.5% | 168 | 195 | 129 | 66.2% |
| 5 | 8,771 | 5.6% | 142 | 3.5% | 129 | 134 | 63 | 47.0% |
| 6 | 6,360 | 4.1% | 94 | 2.3% | 74 | 102 | 49 | 48.0% |
| 7 | 4,749 | 3.0% | 54 | 1.3% | 44 | 87 | 32 | 36.8% |
| 8 | 3,701 | 2.4% | 48 | 1.2% | 39 | 58 | 15 | 25.9% |
| 9 | 2,187 | 1.4% | 38 | 0.9% | 27 | 37 | 11 | 29.7% |
| 10 | 2,714 | 1.7% | 32 | 0.8% | 24 | 38 | 6 | 15.8% |
| 11–50 | 16,794 | 10.7% | 208 | 5.1% | 208 | 228 | 197 | 86.4% |
| 51+ | 827 | 0.5% | 11 | 0.3% | 11 | 5 | 4 | 80.0% |

The apparent fall in exact agreement through bins 5–10 and the 80% value in
bin 51+ must not be interpreted as reliable bin-specific error rates. Bin 51+
has only five expert-comparable pairs from two camera sites. Across all 96
species×count-bin cells, six have no eligible fit examples, 26 have no
comparable expert examples, and 24 have fewer than five comparable examples.
The full 96-cell support, site counts, and confusion pairs are retained in the
external hash-pinned JSON artifact.

## Reproduction

The CPU-only audit took about 25 seconds and used a new create-only output
directory. It checks pinned source hashes, the exact 143-site and 180,437-event
split hashes, and the scale4x cohort hash before aggregation. Attempts 01–03
are preserved outside Git; do not use their results. Attempts 01–03 used a
helper that loaded internal-development rows from the publisher TRAIN set
before filtering aggregates. Attempt 04 parses target fields only for the
frozen fit-site set and is authoritative.

```powershell
python -m scripts.pretrained_reuse.audit_snapshot_serengeti_fit_site_expert_coverage `
  --consensus D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\source-metadata-attempt-01\consensus_data.csv `
  --all-images D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\source-metadata-attempt-01\all_images.csv `
  --site-split D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\source-metadata-attempt-01\SnapshotSerengetiSplits_v0.json `
  --metadata-directory D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\lila-coco-metadata-attempt-01 `
  --download-manifest D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\lila-coco-metadata-attempt-01\download-manifest.json `
  --cohort D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\multitask-pilot-cohort-scale4x-attempt-01\pilot-cohort.json `
  --expert D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\source-metadata-attempt-01\gold_standard_data.csv `
  --output D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\fit-site-expert-coverage-attempt-04\results.json
```

- Source commit before this audit: `ee6098f8a104de2bcaff540394950636d5ba0c4d`.
- Analysis script SHA-256: `45eb0bb85f4e2ac5e3a3b882d11b834c60042b140965b6ee870ad87059a8948d`.
- Result: `D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\fit-site-expert-coverage-attempt-04\results.json`, 119,067 bytes.
- Result SHA-256: `6BCFCDBB8D25A5CDAA09D2E0ECBC592856B22AA1AD634869530796A11F276980`.
- Input hashes and aggregate receipt: [machine-readable manifest](../../manifests/pretrained_reuse/snapshot-serengeti-fit-site-expert-coverage-20261206.json).
- Tests: four targeted CPU tests pass; Ruff passes for the new audit and tests.

This result changes the immediate data priority, not model architecture: count
labels in the selected cohort are too weakly covered and differ materially by
bin. Existing runs remain development-only and unchanged. The expert table is
exposed development metadata and this comparison is not a sealed evaluation.
