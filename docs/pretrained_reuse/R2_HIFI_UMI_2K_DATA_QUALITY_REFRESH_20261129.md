# HiFi-UMI-2K data-quality and split refresh — 2026-11-29

## Decision

Keep HiFi-UMI-2K as the strongest current physical-action data candidate, but
do not fit a Decision readout yet. The current release has commercially
permissive CC BY 4.0 terms and its paper says faces are masked. It also reports
strong capture/action fidelity. However, the released subset has only 110+
scenes, provides a single `train` split, and the inspected episode metadata
contains no scene, session, operator, subject, or other usable group key. The
data has continuous actions and language task labels, not a frozen calibrated
option-selection target. We cannot make a leakage-safe scene-held-out
validation from the exposed export metadata alone.

This is a data admission result. It does not say that a different fusion
architecture would fix the missing grouping or label contract.

## Pinned release and rights

- Publisher: [HiFi-UMI-2K dataset](https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K)
- Repository revision: `a53b7b5784afdd50b2fda9195c9f724ef75ffdaf`; live API still
  reported this same HEAD and `lastModified` `2026-07-29T02:17:44Z` on
  2026-11-29.
- Dataset card/API license: CC BY 4.0; the card explicitly permits commercial
  adaptation with attribution. The paper says released faces are masked and
  discourages behavioral surveillance and identity tracking. The paper/card
  do not state participant consent terms, so that provenance remains
  undocumented here; no identity-related task is proposed.
- The paper distinguishes the full source corpus (480+ scenes) from the
  released HiFi-UMI-2K subset (110+ scenes, 482,100+ episodes). The prior
  source screen correctly kept the candidate unadmitted but left the released
  subset scene count unresolved; this refresh corrects that point from the
  publisher's paper.

## Full repository metadata inventory

The pinned Hugging Face tree lists 5,176 files totalling
`16,042,058,644,025` bytes (16.04 TB / 14.59 TiB). The public card reports 16
TB. This is far larger than local free space and no video media was acquired.

All 398 `meta/info.json` files were read from the pinned revision (4,490,557
bytes total). They have one schema and one dataset ID, sum to 482,060 episodes
and 192,297,515 frame rows, and each declares a `train` split only. The
40-episode difference from the paper's rounded `482,100+` figure is preserved
as a source-count discrepancy, not silently reconciled. All 398 files expose
the same source-key set; their media-map values are identical and do not
identify scene or participant groups. The canonical sorted
`path|SHA256(file bytes)` manifest hash is
`d7919a777ec1c8e00417c30e09880c917bcd038ebf52ebc7baad5f28e02312f0`.

Eight evenly spaced episode-metadata Parquet files were fetched from chunks
0000, 0057, 0113, 0170, 0227, 0284, 0340, and 0397 (12,916,934 bytes total).
Their schemas were identical. The sampled tables include episode indices,
task text, frame ranges, camera-file offsets/timestamps, and feature statistics,
but no scene, site, environment, operator, session, person, subject, collection,
batch, or device group column. This is a sample across the release, not proof
that every Parquet file has the same rows or lacks hidden group metadata.

In chunk 0000, 1,125 episodes span 38 task labels; per-label episode support
ranges from 1 to 112 (median 19). This is a single-chunk distribution check,
not a claim about the full release. In that part, frame-range lengths match the
episode length for all 1,125 rows. The released feature schema includes six
video streams, 20D state and action vectors, and validity masks. No video or
frame content was fetched or decoded.

## Data quality and task suitability

The publisher's paper reports approximately 3 mm local end-effector error,
cross-sensor offsets below 40 microseconds, fewer than one dropped frame per
270,000 frames, 98% trajectory reconstruction, and 98% simulation replay
validation. These support physical/action fidelity, not correctness of every
task or subtask label. The annotation pipeline drafts task/subtask descriptions
and boundaries with an AI model, then uses sampling-based human inspection and
final verification; no numeric inter-annotator agreement or full manual review
rate is reported in the reviewed paper.

The release is therefore promising for a later video-plus-state temporal
action-prediction study. It is not yet an admitted calibrated Decision
benchmark: the target is continuous action, and a candidate-option protocol
must be defined without turning arbitrary action bins into a quality claim.

## Admission gates

| Gate | Evidence | State |
|---|---|---|
| Declared reuse license | CC BY 4.0 with commercial adaptation allowed and attribution | Pass for dataset license; consent provenance remains undocumented |
| Media privacy | Paper says faces are masked; no media was inspected | Partial; do not do identity tasks |
| Dataset scale | 482,060 episodes / 110+ released scenes / 14.59 TiB | Large corpus, but below the provisional 200 independent-scene floor |
| Split integrity | One `train` split; no usable group IDs in 8 sampled episode tables | Fail closed pending group mapping |
| Label quality | Strong trajectory/synchronization checks; AI-assisted task annotation with sampled human review; no numeric agreement | Partial; verify target labels before fitting |
| Decision target | Continuous action plus task text; no fixed option distribution | Not defined |
| Local feasibility | Full release exceeds C: and D: free capacity; one sampled part is 37.765 GiB | Full acquisition infeasible; no streaming plan tested |

No model, cache, training run, feature extraction, video media, or sealed
evaluation was changed or accessed. GPU was not used. The exact machine-readable
receipt is
[`hifi-umi-2k-data-quality-refresh-20261129.json`](../../manifests/pretrained_reuse/hifi-umi-2k-data-quality-refresh-20261129.json).

## Next evidence needed

1. Obtain a publisher-supplied mapping from released episode/media IDs to
   independent scene groups, or another verifiable scene-disjoint export.
2. Freeze a Decision target tied to the task: define candidate actions and
   target construction from existing labels before model fitting; measure
   label ambiguity and option-only shortcuts.
3. Use scene-grouped train/validation/audit partitions. With only 110+ released
   scenes, report the group-count limitation and do not present the result as
   a high-power generalization estimate.
4. Only then test a small, cached video+state sample and matched video-only,
   state-only, text-only, shuffled-stream, and missing-stream controls.

Until those gates pass, keep exploring data sources and existing task-specific
Path A evidence. Do not compensate for missing data provenance with more
branches, cross-attention, or auxiliary losses.

## Sources

- [Pinned publisher dataset revision](https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/tree/a53b7b5784afdd50b2fda9195c9f724ef75ffdaf)
- [Publisher dataset card and license](https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K)
- [Publisher technical report, arXiv:2607.25895v1](https://arxiv.org/html/2607.25895v1)
