# sub-SEVIR next-frame target data audit — 2026-12-01

## Question and boundary

Before adding another output branch or cross-attention layer, this audit asks a
narrow data question: does the existing sub-SEVIR frame target reward actual
short-term change, or can a simple persistence rule explain it? It compares the
stored target channel array against two fixed, untrained rules:

1. **Persistence:** predict the next frame with the immediately previous frame.
2. **Linear extrapolation:** predict `2 * x[t] - x[t-1]`, with no clipping.

This is a data-only diagnostic, not a model evaluation or evidence of general
multimodal Decision quality. It does not test speech, drawing, action, or
cross-modal consistency branches. It does not establish whether a learned latent
prediction objective would help.

Only the frozen source-group **train** IDs were used. The script reads Zarr
`features`, `id`, and `n_channel`; it never opens label arrays, predictions,
checkpoints, or the validation/sealed-audit feature rows. The pinned source task
manifest is hashed but not parsed by the audit. Its pre-existing eligibility
rule defines the 5-minute cadence. No data were downloaded and no GPU was used.

## Frozen data and integrity

| Item | Value |
|---|---|
| Source | Existing local sub-SEVIR training Zarr, `[60000, 48, 48, 4]` |
| Stored channels | `ir069`, `ir107`, `vil`, `vis` |
| Train windows / distinct target rows | 9,032 / 9,032 |
| Events / source groups | 2,265 / 1,675 |
| Train sample ID SHA-256 (newline-delimited) | `0b088742707a23c8c2b61867dfae54365f7e8cf952a5ae4e7effb73a119c255a` |
| Source-group split SHA-256 | `2efe68a530b9a1a1ef3b6bf6aef4edd913f0f36af9f1d34cf898ac414b9092a7` |
| Source task manifest SHA-256 | `3adcaf1713a562772ff44ba0bbf15533c411eb187699b96d0764139745e46b4b` |
| Zarr `.zmetadata` SHA-256 | `cdcef87021e848a08f661e7caa30abb7a31810d7326f7c9a286c468d0523101a` |

The exact frozen split and its grouping rule are documented in the prior
[source-grouped Path A report](R2_SUBSEVIR_SOURCE_GROUPED_PATHA_20261201.md).
This audit independently verified train/validation group, event, and sample-ID
disjointness from the split receipt. For every selected target, the row IDs at
`t-2`, `t-1`, and `t` match the event named by the frozen sample ID. All read
pixels were finite. No claim is made that the proxy grouping proves storm
independence where NOAA episode metadata is absent.

## Results

The metric is per-frame mean absolute error over valid stored pixels, averaged
within each source group and then macro-averaged over the 1,675 groups. The
paired 95% percentile interval resamples source groups (5,000 replicates, seed
17); delta is **linear extrapolation minus persistence**, so positive values
favor persistence.

| Channel | Persistence MAE | Linear extrapolation MAE | Delta (95% group-bootstrap CI) | Pixels exactly unchanged from previous frame |
|---|---:|---:|---:|---:|
| ir069 | 0.07399 | 0.09575 | +0.02176 `[+0.01978, +0.02397]` | 1.90% |
| ir107 | 0.08283 | 0.10459 | +0.02175 `[+0.02049, +0.02307]` | 1.01% |
| vil | 0.06970 | 0.10331 | +0.03361 `[+0.03118, +0.03602]` | 68.25% |
| vis | 0.08413 | 0.12747 | +0.04335 `[+0.04058, +0.04627]` | 11.43% |

The linear rule had higher group-macro MAE in every channel; all paired intervals
exclude zero. `vil` also has a high exact pixel persistence rate, consistent
with a sparse-changing radar field in this stored representation. The numbers
are in the existing preprocessed channel-array scale, not physical-unit error.
The exact-zero fraction in the stored arrays is not interpreted as missingness
or absence of weather events.

## Interpretation for the proposed multi-output architecture

This result is a warning against adding a generic next-frame **pixel
reconstruction** loss and assuming it creates useful temporal reasoning. A
branch can get low error by copying the previous frame, particularly for `vil`.
The current data therefore do not justify a more complex shared-latent or
cross-attention model on the basis of this auxiliary target alone.

The result does **not** show that multiple output heads, cross-attention, or
learned recurrent state cannot work. It says the target must carry the intended
capability. A better next data gate is to identify independently grouped,
rights-cleared episodes with non-persistent, task-relevant targets (for example
lightning onset/motion or an action consequence) and verify that a simple
baseline cannot solve them by copying. Separate output losses should only be
considered after each target has a clear label/source contract and usable
train/validation groups. Keep data review ahead of architecture sweeps.

## Reproduction and artifacts

- Source commit: `772b41c028a76a2f6615b8def4e956a7548dba43`.
- Audit command used Python 3.11 in an isolated environment with NumPy 2.1.3,
  Zarr 2.18.7, and numcodecs 0.15.1; Blosc was limited to one thread.
- Initial pass took 61.0 seconds. A second pass additionally verified the
  source-manifest hash; all four channel metrics and bootstrap intervals were
  exactly identical. The exact duration of the second pass was not captured.
- No model was loaded or trained, no GPU was used, and no compute cost was
  incurred.
- External result directory:
  `C:\CodexArtifacts\pretrained-reuse-r2-active\subsevir-nextframe-target-audit-20261201-attempt-01`.
  The validated result is `results-validated.json` (SHA-256
  `e9e46df23a43f256336b4e625822231666f36e88376079d0aa05774c83587e53`). The
  earlier `results.json` is retained, not overwritten; it has identical
  numeric results.
- Implementation: `scripts/pretrained_reuse/audit_subsevir_nextframe_targets.py`.
- CPU tests: `tests/test_audit_subsevir_nextframe_targets.py` (2 passed).
- Machine-readable receipt:
  [sub-SEVIR next-frame target audit](../../manifests/pretrained_reuse/subsevir-nextframe-target-data-audit-20261201.json).

The output is development-only. It must not be described as a held-out quality
score, a 95–98% result, or validation for the broader Pretrained World
Representation Reuse objective.
