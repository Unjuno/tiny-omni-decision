# CATER future-position auxiliary experiment protocol — 2026-12-09

## Question

Does a dense, exact, aligned future physical-state target help the frozen-feature
video Decision task? The already-tested future DINO CLS cosine objective did
not show a clear paired Decision gain. This follow-up uses CATER's
mask-aligned XYZ positions as the auxiliary target. It tests a concrete
multi-output shared temporal latent: categorical Decision cross-entropy plus
continuous future-position SmoothL1. No sensor, speech, image-generation,
body-action, or output-feedback branch is implied.

## Data admission gates

Before fitting, extract only position targets from the same pinned TRAIN
revision used by the existing frozen DINOv2-S cache. Keep the existing feature
cache read-only. Use the same exact-video-hash split policy and require:

1. Every pinned TRAIN shard is reopened at its immutable GCS generation and
   passes size/MD5/SHA and zlib checks. Per-record CRC32C was already verified
   for all 100 exact compressed shards by the frozen-feature extraction; the
   target-only reread must match those recorded generation/size/MD5/SHA values
   exactly before inheriting that CRC evidence. If any prior CRC result or hash
   match is missing, stop and recheck CRC32C directly.
2. Every visible target at frame 24 has finite XYZ after aligning mask channel
   `m` to object-position row `m-1`; absent objects are masked out, never
   treated as coordinates at zero.
3. Train and validation sample-ID row order matches the feature cache exactly,
   independent of host-specific CRLF/LF line endings. On success, preserve the
   reference ID-file bytes so both caches have identical file hashes.
4. Frame-24 count labels recomputed from masks match the existing count cache
   row-for-row.
5. Train/validation video identities are disjoint; raw media is not retained;
   official TEST and sealed audit remain unopened.

If any gate fails, stop before training and preserve the failure receipt.

## Fixed comparison

- Data: same 31,752 train and 7,612 development-validation videos and ordered
  DINOv2-S frame features as the existing count readout; the readout sees only
  frames 17–23. The target count and XYZ coordinates are from frame 24.
- Encoder: frozen `facebook/dinov2-small@ed25f3a31f01632728cabb09d1542f84ab7b0056`.
- Primary-only comparator: existing seed-17 Decision LSTM checkpoint from
  CATER readout attempt 02, selected at epoch 128 by validation NLL. It is
  evaluated read-only; its checkpoint is not the initialization for the new
  fit.
- Candidate: fresh seed-17 LSTM Decision readout plus a 30-value XYZ head for
  ten object slots. Initialize the LSTM and Decision head in the same order as
  the Decision-only baseline before initializing the XYZ head.
- Position normalization: per-axis mean and standard deviation computed only
  from visible train targets. Apply these frozen train statistics to both
  splits. The candidate's position loss is per-video mean SmoothL1 over
  visible objects and three coordinates; the fixed loss is
  `Decision CE + 1.0 * normalized-position SmoothL1`.
- Optimizer: AdamW, seed 17, learning rate `1e-3`, weight decay `1e-4`, batch
  512, max 1,000 epochs, patience 1,000. No scheduler. Fresh initialization;
  no resume. The entire budget runs even if the best checkpoint occurs early.
- Selection: validation Decision NLL with `min_delta=1e-5`; preserve best and
  final states separately. Do not select on position quality or the ensemble.
- Report Decision Accuracy, macro recall over validation-present classes,
  NLL, Brier, ECE-15, per-class support/recall; auxiliary position SmoothL1,
  XYZ MAE, visible-slot count and per-axis error; train/validation curves;
  first-eight-batch shared-gradient cosine; paired video bootstrap; wall time,
  peak CUDA allocation, total parameters and artifact hashes.
- This validation has already been used to select the Decision-only baseline
  and is therefore selection-exposed development evidence, not blind
  confirmation. No sealed audit is run.

## Interpretation rule

Adopt no new architecture from the validation point estimate alone. A useful
auxiliary-task signal requires improvement in the primary Decision metrics
without a material calibration regression, and uncertainty must be stated.
The current task is synthetic video object counting and does not close any
audio, text, image, synchronized multimodal, product, or 95% quality gate.

## Execution status

The fixed seed-17 experiment completed 1,000 epochs. The selected epoch-128
checkpoint improved validation NLL modestly over the same-data count-only
baseline, but paired accuracy uncertainty included zero and the final
checkpoint overfit severely. See
[`R2_CATER_POSITION_AUXILIARY_RESULTS_20261209.md`](R2_CATER_POSITION_AUXILIARY_RESULTS_20261209.md)
and the corresponding machine-readable manifest. This is insufficient to
adopt the auxiliary head or claim branch specialization.
