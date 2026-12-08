# CATER future-position auxiliary Decision experiment — 2026-12-09

## Question and scope

Does adding a separate future-state output and loss to a shared temporal
representation improve the primary Decision task? This tests one narrow
instance of the proposed multi-output structure: frozen visual features for
frames 17–23 feed a shared LSTM; one head predicts the frame-24 visible-object
count with cross-entropy and a second predicts the frame-24 XYZ locations with
masked SmoothL1. It is a synthetic video counting task, not a test of general
multimodal cognition, generation, feedback, sensor fusion, or product quality.

## Data quality and admission

The target cache was derived from the exact CATER TRAIN source and exact pinned
shard inventory used for the existing DINOv2-S feature cache:

- Source: `google-deepmind/multi_object_datasets@a32c3bcbb4c75cb7243894d45fb6f226cd906f65`.
- Inventory SHA-256: `c896696ea24b9a679814b96b36df757789e1794cc4a268aede4d0ad09544673c`.
- All 100 immutable shard generations matched the reference cache's compressed
  byte counts, MD5, SHA-256 and record counts. The reference extraction had
  verified TFRecord CRC32C for every exact shard; the target reread inherited
  that evidence only after the full compressed-byte identity check. CRC32C was
  not redundantly recomputed.
- 39,364 source videos had 39,364 unique exact video hashes. Train has 31,752
  and validation 7,612; exact-video overlap is zero. Train and validation ID
  order and frame-24 count labels match the frozen feature cache row-for-row.
- Frame-24 foreground channels 1–10 map to position rows 0–9. The cache has
  234,866 visible train slots and 56,270 visible validation slots. All visible
  XYZ targets are finite; invisible slots are excluded from loss.
- Visible-coordinate train/validation means and ranges are similar. Overall
  visible XYZ ranges are approximately `x=[-3.034,3.000]`,
  `y=[-3.029,3.003]`, `z=[0.25,2.931]`. Position normalization uses visible
  train targets only.
- The frame-24 count label distribution remains a limitation: train support is
  `{3:1, 4:486, 5:5247, 6:5319, 7:5363, 8:5396, 9:5339, 10:4601}`;
  validation support is `{4:113, 5:1316, 6:1261, 7:1238, 8:1263, 9:1308,
  10:1113}`. Options 0–2 have no training examples; option 3 has one training
  example and none in validation. The fixed 11-option output was preserved.
- Raw media was streamed but not persisted. The official TEST payload and
  sealed audit were not accessed. Validation is development data already used
  for checkpoint selection, so all validation comparisons are selection-
  exposed.

One extraction attempt (`attempt-03`) streamed and verified all shards but
aborted before writing arrays because it compared LF-generated ID bytes with
the reference cache's Windows CRLF bytes. This was a newline-encoding mismatch,
not a different ID order. The failure receipt is retained. A unit-tested fix
compares ordered ID rows independently of line endings, then preserves the
reference cache's exact ID bytes. The successful target cache is `attempt-04`.
The failed receipt SHA-256 is
`ec4fce35254b78b03607b413784d15e1548248083bbfcd5376b506510a031e21`; the
successful extractor source SHA-256 is
`fc17e0195bad422ed030c84e4ae17de747679816995dd66dcd0a6a1e853bac0e`.

## Fixed experiment

- Source commit before the run: `3ad29fe960b3106f0147e9478db619b8ad27dc06`;
  source-code SHA-256 at run: `761632c84267ef4deb1699e71e3ad2087895a29c07723d04f588f4f5930c12f5`.
- Seed 17; fresh readout initialization; no checkpoint warm start and no
  optimizer resume. A test confirms the candidate's initial Decision LSTM and
  count-head tensors exactly match a seed-17 count-only initialization before
  adding the XYZ head.
- Encoder: frozen `facebook/dinov2-small@ed25f3a31f01632728cabb09d1542f84ab7b0056`,
  checkpoint SHA-256 `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1`.
- Input: same feature rows and IDs as the comparator; only frames 17–23 are
  passed to the LSTM. Frame 24 is a supervised target, never a Decision input.
- Objective: `Decision CE + 1.0 * visible-slot mean normalized XYZ SmoothL1`.
  AdamW, learning rate `1e-3`, weight decay `1e-4`, batch 512, 1,000 epochs,
  no scheduler or early stopping. Best is selected by validation Decision NLL
  with `min_delta=1e-5`; best and final checkpoints are separate.
- Candidate has 268,457 trainable parameters, including a 3,870-parameter
  position head. Frozen DINOv2 plus readout totals 22,325,033 parameters.
  Baseline has 264,587 trainable readout parameters.
- Run time was 358.5 s wall (355.4 s fit) on the local RTX 3080 Laptop GPU;
  peak PyTorch CUDA allocation was 136,858,624 bytes. No paid compute was used.
- Each epoch processes each of 31,752 train videos exactly once: 63 optimizer
  updates per epoch, 63,000 total updates and 31,752,000 example exposures in
  the run. The selected epoch-128 checkpoint had processed 4,064,256 examples
  over 8,064 updates. These selected-checkpoint and whole-run counts are
  distinct.
- The baseline is the read-only seed-17 count-only LSTM best checkpoint from
  attempt-02, selected at epoch 128 on the same validation IDs. Its SHA-256 is
  `4badeb1194922cd3fae22e25a0d8b3b1aaa2e65a6bec22a474622deb86ca16a4`.

## Primary validation comparison

| Model/checkpoint | Epoch | Accuracy | Macro recall (classes 4–10) | NLL | Brier | ECE-15 | Mean confidence |
|---|---:|---:|---:|---:|---:|---:|---:|
| Count-only baseline, selected | 128 | 67.88% | 64.74% | 0.75485 | 0.43756 | 0.04138 | 0.72018 |
| Count + XYZ, selected | 128 | 68.51% | 65.56% | 0.74607 | 0.43213 | 0.03850 | 0.71788 |
| Count + XYZ, final | 1,000 | 62.83% | 60.45% | 1.83860 | 0.62770 | 0.26965 | 0.89743 |

Paired bootstrap by exact validation video hash (10,000 replicates, seed
17,001) for selected candidate minus baseline:

- Accuracy: `+0.00631` (95% percentile interval `[-0.00013, +0.01274]`); the
  interval includes zero.
- NLL: `-0.00878` (95% percentile interval `[-0.01466, -0.00292]`); the
  interval favors the candidate.

This is a modest validation signal, not a clean independent confirmation:
there is one seed, the same validation data selected both checkpoints, and
the candidate's accuracy interval includes zero. The selected result does not
justify adopting the extra head yet.

### Per-class recall

| Count option | Validation support | Baseline | Count + XYZ |
|---:|---:|---:|---:|
| 4 | 113 | 43.36% | 46.02% |
| 5 | 1,316 | 87.31% | 88.53% |
| 6 | 1,261 | 68.36% | 71.37% |
| 7 | 1,238 | 63.73% | 64.30% |
| 8 | 1,263 | 57.64% | 57.64% |
| 9 | 1,308 | 57.49% | 58.94% |
| 10 | 1,113 | 75.29% | 72.15% |

The candidate loses 3.08 points on option 10 while improving several other
classes. That trade-off matters; average gains do not erase it.

### Position output and shared gradients

At the selected checkpoint, validation position metrics over 56,270 visible
slots were normalized SmoothL1 `0.36848` and raw XYZ MAE `1.15016` (axis MAE:
`[1.55233, 1.55851, 0.33965]`). The x/y errors remain large. The first eight
training-batch cosine similarities between Decision and position gradients on
the shared LSTM were `[0.0841, 0.0310, 0.0947, 0.1292, 0.1677, 0.1718,
0.2625, 0.3102]` (mean `0.1564`). These local positive values show no initial
opposing direction in those batches; they do not prove useful specialization,
global compatibility, or generalization.

## Learning curve and overfitting

| Epoch | Train CE | Train accuracy | Validation accuracy | Validation NLL | Brier | ECE-15 | XYZ val SmoothL1 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.89869 | 21.33% | 28.38% | 1.64036 | 0.77555 | 0.03143 | 0.40745 |
| 25 | 0.87196 | 62.33% | 63.07% | 0.85719 | 0.49157 | 0.01507 | 0.39364 |
| 64 | 0.76067 | 66.95% | 65.96% | 0.79103 | 0.45767 | 0.01009 | 0.38006 |
| 128 | 0.65868 | 71.66% | 68.51% | 0.74607 | 0.43213 | 0.03850 | 0.36848 |
| 256 | 0.36403 | 85.74% | 49.58% | 1.88867 | 0.77740 | 0.32808 | 0.36967 |
| 512 | 0.14415 | 94.84% | 60.84% | 2.49205 | 0.69086 | 0.31277 | 0.36758 |
| 750 | 0.00288 | 100.00% | 61.28% | 3.19410 | 0.70240 | 0.33360 | 0.36276 |
| 1,000 | 0.27454 | 89.16% | 62.83% | 1.83860 | 0.62770 | 0.26965 | 0.36122 |

The position loss continued to improve slightly while Decision validation
quality deteriorated. At epoch 750 the count model fit the training examples
perfectly but generalized poorly. Best-checkpoint reload produced bit-identical
validation Decision logits and XYZ predictions; the final weights did not
overwrite the best.

## Data and architecture conclusion

For this one synthetic task, the separate state-prediction loss may modestly
help validation NLL, but the evidence does not establish a reliable Decision
accuracy gain or functional branch specialization. The auxiliary target is
well aligned and non-degenerate, yet x/y localization remains weak and option
10 recall declines. The long run shows strong Decision overfitting. This argues
for better task/data coverage and target design before adding more branches,
increasing model capacity, or trying xLSTM/attention variants.

The current source is still inadequate for the broader objective: options
0–3 are unsupported, source data are synthetic, and this experiment contains
only video. It does not reach or estimate 95–98% across modalities and does
not close any product-quality gate. Next work should prioritize an admitted,
well-supported task distribution and independent source-grouped evaluation;
any future multi-output claim must compare against same-data single-output
controls and retain per-task evidence.

## Artifacts and reproducibility

Target cache:
`C:\CodexArtifacts\pretrained-reuse-r2-local\cater-count-dinov2-position-targets-20261209-attempt-04`.
Its metadata SHA-256 is
`6e64329f60ee36af707f2ad772c3d80820690575845f11265df064a9b180211c`.
The failed attempt-03 receipt is retained separately; no arrays were written
from it.

Training output:
`C:\CodexArtifacts\pretrained-reuse-r2-local\cater-count-position-aux-dinov2-small-20261209-attempt-01`.
Key hashes:

- training results: `c9bb22209586ff14646edf3a4f3a23dbef88233eb6c0139c5db76d91ff9af203`
- effective config: `b1ed99a5d85eb8f57e36447df0c9af51111a70ebe63273b64d5221754d11cba2`
- best checkpoint: `723d6762813682828304a47388676d25152cd821fdb26fc3712ea48507b59ca8`
- final checkpoint: `1b4221a9c55cdd716fb784bdb3535b67ce55a9a23f4278e5918493c3fb9dbf29`
- training history: `bda54c54e11fc9652bfb7196284a58783acc3fa8b3e10b309417f487f4f0c8a4`
- per-video validation predictions: `6e3a3e68ffd87f4de5825328b59aaf7548010158e16dd2ad9ddd7def7a8f8090`

All run outputs are external to Git. No legacy feature cache or baseline
checkpoint was changed. No official test, sealed audit, cloud compute, or
extra seed was used.
