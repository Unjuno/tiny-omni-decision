# CATER count-change target support screen — 2026-12-09

## Question and pre-fit rule

The frame-24 count readout did not justify adding a generic auxiliary loss.
Before fitting a second output head, this TRAIN-only screen asked whether
exact CATER masks support a different future-state Decision target: from a
visible-object count at frame 17, choose whether the count decreases, stays
unchanged, or increases by a fixed later frame. The target is derived only
from foreground segmentation channels 1–10; background channel 0 is excluded.

The same three already-exposed, pre-fit support shards (0, 50, 99) were used,
not validation or test: 1,197 videos total. All three shards were downloaded
by immutable GCS generation and passed size, MD5, zlib, and record CRC checks.
Their videos were already forced into the prior experiment's training split.
This is support-only training data, not a validation result. The prior full
TRAIN identity scan found all 39,364 exact video hashes unique, so each sample
video is a separate exact-asset group; the selected sample is still small and
does not prove physical scene independence.

## Result

Adjacent frame-to-frame count changes were dominated by no change at every
position. A fixed-origin horizon screen was added after that finding, using
predeclared endpoints 18, 19, 21, and 24 from frame 17. Longer horizons raised
the number of changed-count videos, but the target remained heavily skewed:

| Target frame from origin 17 | Decrease groups | Unchanged groups | Increase groups | Increase share |
|---:|---:|---:|---:|---:|
| 18 (1 frame) | 27 (2.3%) | 1,148 (95.9%) | 22 (1.8%) | 1.8% |
| 19 (2 frames) | 44 (3.7%) | 1,118 (93.4%) | 35 (2.9%) | 2.9% |
| 21 (4 frames) | 58 (4.8%) | 1,089 (91.0%) | 50 (4.2%) | 4.2% |
| 24 (7 frames) | 122 (10.2%) | 1,022 (85.4%) | 53 (4.4%) | 4.4% |

The seven individual adjacent transitions between frames 17 and 24 had
unchanged shares from 94.7% to 96.5%. A seven-transition expansion would
produce 8,379 rows from only 1,197 videos; those rows are correlated and must
not be counted as independent samples. The maximum fixed-origin minority
class support was only 53 increase videos in this pre-fit sample.

## Decision and next data objective

Do not fit count-change direction as a primary Decision target on this
evidence. The screen does not reject CATER or prove the full 31,752-video train
split lacks sufficient rare-class examples; it shows this candidate target is
too imbalanced to advance without a full, grouped support count. Do not balance
it by duplicating videos or changing the test distribution.

A more grounded multi-output candidate remains future position prediction:
the full mask/position audit verified that all 9,584,229 visible foreground
mask/frame slots have finite aligned XYZ after mapping foreground mask channel
`m` to position row `m-1`. That target would use a masked SmoothL1 regression
loss alongside the count Decision cross-entropy. It is a candidate, not yet an
admitted training experiment. Before fitting, extract targets into a new
read-only cache, check train/validation ID-order hashes against the pinned
DINOv2 features, audit coordinate ranges and visibility support, then compare
Decision-only with Decision-plus-position on the same video groups. Choose by
Decision validation NLL, and keep position metrics as an auxiliary diagnostic.
This tests whether a real aligned state target helps the primary task; it does
not test multimodal fusion or closed-loop feedback.

## Reproducibility and limits

- Pinned source: `google-deepmind/multi_object_datasets@a32c3bcbb4c75cb7243894d45fb6f226cd906f65`.
- Inventory SHA-256: `c896696ea24b9a679814b96b36df757789e1794cc4a268aede4d0ad09544673c`.
- Shards: 0, 50, 99; 267,177,054 compressed bytes streamed; no raw media persisted.
- External result: `C:\CodexArtifacts\pretrained-reuse-r2-local\cater-count-change-support-20261209-attempt-02\support.json`.
- Result SHA-256: `ae73b7bcfd8457006c0a73ffda3189cfb0ffcfc636e52ba5c433832dd99a5777`.
- Run code SHA-256 recorded in receipt: `7c60b27a269309b625b4187277fc0f88d694ff0530fce5dd97517d556d806990`.
- The receipt's `id` field says `attempt-01` despite being written to the `attempt-02` directory; preserve that raw file and identify this run by its path and hash. No result values were altered.
- GPU, fit, validation, official TEST and sealed audit: not used.
- This three-shard screen cannot substitute for an all-training split support audit or an untouched final evaluation.

## Follow-up: position auxiliary experiment

The full-TRAIN position target extraction and fixed seed-17 shared-LSTM
experiment were subsequently completed. The position cache passed exact
reference-shard hash, ID-order, frame-24 count-label, finite-coordinate, and
train/validation video-disjointness gates. The selected multitask checkpoint
improved development-validation NLL modestly, while accuracy uncertainty
included zero and the final checkpoint overfit severely. This does not admit
the head as an improvement; see
[`R2_CATER_POSITION_AUXILIARY_RESULTS_20261209.md`](R2_CATER_POSITION_AUXILIARY_RESULTS_20261209.md)
for the fixed comparison, data support, curves, and limitations.
