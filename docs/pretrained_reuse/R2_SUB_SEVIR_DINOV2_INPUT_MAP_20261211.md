# Sub-SEVIR fixed DINOv2 input mapping — 2026-12-11

## Frozen map

Before reading validation features, a deterministic sample of 512 publisher
TRAIN events (one frame per event, seed 17) was used to estimate channelwise
0.5th and 99.5th percentiles. Each channel is clipped to those bounds and
scaled to `[0,1]`. This calibration never read labels, validation, or audit
values. It keeps outliers from dominating the three-channel DINO input while
using train-only statistics.

The three preregistered views are:

- Satellite: RGB = `[vis, ir069, ir107]`
- Radar: RGB = `[vil, vil, vil]`
- Combined: RGB = `[vil, vis, mean(ir069, ir107)]`

All views use the pinned DINOv2-S image processor: bicubic resize to shortest
edge 256, center crop 224, and ImageNet mean/std normalization. The binary
linear readout has 770 parameters; together with the frozen encoder the model
has 22,057,346 parameters. No trainable channel-mixing layer is included.

## Measured calibration

The source arrays were ordered `ir069, ir107, vil, vis`. In the 512 TRAIN
frames, sample means/stds and clipping bounds were:

| Channel | Mean | Std | Lower p0.5 | Upper p99.5 |
| --- | ---: | ---: | ---: | ---: |
| ir069 | -0.0234 | 1.0268 | -2.6803 | 1.8441 |
| ir107 | 0.0003 | 1.0293 | -2.0315 | 1.8146 |
| vil | 0.0156 | 1.0480 | -0.2064 | 5.3690 |
| vis | 0.0602 | 1.0466 | -0.6981 | 3.4959 |

The sample included 512 distinct source events, SHA-256 of ordered sampled IDs
`f873fd95ede1d77694d281ece7532422bdcfd91310c0b40e351737177ffc7a72`.
Exact values and the calibration receipt SHA-256
`c1f856569a7f707a6fb1f5751470e16bdf66247d435a34757c46fd4b24b8308c` are in
`C:\CodexArtifacts\pretrained-reuse-r2-local\sevir-dinov2-path-a-20261211-attempt-01\input-map.json`.

This is a fixed preprocessing condition, not model evidence. The semantic
ordering is a hand-designed false-color map; it must be evaluated against the
satellite-only and radar-only controls, and its transfer to weather fields is
uncertain. The next stage is frozen-feature extraction and a fixed linear
readout comparison, with all publisher validation frames retained.
