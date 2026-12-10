# DINOv2-S checkpoint audit — 2026-12-11

## Result

`PASS_PINNED_CPU_CHECKPOINT_FORWARD`; this clears a frozen image-feature
encoder candidate for a task-specific Path A experiment. It is not evidence of
sub-SEVIR task accuracy or multimodal benefit.

## Checkpoint and rights

- Model: `facebook/dinov2-small`
- Immutable revision: `ed25f3a31f01632728cabb09d1542f84ab7b0056`
- Weights: 88,249,960 bytes; SHA-256
  `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1`
- Local snapshot metadata binds the same revision, weight size and LFS hash;
  marker SHA-256 is
  `697aca0fad1dc794b13170a0e0c6628b0cfe53af9b4435fecc7833131abb3a91`.
- The pinned snapshot README and the upstream DINOv2 repository state
  Apache-2.0 for code and model weights:
  [pinned Hugging Face model](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056),
  [upstream DINOv2 README](https://github.com/facebookresearch/dinov2).
- Parameter count: 22,056,576; hidden size 384; 12 transformer layers;
  patch size 14; three input channels. Frozen encoder plus a binary linear
  readout would have 22,057,346 parameters before any separate preprocessing.

The checkpoint already existed at
`C:\CodexArtifacts\pretrained-reuse-r2\perception-av-event-dino-runtime-01`.
It was only read; no existing artifact was modified. The separate audit
receipt is `C:\CodexArtifacts\pretrained-reuse-r2-local\dinov2-small-sevir-path-a-20261211-audit.json`,
SHA-256
`b8dda37f15aba3034ab4d1d1841f60b3d53e79c371843e593009d9c5683ec9ec`.

## Runtime smoke

Loaded the local safetensors checkpoint through Transformers 5.6.2 on CPU
using PyTorch 2.6.0+cu124. A zero-valued 224×224 RGB plumbing tensor produced
finite hidden states shaped `[1,257,384]`. No task media, training, gradients,
GPU or validation features were used. This establishes artifact load/runtime
compatibility only.

## Limits before fit

The model was pretrained on natural images, not weather imagery or radar. The
four sub-SEVIR channels exceed its three-channel input. Any fixed map from
satellite/radar channels to RGB is an experiment condition and must be frozen
before fitting. Compare satellite-only, radar-only and combined inputs with
identical event-level splits and report calibration and event-clustered
uncertainty. A weak result would be evidence about this representation/task
pair, not a general ceiling for DINOv2 or pretrained world representations.
