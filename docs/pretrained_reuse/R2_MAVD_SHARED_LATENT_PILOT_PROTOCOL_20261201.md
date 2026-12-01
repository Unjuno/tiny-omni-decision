# MAVD shared-latent Decision pilot protocol — 2026-12-01

## Scope and data gate

This is a narrow audio/video class-presence experiment, not a general Omni
benchmark. The task corpus has 540 ten-second clips, 2,160 yes/no candidate
decisions, and four physical recording sites. Class positives are car 350,
bus 96, motorbike 60, truck 18. Site-held-out evaluation is the only planned
outer split. The Urbansas labels cover an unknown amount of MAVD's original
test sources; all results are development CV and not blind or sealed.

The temporal annotation audit found 520/524 same-clip class co-presence pairs
with at least one visible-frame timestamp inside an audio label interval.
There are 126 audio intervals flagged as non-identifiable individual sources
among 663 vehicle-class audio intervals. The task therefore does not require
or claim matching the same physical vehicle across modalities. Four
co-presence pairs have no sampled frame inside the audio interval; the sparse
video annotations cannot establish that no object was visible between frames.

Only MAVD media and MAVD rows of the licensed Urbansas annotations are used.
The annotation source describes frame timestamps, audio intervals, and the
non-identifiable-sound flag; MAVD media is stated as CC BY 4.0 in the pinned
[Urbansas record](https://zenodo.org/records/6658386), with the original
[MAVD record](https://zenodo.org/records/4741232) also labeled CC BY 4.0.
The official MAVD test annotation archive is not opened. The already-exposed
Urbansas labels mean this is not a blind evaluation regardless.

## Fixed encoder and feature recipe

- Audio: AST AudioSet pinned at
  `f826b80d28226b62986cc218e5cec390b1096902`; 86,594,063 frozen parameters,
  checkpoint SHA-256
  `ae0c1e2ad4e1381d851fa9bf298ba13ebc9c5a914cdee2dbe427a6583869924d`.
- Video: DINOv2-small pinned at
  `ed25f3a31f01632728cabb09d1542f84ab7b0056`; 22,056,576 frozen parameters,
  checkpoint SHA-256
  `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1`.
- Both towers remain frozen; the 10 temporal steps are aligned at the centers
  of one-second bins. AST's 12 by 101 patch grid is mean-pooled over frequency
  and partitioned into ten temporal bins. DINOv2's CLS token is extracted at
  the nearest frame to each fixed time center.
- The candidate class is represented by a four-entry embedding. This narrowly
  encodes the supplied class option for this task; it is not a general text
  encoder. The yes/no output remains an option probability.
- Total frozen encoder count is 108,650,639. Their audited float32 weights
  total about 435 MB, above the provisional 200 MB product-package target.

## Fixed model and comparisons

For each of four leave-one-physical-site-out folds, train 100 epochs with seed
17 (fold/model-specific deterministic seed offsets), batch size 128, AdamW
learning rate `1e-3`, weight decay `1e-3`; no early stopping or held-out
checkpoint selection. Normalization statistics are computed from train-site
clips only. BCE is unweighted; class imbalance is reported through
per-candidate positive recall and balanced Accuracy rather than hidden by
sample-weighted Accuracy. The selected checkpoint is the fixed final epoch.

The small Decision readout uses AST and DINOv2 feature sequences. Its shared
latent path has bidirectional cross-attention between audio and video tokens,
followed by a GRU. Each of the three output heads is conditioned on this shared
state, so decision, audio, and video losses all reach the shared parameters.
For the auxiliary-loss variant, record pairwise gradient cosine and gradient
norms on the first fixed training minibatch; this is diagnostic only and does
not choose or reweight a candidate. Compare four fixed readouts:

1. Audio-only sequence readout for the audio/video conjunction label.
2. Video-only sequence readout for the same conjunction label.
3. Shared cross-attention/GRU readout trained only on conjunction BCE.
4. The same shared readout with conjunction BCE plus `0.5 * audio BCE` and
   `0.5 * video BCE` auxiliary heads.

Both auxiliary heads predict their corresponding annotation-derived
class-presence labels. For each joint model, also reassign held-out audio
features or held-out video features across clips while retaining the candidate
and target; these are sensitivity controls, not alternate test sets.

Record per-candidate and per-site Accuracy, balanced Accuracy, positive
recall, NLL, Brier, and top-label ECE; include macro candidate Accuracy/NLL,
all held-out predictions, training loss histories, readout parameter counts,
train metrics and train/validation macro gaps, runtime, feature/checkpoint
hashes, and per-example modality-shuffle predictions. Do not select a model
based on these four site folds or claim 95–98% general accuracy.

## Implementation state

`extract_mavd_av_frozen_features.py` and
`fit_mavd_av_shared_latent.py` are implemented and have synthetic/unit smoke
coverage. The six pinned media archives and 540 ten-second clip windows were
verified, then frozen features were extracted with the pinned AST/DINOv2
checkpoints. The real four-site, 100-epoch readout comparison also completed;
both auxiliary branch outputs and the conjunction output are reported.

The publisher media ZIPs contain `.flac` / `.avi` parent recordings, while the
annotation IDs identify ten-second clips by a numeric split suffix. The first
extractor draft assumed per-clip `.wav` / `.mp4` members; it was corrected
before fitting to use the split index as a ten-second offset and decode each
parent recording once. All requested offsets fit the verified source media.
See [the full results and limits](R2_MAVD_SHARED_LATENT_PILOT_RESULTS_20261201.md)
and the [result manifest](../../manifests/pretrained_reuse/mavd-av-shared-latent-pilot-results-20261201.json).
