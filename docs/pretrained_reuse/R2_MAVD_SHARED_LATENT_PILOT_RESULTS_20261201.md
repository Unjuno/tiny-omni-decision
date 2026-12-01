# MAVD frozen-feature shared-latent pilot — 2026-12-01

## Result in brief

The fixed site-held-out pilot shows that the shared audio/video readout can
beat either single-modality readout on this narrow “class appears in both
modalities” task. Joint cross-attention/GRU reached 85.79% Accuracy, 79.66%
balanced Accuracy, and 1.036 NLL; audio-only reached 82.22% / 73.87% / 1.305,
and video-only reached 68.75% / 65.49% / 1.224. The result supports testing
fusion for this task, but does not establish a general multimodal Decision
model.

Adding audio and video auxiliary losses to the same shared latent reduced
conjunction NLL from 1.036 to 0.971, while Accuracy moved from 85.79% to
85.09%, Brier from 0.138 to 0.142, and ECE-15 from 0.137 to 0.138. This is a
mixed trade-off, not a uniformly better model. The separately measured audio
and video heads achieved 81.11% and 83.94% Accuracy on their own annotation
targets; their weaker-class recalls show that these aggregate numbers hide
substantial imbalance.

The data gate remains the main limitation. The 540 ten-second clips come from
only 19 parent recordings at four physical sites. Positive conjunction counts
are car 350/540, bus 96/540, motorbike 60/540, and truck 18/540. All folds
overfit the training sites: joint conjunction training Accuracy was 100% in
each fold while pooled held-out Accuracy was 85.79%. Treat this as development
CV; overlap with the original MAVD test partition is unknown.

## Source and data-integrity correction

All six downloaded media archives matched the pinned MAVD-traffic Zenodo
record’s expected sizes and MD5 values, and the saved download manifest
contains SHA-256 values. The annotations use ten-second Urbansas clip IDs,
while the selected MAVD archives contain longer `.flac` / `.avi` parent
recordings. The first extraction implementation incorrectly expected per-clip
`.wav` / `.mp4` entries and treated each clip ID as a media file. This was
caught before fitting. The corrected extractor maps
`<location>_<recording>_<clip_split_id>` to the parent recording and uses the
split index as a ten-second offset. Actual media durations were checked against
all requested windows: 540 clips mapped to 19 parent recordings, with no
missing audio/video source and no crop extending beyond its source.

The first slow per-window decode attempt was stopped before it wrote features.
The corrected implementation reads each parent file once, sequentially decodes
it, and selects the fixed ten frames for each requested clip window. A real
100-second-offset audio/video crop smoke produced exactly 160,000 audio samples
and ten video frames. A CUDA one-clip smoke produced finite features with
shapes `[1, 10, 768]` and `[1, 10, 384]`.

Only MAVD media and MAVD rows from the CC BY 4.0 Urbansas annotation release
were used. The publisher describes the Urbansas files as ten-second clips and
defines the MAVD split-ID filename pattern and annotations relative to each
clip. [Urbansas source record](https://zenodo.org/records/6658386). The
original [MAVD-traffic record](https://zenodo.org/records/4741232) is also
pinned as CC BY 4.0. The official MAVD test annotation archive was not opened.
The public Urbansas labels include an unknown amount of original MAVD test
material, so these results are not blind or sealed.

## Fixed evaluation

- 2,160 binary candidate decisions: four candidate classes for each of 540
  clips; target is the conjunction of audio and visible-video class labels.
- Four leave-one-physical-site-out folds; each example is held out once, and
  normalization uses only training-site clips.
- Seed 17 with deterministic fold/variant seed offsets; 100 epochs, batch 128,
  AdamW at `1e-3`, weight decay `1e-3`, unweighted BCE, fixed final epoch.
- No checkpoint or model was selected from these folds. No sealed audit or
  publisher test labels were used. Each fold’s predictions, losses, metrics,
  and normalization hashes are retained in the local run output.
- The shared readout has bidirectional audio↔video cross-attention, a GRU
  shared temporal latent, and a Decision head. The multi-loss arm adds audio
  and video heads conditioned on that same shared latent; each loss is
  backpropagated through shared parameters.
- Frozen encoders: AST AudioSet `f826b80d28226b62986cc218e5cec390b1096902`
  (86,594,063 parameters, BSD-3-Clause) and DINOv2-small
  `ed25f3a31f01632728cabb09d1542f84ab7b0056` (22,056,576 parameters,
  Apache-2.0). Their combined 108,650,639 parameters are frozen. The shared
  readout has 151,619 trainable parameters; the audio-only and video-only
  readouts have 76,097 and 50,753.
- Total pre-quantization parameters for a shared encoder + readout are about
  108.8M, inside the provisional parameter-count range. The FP32 encoder
  weights alone are about 435 MB, so the 200 MB package-size target is not
  met. No quantization was run.

## Decision output metrics

Metrics pool all 2,160 held-out predictions. Each class has 540 equally sized
candidate rows, so pooled and four-class macro Accuracy/NLL are equal here.
ECE uses 15 confidence bins. The all-negative baseline is 75.74% Accuracy
because only 524/2,160 conjunction targets are positive.

| Readout / control | Accuracy | Balanced Accuracy | NLL | Brier | ECE-15 |
|---|---:|---:|---:|---:|---:|
| Audio only | 82.22% | 73.87% | 1.3049 | 0.1739 | 0.1737 |
| Video only | 68.75% | 65.49% | 1.2236 | 0.2491 | 0.2278 |
| Joint cross-attention + GRU, Decision loss | **85.79%** | **79.66%** | 1.0359 | **0.1377** | **0.1367** |
| Joint + audio/video auxiliary losses | 85.09% | 79.46% | **0.9710** | 0.1423 | 0.1378 |
| Joint Decision loss, audio reassigned across held-out clips | 79.03% | 70.59% | 1.6224 | 0.2037 | 0.2035 |
| Joint Decision loss, video reassigned across held-out clips | 84.21% | 77.77% | 1.1358 | 0.1528 | 0.1534 |
| Joint + auxiliary losses, audio reassigned | 76.99% | 68.47% | 1.5732 | 0.2208 | 0.2181 |
| Joint + auxiliary losses, video reassigned | 83.15% | 76.88% | 1.1053 | 0.1589 | 0.1547 |

Feature reassignment holds the candidate and target fixed but changes the
held-out clip’s modality feature. These are sensitivity controls, not
distribution-matched counterfactuals or causal proof. Reassigning audio had a
larger effect than reassigning video. On the unshuffled joint model, accuracy
fell 6.76 percentage points for audio reassignment and 1.58 points for video
reassignment. Fusion also exceeded audio-only by 3.57 points of Accuracy and
reduced NLL by 0.269. This suggests useful video information in this task, but
audio dominates the current readout.

### Per-candidate Decision results

| Candidate | Positive conjunctions | Joint Decision Accuracy / positive recall / NLL | Joint + auxiliary Accuracy / positive recall / NLL |
|---|---:|---:|---:|
| Car | 350/540 | 74.3% / 84.3% / 1.868 | 75.2% / 81.7% / 1.625 |
| Bus | 96/540 | 87.2% / 50.0% / 0.996 | 83.0% / 54.2% / 1.018 |
| Motorbike | 60/540 | 85.9% / 20.0% / 0.954 | 86.3% / 31.7% / 0.920 |
| Truck | 18/540 | 95.7% / 0.0% / 0.326 | 95.9% / 11.1% / 0.322 |

The apparent high truck Accuracy is mostly a negative-class effect. Neither
candidate reaches useful recall for all classes, and the 18 truck positives
are too few for a stable conclusion.

### Held-out physical sites

| Held-out site (latitude, longitude) | Decisions | Joint Decision Accuracy / NLL | Joint + auxiliary Accuracy / NLL |
|---|---:|---:|---:|
| `-34.9030472,-56.1482198` | 700 | 83.7% / 1.137 | 84.9% / 1.137 |
| `-34.9107634,-56.1655152` | 400 | 82.3% / 1.359 | 82.8% / 1.234 |
| `-34.9111738,-56.178331` | 700 | 92.0% / 0.606 | 91.1% / 0.575 |
| `-34.9121037,-56.1656882` | 360 | 81.7% / 1.316 | 76.4% / 1.125 |

The strongest held-out site does not generalize uniformly: the smallest site
fold sees a 5.3-point Accuracy drop for the multi-loss model, while NLL
improves. Four sites are too few to estimate broad site-to-site uncertainty.

## Auxiliary outputs and gradient sharing

The auxiliary outputs predict their separate annotation labels, not the
conjunction label:

| Head | Positive targets | Accuracy | Balanced Accuracy | Positive recall | NLL | Brier | ECE-15 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Audio head | 573/2,160 | 81.11% | 75.77% | 64.40% | 1.1788 | 0.1760 | 0.1679 |
| Video head | 687/2,160 | 83.94% | 83.48% | 82.24% | 0.7986 | 0.1438 | 0.1320 |

The shared-parameter gradient diagnostic used the first fixed training batch
in each fold. All three losses had nonzero shared-parameter gradient norms.
Decision/audio gradient cosine was negative in 3/4 folds, Decision/video in
2/4, and audio/video in 2/4. Cosines varied by fold, so gradient conflict is a
real risk to account for; this small diagnostic does not justify PCGrad,
reweighting, or a broader search by itself.

## Generalization and interpretation

All four folds ran to the prescribed 100 epochs. Joint Decision and joint
multi-loss training Accuracy reached 100% in every training fold; pooled
held-out accuracies were 85.79% and 85.09%. Mean fold-level train-minus-held
out macro Accuracy gaps were 15.09 and 16.22 points for those two arms. Their
mean validation-minus-training macro NLL gaps were 1.104 and 1.016. This is
clear overfitting of the small training-site corpus.

The auxiliary losses specialize the two extra heads enough to measure their
own targets, but did not consistently improve the Decision target. They
improved pooled Decision NLL while slightly lowering Accuracy and worsening
Brier/ECE. No ensemble was selected. The next useful step is to improve
independent source/site coverage and truck/motorbike positives, then test the
frozen recipe on a new, rights-clear, genuinely held-out cohort. Do not respond
by increasing model capacity or claiming the 95–98% product target.

## Runtime artifacts and environment

- Feature extraction: 547.29 seconds measured inside the extraction stage;
  peak CUDA allocated memory 845,432,832 bytes. CUDA one-clip smoke: 3.29
  seconds for the earlier crop path and 10.42 seconds for the corrected
  single-pass source decoder.
- Readout fit: 113.86 seconds on CUDA; peak VRAM was not instrumented for this
  script. No cloud or paid compute was used.
- Python 3.11.9, PyTorch 2.6.0+cu124, Transformers 5.6.2, PyAV 18.1.0,
  Pillow 10.4.0; RTX 3080 Laptop GPU, 16 GiB. Matching torchaudio 2.6.0+cu124
  was loaded from the isolated R1 runtime. The fit used CUDA with the fixed
  environment and no dependency upgrades.
- Features:
  `C:\CodexArtifacts\pretrained-reuse-r2-local\mavd-frozen-features-20261201-attempt-02\`
  archive SHA-256 `10a1ec198e02af308bf7e4673efc658fcf4ae5862a1fbd241c58bb4897520064`.
- Fit summary and all 17,280 prediction/control rows:
  `C:\CodexArtifacts\pretrained-reuse-r2-local\mavd-av-shared-latent-fit-20261201-attempt-02\`
  prediction SHA-256 `6bab6e27e37e6bb3a1c6aec83f087961b526db9934c15b48150907fade497718`.
- Small checked-in result receipt:
  [`mavd-av-shared-latent-pilot-results-20261201.json`](../../manifests/pretrained_reuse/mavd-av-shared-latent-pilot-results-20261201.json).

Commands used for the completed extraction and fit:

```powershell
$env:PYTHONPATH='C:\CodexArtifacts\pretrained-reuse-r1\python-deps'
python scripts/pretrained_reuse/extract_mavd_av_frozen_features.py `
  --examples C:\CodexArtifacts\pretrained-reuse-r2-local\mavd-av-decision-task-20261201-attempt-02\decision-examples.jsonl `
  --download-manifest C:\CodexArtifacts\pretrained-reuse-r2-local\mavd-media-20261201-attempt-01\download-manifest.json `
  --audio-archive C:\CodexArtifacts\pretrained-reuse-r2-local\mavd-media-20261201-attempt-01\audio_train.zip `
  --audio-archive C:\CodexArtifacts\pretrained-reuse-r2-local\mavd-media-20261201-attempt-01\audio_validate.zip `
  --audio-archive C:\CodexArtifacts\pretrained-reuse-r2-local\mavd-media-20261201-attempt-01\audio_test.zip `
  --video-archive C:\CodexArtifacts\pretrained-reuse-r2-local\mavd-media-20261201-attempt-01\video_train.zip `
  --video-archive C:\CodexArtifacts\pretrained-reuse-r2-local\mavd-media-20261201-attempt-01\video_validate.zip `
  --video-archive C:\CodexArtifacts\pretrained-reuse-r2-local\mavd-media-20261201-attempt-01\video_test.zip `
  --ast-dir C:\CodexArtifacts\pretrained-reuse-r1\ast-audioset `
  --dino-dir C:\CodexArtifacts\pretrained-reuse-r1\dinov2-small-audit-01\model `
  --output-dir C:\CodexArtifacts\pretrained-reuse-r2-local\mavd-frozen-features-20261201-attempt-02 `
  --device cuda --batch-size 4

python scripts/pretrained_reuse/fit_mavd_av_shared_latent.py `
  --examples C:\CodexArtifacts\pretrained-reuse-r2-local\mavd-av-decision-task-20261201-attempt-02\decision-examples.jsonl `
  --features C:\CodexArtifacts\pretrained-reuse-r2-local\mavd-frozen-features-20261201-attempt-02\frozen_features.npz `
  --output-dir C:\CodexArtifacts\pretrained-reuse-r2-local\mavd-av-shared-latent-fit-20261201-attempt-02 `
  --device cuda
```

No readout weights were retained; this was a fixed-fold diagnostic with no
selected product candidate. Full per-fold training histories, branch
predictions, validation predictions, hashes, and metrics are retained in the
local run output. The uncommitted media, features, and predictions remain
outside Git.
