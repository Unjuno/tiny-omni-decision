# AVPS-360 fixed-sector Path A probe

## Result

This is a development-only, six-room grouped cross-validation probe using the
already-observed AVPS-360 / STARSS23 source TRAIN recordings. It is not a blind
evaluation, a general audio-visual benchmark result, or a product-quality
claim. No validation or sealed-audit labels were opened. The earlier full
development-JSON schema exploration is disclosed in the R1 preflight and means
these source records must not be described as blind.

The task is deliberately narrow: given a five-second audio/video window and a
sound-class query, return probabilities over eight fixed azimuth sectors. The
soft target is the distribution of visible active-person mask area-centroid
sectors over the annotated 1 Hz frames. The sector options and order were fixed
independently of labels. Mask absence is not treated as a negative. This
measures source-to-region agreement for visible sound-producing people, not
generic multimodal reasoning.

## Data and frozen inputs

- 2,606 window/class Decisions from 49 source-TRAIN recordings, 49 media assets,
  1,679 unique five-second windows, and six recording-room groups.
- Class counts: female speech 1,122; male speech 1,121; laughter 250;
  footsteps 104; clapping 9. The rare classes are not sufficient for stable
  standalone claims.
- The source corpus contains 1,955 eligible train windows. The builder reports
  55 active class-track frames outside the complete five-second feature
  inventory and 14 active frames without a visible mask among mapped examples;
  neither case was converted into a negative label.
- Split: leave one recording-room group out, keeping every recording from that
  room together. All preprocessing statistics are fit on each fold's training
  rows only.
- VideoPrism spatial-sector cache: `[2720, 8, 768]`, frozen encoder
  114,365,184 parameters, features SHA-256
  `257a11a297aa79f2c509b2ca7cda67e4583545da454dc88fdfa6ab4930c46748`.
- DyMN FOA cache: `[2720, 4, 384]`, frozen encoder 1,961,239 parameters,
  features SHA-256
  `0d6aee00ded4db333f0e38b1d7cbee28cc70171683a4f487563cd102a17f9729`.
- Combined frozen encoders: 116,326,423 parameters. No encoder or projector
  parameters were trained.

Corpus receipt SHA-256:
`15e85da40f95c8f5ad40c5dbd588b844b85c1ecf94b291055c4ac4988c96b1cc`.
Examples JSONL SHA-256:
`1f6d0dfc6288066d42106a933e57fd0bacef3145fce4b86b932f6531605b69b1`.

## Method

Three fixed, linear, class-conditioned heads were fit on the frozen features:
audio-only (61,480 parameters), video-only (3,880), and late additive audio +
video fusion (65,320). Each used seed 17, full-batch Adam, learning rate 0.01,
weight decay 0.0001, and exactly 100 epochs. There was no checkpoint selection,
calibration, hyperparameter search, or modality shuffling. The fused model has
116,391,743 parameters including frozen encoders. Evaluation and fitting ran
on CPU; elapsed time was 149.7 seconds. No GPU or cloud compute was used.

## Out-of-fold results

“Expected sector occupancy” is the mean target probability assigned to the
predicted top-probability sector, which supports the soft mask-derived target.
Top-1 mode accuracy is also included for the modal sector. NLL, Brier, and ECE
are computed against the full soft target distribution.

| Arm | Top-1 mode accuracy | Expected sector occupancy | Soft-target NLL | Soft-target Brier | 10-bin ECE |
|---|---:|---:|---:|---:|---:|
| Audio only | 0.1543 | 0.1495 | 6.2130 | 1.2979 | 0.6330 |
| Video only | **0.3926** | **0.3839** | **2.6571** | **0.8581** | **0.3522** |
| Audio + video | 0.3035 | 0.2954 | 7.0808 | 1.1178 | 0.5648 |

Video-only was better than the additive fusion on all five listed metrics.
Fusion was better than audio-only on top-1 mode accuracy, expected occupancy,
and Brier, but worse on NLL and ECE. Therefore this run does not support the
claim that simple late addition yields useful cross-modal complementarity.

## Same-weight paired-input shuffle controls

The fusion arm's already-fit weights were kept fixed. In each held-out room,
audio features or video features were independently permuted *within the
sound-class query*; targets, query class, room, and the other modality stayed
fixed. Seeds were `17000 + fold_index` for audio and `18000 + fold_index` for
video. No refitting or checkpoint selection was done. This directly tests
whether that fixed fused readout uses the paired feature stream; it does not
measure the value of a different fusion architecture.

| Fixed fusion input | Expected occupancy | NLL | Brier | 10-bin ECE |
|---|---:|---:|---:|---:|
| Correctly paired | 0.2954 | 7.0808 | 1.1178 | 0.5648 |
| Audio shuffled within class | 0.2963 | 6.9844 | 1.1184 | 0.5666 |
| Video shuffled within class | 0.2374 | 8.9670 | 1.2461 | 0.6259 |

A 5,000-replicate paired bootstrap over six room groups (seed 1700) gives
correct-pair minus audio-shuffled expected-occupancy delta `-0.0009`, 95%
percentile interval `[-0.0183, +0.0161]`; its NLL delta is `+0.0965`, interval
`[-0.1324, +0.2503]`. Both intervals include zero. For video, the expected-
occupancy delta is `+0.0580`, interval `[+0.0165, +0.1042]`; NLL delta is
`-1.8862`, interval `[-2.1858, -1.5101]`. Thus this fitted model relies on the
visual feature, while audio contributes no detectable paired information on
this task/split. This is not evidence that audio is universally unhelpful; it
shows this target/data construction does not establish a need for both inputs.

The room-cluster paired bootstrap (5,000 resamples of six rooms) estimated
expected-occupancy deltas of +0.1486 for fusion versus audio-only (percentile
95% interval +0.0896 to +0.2276), and -0.0891 for fusion versus video-only
(interval -0.1380 to -0.0403). With only six room clusters these intervals are
diagnostic and fragile; they are not population-level confidence intervals.

Per-class expected occupancy / NLL:

| Class (n) | Audio only | Video only | Audio + video |
|---|---:|---:|---:|
| Female speech (1,122) | 0.1002 / 6.531 | 0.3086 / 3.189 | 0.2218 / 7.115 |
| Male speech (1,121) | 0.1944 / 5.350 | 0.4476 / 2.254 | 0.3645 / 6.837 |
| Clapping (9) | 0.0556 / 14.431 | 0.3889 / 6.225 | 0.1667 / 14.953 |
| Laughter (250) | 0.1818 / 7.024 | 0.3998 / 2.290 | 0.3102 / 7.660 |
| Footsteps (104) | 0.1288 / 9.431 | 0.4698 / 1.835 | 0.3213 / 7.265 |

Per-room expected occupancy / NLL shows substantial variation:

| Held-out room (n) | Audio only | Video only | Audio + video |
|---|---:|---:|---:|
| sony:room22 (390) | 0.166 / 6.220 | 0.613 / 1.517 | 0.462 / 4.311 |
| tau:room12 (617) | 0.143 / 6.347 | 0.300 / 3.376 | 0.262 / 10.278 |
| tau:room13 (684) | 0.130 / 6.685 | 0.313 / 3.240 | 0.189 / 6.065 |
| tau:room4 (141) | 0.215 / 4.723 | 0.506 / 1.425 | 0.338 / 10.888 |
| tau:room6 (415) | 0.148 / 6.214 | 0.260 / 2.976 | 0.264 / 6.694 |
| tau:room7 (359) | 0.156 / 5.660 | 0.509 / 1.665 | 0.395 / 5.481 |

## Learning behavior and interpretation

Across the six folds, mean train NLL fell from epoch 1 to epoch 100 from 2.007
to 0.156 (audio), 2.331 to 0.383 (video), and 2.259 to 0.149 (fusion).
Mean held-out-room NLL changed from 3.656 to 5.975 (audio), 2.721 to 2.366
(video), and 4.172 to 7.286 (fusion). Audio-only and fusion worsened in all six
folds from the recorded epoch-1 point; video-only improved in four of six.
This indicates strong room/domain shift and overfitting in audio and fusion.
The video head also varies substantially by held-out room. Do not interpret
rolling train metrics as a generalization gap independent of this grouped
split.

The data is currently the primary limitation: six rooms, sparse clapping,
strong source/room dependence, some target frames outside the feature windows,
and masks only for visible sound-producing people. Adding more examples from
the same rooms is less informative than acquiring rights-cleared, group-
independent rooms and reliable visible-source localization targets. Before any
cross-attention or multi-output architecture experiment, first verify a
group-independent data expansion and a task-specific baseline on it. This run
does not establish a need for modality-specific output losses, an ensemble, or
cross-attention; the simple fused head regressed against video-only.

## Reproducibility and limits

- Source commit: `14b6e18e4f60827eceb4f53dd47e9397c0af5177`.
- Corpus command: `python scripts/build_avps360_sector_decision_corpus.py
  --output-dir C:\CodexArtifacts\pretrained-reuse-r2\avps360-sector-decision-corpus-v1-attempt-03`.
- Evaluation command: `python scripts/evaluate_avps360_sector_path_a.py
  --corpus-dir C:\CodexArtifacts\pretrained-reuse-r2\avps360-sector-decision-corpus-v1-attempt-03
  --output-dir C:\CodexArtifacts\pretrained-reuse-r2\avps360-sector-path-a-v1-attempt-01`.
- Result JSON SHA-256:
  `0eb33944012e71715adadbd3b095cb739b58d2479cce1026a1223d9cbdc92a0a`.
- OOF predictions JSONL SHA-256:
  `be562c2130289cbaeb75c175d504039ab64b8a1e70d32e71a6c04b92b13bbcb9`.
- The added same-weight shuffle-control rerun is saved separately at
  `C:\CodexArtifacts\pretrained-reuse-r2\avps360-sector-path-a-v1-attempt-03`.
  Its result JSON SHA-256 is
  `ce82d932062f245f001b082b3f71e81971ef0d0006229acc726a0b156a25e84f` and its
  OOF predictions SHA-256 is
  `d432e00ceb1ae8f4393761084cabb8807f50f886ebffd4272be3fdb147f6fb56`.
  It used the same frozen corpus and training conditions, with the added
  same-weight paired-shuffle controls. CPU runtime was 159.8 seconds.
- The output directory and all predictions remain in the external artifact
  store; no media, model weights, or large feature arrays are added to Git.
- The separate AVPS evaluation annotation file remained unopened, and no sealed
  audit was loaded. Existing R1/R2 worktrees, datasets, runs, and checkpoints
  were not modified.

This completes the measured Path A implementation and evaluation gate only.
The larger pretrained representation reuse objective, shared Lens decision,
multi-modal product quality, rights and data coverage gates, and any later
architecture comparisons remain open.
