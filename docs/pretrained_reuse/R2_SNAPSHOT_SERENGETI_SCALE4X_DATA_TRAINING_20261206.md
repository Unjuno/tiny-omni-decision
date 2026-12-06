# Snapshot Serengeti Path A: 4x Fit Data Result

## Decision

This is a **development-only, one-seed data-coverage experiment**, not a
product-model result. With the same frozen encoders, readout architecture,
optimizer, and approximately matched update counts, expanding the fit cohort
from 2,030 to 7,931 unique capture events improved point metrics on the same
1,990-event / 36-site internal development cohort. Site-clustered paired
bootstrap intervals support the gains for presence-only and count-only, and
for joint presence. The joint count accuracy and NLL intervals include zero,
so that smaller gain remains uncertain.

This supports increasing unique training coverage for this task. It does not
show that data volume is the only cause, validate the source labels as ground
truth, or establish performance on an untouched test set. No architecture or
encoder change is warranted from this experiment alone.

## Data and fixed conditions

The baseline is the original Path A run; the candidate uses the frozen 4x
cohort. Both use seed 17, the same 143 fit sites and 36 internal development
sites, the same eight species, the same query format, DINOv2-small and
MiniLM-L3 snapshots, three readout arms (presence-only, count-only, joint),
AdamW at `1e-3` with `1e-4` weight decay, the same batch sizes and metric code,
and the same validation selector (earliest strict minimum mean task
macro-species NLL).

| Split | Baseline | 4x fit cohort |
|---|---:|---:|
| Fit capture events | 2,030 | 7,931 |
| Fit unique image paths | 5,300 | 20,676 |
| Fit presence queries | 2,048 | 8,192 |
| Fit count queries | 992 | 3,930 |
| Fit sites | 143 | 143 |
| Development capture events | 1,990 | 1,990 |
| Development image paths | 5,106 | 5,106 |
| Development queries | 3,040 | 3,040 |
| Development sites | 36 | 36 |

The development query rows were compared one by one in order; IDs, event/site
identity, species, labels, options, and image paths are identical. Fit and
development have zero event and media-path overlap. Both cohorts use only
publisher TRAIN sites and exclude human-tagged events. The scale-up uses the
same site-stratified, deterministic sampler; it changes fit sample volume,
not the sampling policy or count-bin stratification.

The count target is included only where Dryad and LILA count bins agree. This
is cross-file consistency, not an independent gold label. The expanded cohort
still uses only eight of the source's 47 species, 7,931 of 227,538 eligible
events (3.49%), and 3,930 of 184,069 cross-file-agreed count rows (2.14%).
Count bin 1 accounts for 2,313/3,930 fit count queries (58.9%); bins 5–10
account for 337 (8.6%), and remain underrepresented against source metadata
within every selected species. The expert-label overlap for the selected fit
events is only 18 events, too small and nonrepresentative to certify label
quality. See the [fit coverage and label audits](R2_SNAPSHOT_SERENGETI_CROSS_ATTENTION_PATHA_20261206.md).

## Feature extraction and run provenance

- Source commit: `f5e76407a10c84e8e8a67effe804351d6ccfa672`.
- Cohort SHA-256: `6999f4c0c7ac13c0225d5cb8b28a7ac7db8afdcbb0792e41b4fe8dd394173724`.
- Feature manifest status: `FEATURE_EXTRACTION_COMPLETE`; 9,921 unique events
  (7,931 fit, 1,990 development), 25,782 unique media paths, and
  18,807,073,572 source-media bytes streamed.
- Every feature file was SHA-256 checked; every array was checked for shape
  `[257,384]`, `float16`, and finite values. Every receipt's event, fold,
  image-path list, and frame count matched the frozen cohort. No missing or
  duplicate event features were found. The saved arrays total 1,959,437,184
  bytes.
- DINOv2-small revision
  `facebook/dinov2-small@ed25f3a31f01632728cabb09d1542f84ab7b0056`, weight
  SHA-256 `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1`.
  Its pretraining overlap with Snapshot Serengeti is **UNKNOWN**.
- Text option encoder revision
  `sentence-transformers/paraphrase-MiniLM-L3-v2@4ca70771034acceecb2e72475f72050fcdde4ddc`,
  weight SHA-256 `cf1e4e2d420c664973037c3c73125d7a8fc69952495093ef8f50596f8943a433`.
- Hardware/runtime: local NVIDIA GeForce RTX 3080 Laptop GPU, 16 GiB; Python
  3.11.9, PyTorch 2.6.0+cu124, CUDA 12.4, Transformers 5.6.2. No cloud compute
  or paid services were used. The three-arm training took 100.62 seconds of
  summed arm time (84.26 s train steps, 11.98 s validation); largest recorded
  CUDA allocator peak was 92,208,128 bytes. This excludes the multi-hour
  frozen-feature extraction. There was no model-quality early stop: all three
  six-epoch arms completed and saved best and final checkpoints.
- Training output is outside Git at
  `D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\patha-cross-attention-scale4x-run-attempt-01\`.
  Its 23 files total 11,326,087 bytes. Each arm records its initial, selected
  best, and final checkpoint; all three report exact best-checkpoint reload.

The frozen DINOv2-small and MiniLM-L3 encoders contain 22,056,576 and
17,389,824 parameters; the shared cross-attention/readout has 231,682
trainable parameters. This subtask's resident stack is 39,678,082 parameters.
It is not the full Omni product model, and the roughly 0.93 MB readout
checkpoint is not the complete encoder package.

## Matched-update results

All entries compare validation-selected checkpoints on the identical,
already-exposed development rows. Values are macro-averaged across the eight
species; the parentheses show baseline → 4x candidate. Higher Accuracy and
lower NLL/Brier/ECE are preferable.

| Arm / task | Updates (baseline → 4x) | Best epoch (baseline → 4x) | Macro Accuracy | Macro NLL | Macro Brier | Macro ECE |
|---|---:|---:|---:|---:|---:|---:|
| Presence-only / presence | 1,536 → 1,536 | 6 → 5 | .8032 → .8223 | .4287 → .3771 | .2772 → .2417 | .0772 → .0547 |
| Count-only / count | 1,488 → 1,476 | 15 → 4 | .6182 → .6535 | 1.1352 → 1.0548 | .4948 → .4653 | .1007 → .1104 |
| Joint / presence | 1,536 → 1,536 | 13 → 6 | .7910 → .8384 | .4407 → .3549 | .2837 → .2250 | .0650 → .0584 |
| Joint / count | 1,536 → 1,536 | 13 → 6 | .6371 → .6460 | 1.1148 → 1.0775 | .4818 → .4697 | .0927 → .1029 |

Aggregate (query-weighted) ECE also fell in all four comparisons: `.0346 →
.0215` for presence-only, `.0463 → .0435` for count-only, `.0205 → .0178`
for joint presence, and `.0407 → .0375` for joint count. The macro-species
ECE tells a less uniform story: count-only and joint count became worse,
despite lower aggregate ECE. This is a calibration trade-off, not a reason to
hide the count results.

Paired bootstrap resampled the same 36 capture sites with replacement for
2,000 repetitions (seed 17); deltas are 4x candidate minus baseline. The full
receipt includes prediction hashes and the exact pairing checks.

| Paired comparison | Accuracy delta, 95% site-bootstrap interval | NLL delta, 95% site-bootstrap interval | Interpretation |
|---|---:|---:|---|
| Presence-only / presence | +.0190 `[+.0015, +.0381]` | −.0516 `[−.0716, −.0319]` | Positive development evidence |
| Count-only / count | +.0353 `[+.0161, +.0554]` | −.0803 `[−.1173, −.0437]` | Positive development evidence |
| Joint / presence | +.0474 `[+.0275, +.0667]` | −.0859 `[−.1078, −.0626]` | Positive development evidence |
| Joint / count | +.0091 `[−.0140, +.0320]` | −.0379 `[−.0743, +.0018]` | Uncertain; both intervals include zero |

These intervals quantify variation over the observed development sites; they
do not correct for choosing checkpoints on this same development set. They
are not a blind generalization estimate. The paired prediction rows and
metrics are in the [scale-up run](D:/CodexArtifacts/snapshot-serengeti-site-screen-20261206/patha-cross-attention-scale4x-run-attempt-01/paired-baseline-vs-scale4x-site-bootstrap.json).

## Learning curves and overfitting

| Arm | Baseline best → final validation selector | 4x best → final validation selector | Training CE at 4x best → final |
|---|---:|---:|---:|
| Presence-only | .4287 (epoch 6) → .5208 (epoch 24) | .3771 (epoch 5) → .3878 (epoch 6) | .3429 → .3170 |
| Count-only | 1.1352 (epoch 15) → 1.2868 (epoch 24) | 1.0548 (epoch 4) → 1.0640 (epoch 6) | 1.0492 → 1.0227 |
| Joint | .7778 (epoch 13) → .9092 (epoch 24) | .7162 (epoch 6) → .7162 (epoch 6) | .3610 / 1.0368 at final |

The baseline's training CE continued to decrease while its validation selector
worsened after the selected epochs. The 4x single-task arms also show small
post-best validation regressions while training CE falls. Joint 4x was still
improving through its last scheduled epoch, so its plateau is not established.
The data increase reduced the number of repeated epochs (24 to 6) under the
matched update budget, but did not remove overfitting in the single-task
arms.

## Relation to the proposed branched/shared-latent model

This run is not an experiment on a general multimodal branch architecture.
It already has one shared cross-attention readout with separate presence and
count outputs, but both heads use the same frozen image and text-option
features. It has no speech, drawing, movement, future-prediction, or
environment-feedback head. Its losses are limited to the labeled presence and
count decisions. Therefore it cannot establish that modality-specific losses
will make branches specialize or that feeding generated outputs back as new
inputs will help.

The matched data increase improved three of four selected task comparisons
without changing that architecture. Given the sparse independent label review
and the remaining count-bin skew, the evidence favors auditing and improving
supervision coverage before adding branches or feedback loops. A later
architecture comparison should first define a real task and source with
aligned inputs and targets for every branch, keep the data and evaluation
fixed, and compare one added path or loss at a time. A feedback-loop claim
would additionally require sequential observations and observed outcomes; a
static image/count task cannot test it.

At the selected checkpoint, each arm had consumed every fit query at least
once. The 4x presence arm used 8,192 unique query IDs / 7,931 unique events;
count-only used 3,930 unique query IDs / 3,927 unique events. The joint arm
used the same unique rows, with 960 extra count-query occurrences from
batch-count matching across six epochs. Exact occurrence and unique media
counts are saved per arm in `results.json` and the compact manifest.

## Data-quality interpretation and next step

Increasing unique fit coverage is supported for presence and count-only in
this fixed task, and joint presence improved strongly. Joint count improved
in point estimates but remains uncertain under site pairing. These results
make data volume a plausible contributor to the earlier weak results; they do
not separate data volume from all training-dynamics effects or certify
consensus labels.

The next data-first step should adjudicate a larger stratified sample of
species/count labels against source expert records or independent reviewers,
with priority on count bins 2–10 and sites/species currently under-supported.
Then a separately frozen count-bin-aware sampling policy can be compared on
the same development set without changing encoders or architecture. Keep the
current 4x artifacts immutable. Do not promote this checkpoint or repeatedly
tune against an audit set; none was opened here.

## Reproduction and artifacts

Training command:

```powershell
python -m scripts.pretrained_reuse.train_snapshot_serengeti_cross_attention_patha `
  --cohort D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\multitask-pilot-cohort-scale4x-attempt-01\pilot-cohort.json `
  --cohort-sha256 6999f4c0c7ac13c0225d5cb8b28a7ac7db8afdcbb0792e41b4fe8dd394173724 `
  --features D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\patha-cross-attention-scale4x-full-attempt-02 `
  --output D:\CodexArtifacts\snapshot-serengeti-site-screen-20261206\patha-cross-attention-scale4x-run-attempt-01 `
  --epochs 6 --device cuda
```

Compact result receipt:
[manifest](../../manifests/pretrained_reuse/snapshot-serengeti-scale4x-training-20261206.json).
The original Path A features, checkpoints, and metrics were not overwritten.
The sealed audit was not opened. This experiment does not establish the
four-modality 95% product goal.
