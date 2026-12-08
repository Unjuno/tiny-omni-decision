# RoboCasa train-only shared-loss gradient audit — 2026-12-07

## Question and scope

The user proposed separate output branches and losses that all update one shared
latent representation. The existing RoboCasa SteamInMicrowave probe has two
distinct targets: future subtask and future gripper transition. This audit asks
whether their gradients on the shared cross-attention/LSTM weights conflict on
the actual fixed TRAIN groups, and how that changes from seed-17 initialization
to the already selected checkpoint.

This is a gradient diagnostic, **not a new fit or quality evaluation**. It reads
only the 3,045 TRAIN feature rows and their 68 fixed `layout_id:style_id`
groups. It does not load validation examples, labels, features or predictions;
the checkpoint's selection provenance is read only to identify its epoch and
selection rule. No optimizer updates, GPU, sealed audit, source media, or cloud
compute were used. The selected checkpoint was chosen on an already exposed
15-group validation split, so its training gradients are conditioned on that
selection and are not independent evidence.

## Method

The frozen VideoPrism features and state windows were normalized using TRAIN
statistics, following the original readout. For each of the 68 groups, the
script computed separate cross-entropy gradients for the six-way future-subtask
head and the binary gripper-transition head with respect to the same six shared
modules: video/state projections, both cross-attention directions, fusion, and
LSTM. The output heads were excluded. It records cosine similarity per group
and per shared module, plus an example-weighted aggregate. It compares the
seed-17 initial parameters with the saved epoch-12 checkpoint; no validation
score was used by this diagnostic.

The TRAIN targets contain 340 positive and 2,705 negative gripper transitions.
The source remains one simulated kitchen task family, not a diverse natural
multimodal corpus. Previous integrity checks found zero train/validation
group/media overlap, but only 15 validation groups and a rare 14-example class.

## Results

| Parameters | Seed-17 initialization | Selected checkpoint, TRAIN diagnostic |
|---|---:|---:|
| Example-weighted shared-weight cosine | −0.1266 | +0.2047 |
| Mean of 68 group cosines | −0.1120 | +0.0992 |
| Median group cosine | −0.1123 | +0.0821 |
| Groups with negative cosine | 66/68 (97.1%) | 18/68 (26.5%) |

At the selected checkpoint, mean group cosine was positive in every shared
module: video projection `+0.1067`, state projection `+0.1304`, video-to-state
attention `+0.1295`, state-to-video attention `+0.1151`, fusion `+0.0988`, and
LSTM `+0.0498`. These are group-averaged directional similarities; they do not
show that either loss improved the other's held-out quality.

### Does the configured weighted-sum direction harm either TRAIN loss locally?

Negative pairwise cosine alone does not answer this: gradient magnitudes and
the configured auxiliary weight also determine the direction. A separate
CPU-only calculation on the saved per-group norms/cosines used the configured
weight `lambda=1` and combined gradient descent direction
`-(g_primary + lambda*g_auxiliary)`. For each group it evaluated normalized
inner products `1 + lambda*cosine*||g_aux||/||g_primary||` for the primary
loss and `lambda + cosine*||g_primary||/||g_aux||` for the auxiliary loss. A
positive value means an infinitesimal Euclidean descent step on that group's
weighted sum decreases the corresponding loss to first order.

| TRAIN parameter state | Negative pairwise cosine | Pooled auxiliary/primary norm ratio | Groups with nonpositive primary projection | Groups with nonpositive auxiliary projection | Minimum primary / auxiliary projection ratio |
|---|---:|---:|---:|---:|---:|
| Seed-17 initialization | 66/68 | 1.7437 | 0/68 | 0/68 | 0.6458 / 0.8142 |
| Validation-selected checkpoint (TRAIN diagnostic) | 18/68 | 0.5378 | 0/68 | 0/68 | 0.7618 / 0.7224 |

Thus, despite mostly negative pairwise cosine at initialization, the configured
sum does not point uphill for either loss on any individual group in this
local first-order diagnostic. This weakens the claim that this run needs
PCGrad simply because many group cosines are negative. It is not a test of one
global direction aggregated across groups, an AdamW update, finite learning
rates, validation/generalization, or quality improvement. The selected
checkpoint was chosen using an already exposed validation split. Do not use
this diagnostic to justify another fit or claim that multi-output training
works generally.

Two separate invocations reproduced every per-group cosine exactly. The audit
ran on CPU in a measured 2.08 seconds for the gradient computation section
(excluding interpreter startup and input hashing). The first CLI invocation
failed before reading inputs because the repository root was missing from
`PYTHONPATH`; the corrected invocation below completed. No output from the
failed invocation was created.

## Interpretation and data consequence

On this fixed training corpus, the two objectives initially had mostly
negative pairwise cosines, while the validation-selected trained weights show
modest average alignment on those same training groups. The projection check
shows that the configured sum direction still has positive first-order descent
projections for both losses on all 68 individual groups at both inspected
parameter states. This argues against treating negative cosine counts alone
as proof of harmful conflict or that PCGrad is required. It does not prove
that the two-loss architecture helps: the prior 15-group validation comparison
was uncertain, and calibration worsened relative to the stage-only model.

The dominant limitation remains the **data and target contract**: one task
family, simulator-derived labels, a heavily imbalanced auxiliary target, and
few validation groups. Do not add branches, rebalance losses, or tune this
exposed validation based on this diagnostic. Seek a rights-cleared,
source-diverse cohort with independently verified, aligned targets and enough
independent groups before another quality-bearing multi-output fit.

## Reproduction and artifacts

Base source commit: `c082ec0bccd10555119f8e38595ea813729e26ff`.

Executed command (from the repository root):

```powershell
$env:CUDA_VISIBLE_DEVICES=''
$env:OMP_NUM_THREADS='1'
$env:PYTHONPATH="$PWD;$PWD\src"
C:\CodexArtifacts\venvs\embeddinggemma2-v518\Scripts\python.exe `
  scripts\audit_robocasa_train_gradient_conflict.py `
  --features C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-videoprism-temporal-features-20261206-attempt-02\frozen-features.npz `
  --feature-metadata C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-videoprism-temporal-features-20261206-attempt-02\run-metadata.json `
  --config configs\pretrained_reuse\robocasa_temporal_stage_probe_v1.json `
  --run-metadata C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-temporal-decision-readouts-20261207-attempt-01\run-metadata.json `
  --checkpoint C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-temporal-decision-readouts-20261207-attempt-01\cross_attention_multitask-best.pt `
  --output D:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-train-gradient-conflict-20261207-attempt-02
```

| Artifact | SHA-256 |
|---|---|
| Frozen feature cache | `bcef0a745a5e0047b2f21159d36fa5b9ba0605d942335394a88b2f3b66df9f07` |
| Experiment config | `37c3398c87ca8dd9c8c39ef24fd46b0cf1a96162e8f8005978571d31d5ce11e3` |
| Readout run metadata | `9b1a1dde0e5690491efdfe4d4d869a6d1eaf7e1131258db4ee3235a25f44cdb5` |
| Selected checkpoint | `d06434d356036bcfacb8054fd357750919a3034da9b37da07592ee9dd0d2048c` |
| Audit script | `9b6ccb120a7c74d4fe26d511a21912e9d07d93b7b1619867490e471edf5760a2` |
| External detailed result | `5706498a587e509d5d318f9417ad39deb5855bca9228d1f977c9d880576e4ee7` |

The full per-group result is retained outside Git at
`D:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-train-gradient-conflict-20261207-attempt-02\gradient-audit.json`.
The hash-bound first-order projection calculation is reproducible with
[`analyze_robocasa_gradient_sum_projection.py`](../../scripts/pretrained_reuse/analyze_robocasa_gradient_sum_projection.py);
its aggregate receipt is
[`robocasa-gradient-sum-projection-20261208.json`](../../manifests/pretrained_reuse/robocasa-gradient-sum-projection-20261208.json).
Only this small summary and its receipt are committed. The original feature
cache, model checkpoints, run history, labels, and all prior artifacts remain
unchanged.

Focused regression tests: **2 passed**. Full CPU suite with the repository
`src` directory on `PYTHONPATH`: **3,120 passed, 4 skipped**. Ruff passed on
the new audit and tests; the machine-readable receipt parses as valid JSON.
