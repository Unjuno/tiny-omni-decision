# RoboCasa Future Gripper Transition: Train-Only Grouped CV (2026-12-06)

## Purpose

This diagnostic checks whether frozen text, state, and temporal-video features
contain a learnable signal for a future event before investing in another
multi-head architecture or longer training run. It predicts whether the gripper
command sign changes between the observed query and query + 20 source frames.
The existing RoboCasa task is narrow robotics control; it does not test general
multimodal decision quality.

This is a source-train-only diagnostic, not an untouched evaluation or model
selection. The source has already been used in prior development. All five
folds hold out complete `layout_style_scene_group` groups. The split assignment
is deterministic SHA-256 hashing of seed 17 and group identity and does not use
labels. Features are normalized using each fold's fit rows only. The prior
validation cohort and sealed audit were not used for scores, fitting, or
checkpoint selection. The NPZ container stores split arrays together; its
compressed action arrays are decoded by NumPy, but calculations and fitting
index only source-train rows.

## Data receipts

| Item | Value |
|---|---|
| Train queries / scene groups / episodes | 1,841 / 198 / 199 |
| Positive command transitions | 394 (21.40%) |
| Continued commands | 1,447 (78.60%) |
| Sample records SHA-256 | `3989b484052990f43c67aad66ec28ef446de2f082fd8cd7449d10da53a8127e6` |
| Target/input NPZ SHA-256 | `9ca1aa9fc52e1755485409791dd2f4f1842c471d4de86cb97498be77917100ea` |
| Frozen feature NPZ SHA-256 | `aceb8a2fae5ec5b4fd3afee2f0699006bd77d088cc34af8ecdb2f7c0ab43aa57` |
| Runtime | Python 3.11.9, CPU only; no CUDA tensors or GPU fitting |

The continuation prior estimates transition probability from each fold's fit
portion and predicts continuation. The fixed linear readout uses CPU PyTorch
LBFGS, seed 17, weight decay `1e-3`, and up to 120 optimizer iterations. The
five input routes were set before fitting; no route was selected for a product
checkpoint.

## Out-of-fold results

All rows below are pooled over exactly the 1,841 source-train examples held out
once by scene group.

| Input route | Accuracy | Balanced accuracy | Transition recall | NLL | Brier | ECE-15 |
|---|---:|---:|---:|---:|---:|---:|
| Fold-fit continuation prior | 78.60% | 50.00% | 0.00% | 0.520 | 0.337 | 0.001 |
| Task | 78.60% | 50.00% | 0.00% | 0.516 | 0.334 | 0.003 |
| Task + text | 78.33% | 50.01% | 0.51% | 0.522 | 0.339 | 0.023 |
| Task + current state | 77.89% | 49.83% | 0.76% | 0.491 | 0.321 | 0.030 |
| Task + temporal video | 71.37% | 59.63% | 39.09% | 1.431 | 0.496 | 0.225 |
| Task + state + text + temporal video | 71.75% | 61.35% | 43.15% | 1.452 | 0.498 | 0.224 |

## Interpretation

The imbalance is substantial: a continuation rule gets 78.60% accuracy while
detecting no transitions. Temporal-video features do carry some transition
signal: the full input route raises balanced accuracy to 61.35% and transition
recall to 43.15%. But it loses 6.85 percentage points of ordinary accuracy and
has much worse NLL, Brier, and calibration than the continuation prior. This
small linear readout is strongly overconfident on held-out scene groups. State
and text alone do not recover transition events in this setup.

This supports a data/target issue as a real bottleneck: many windows repeat
commands, and 394 positive windows come from only 199 episodes, so window count
overstates independent event coverage. The video route's higher transition
recall suggests the event is not devoid of visual signal, but this experiment
does not show that a larger shared latent, cross-attention, branch ensemble, or
modality-specific loss will generalize. A richer multi-output architecture
would need aligned and sufficiently diverse source examples, explicit temporal
event coverage, and a held-out scene evaluation against the continuation and
per-task baselines. The earlier shared-latent RoboCasa report remains separate;
this result does not supersede it.

Do not respond to this result by extending training or adding parameters on
these same windows. First increase independent episodes and transition-event
coverage (or select a dataset with denser events), preserve scene-grouped
splits, and test label timing/semantics. Keep this diagnostic's source train
data in its existing split and keep the exposed validation cohort out of
iterative architecture choice.

## Reproduction and artifacts

Script: `scripts/pretrained_reuse/audit_robocasa_future_gripper_transition_cv.py`.
The run wrote only to the new external attempt directory
`C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-future-gripper-transition-cv-20261206-attempt-01`:

```powershell
python -m scripts.pretrained_reuse.audit_robocasa_future_gripper_transition_cv `
  --samples C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-pickplace-future-command-20261201-attempt-01\samples `
  --features C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-pickplace-gripper-decision-20261201-attempt-01\frozen-features `
  --output C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-future-gripper-transition-cv-20261206-attempt-01
```

- `summary.json`
- `oof-predictions.jsonl` (SHA-256 `f4487cf01c2261538c287faa19f6606c37c83453d797b0354cb9f3dd43e64195`)

The existing samples, feature cache, checkpoints, validation predictions, and
prior reports were not modified. No new model checkpoint, downloaded dataset,
cloud compute, or GPU execution was used.

Verification: focused tests passed (3); full suite passed (3,342 passed, 11 skipped); `ruff check .` passed.
