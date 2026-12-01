# RoboCasa Pick-and-Place Future Command Diagnostic (2026-12-01)

## Scope

This is a follow-up data/task diagnostic to the same-time gripper-command
result. It uses the same four pretrain-human archives, seed-17 metadata
stratified layout/style split, sample IDs, video features, and frozen DINOv2 / 
MiniLM encoders. The label is now action dimension 11 at `query_frame_index +
20` (one second at the source 20 Hz), while all observed inputs end at the
query frame. The original `action_targets` array and all prior experiment
outputs remain unchanged; the new field is `future_action_targets` in a new
sample attempt.

The underlying validation cohort was already exposed by the earlier
same-time-label comparison. These results are development diagnostics, not
blind generalization or model selection. No sealed audit or target-human data
was accessed. No new encoder features were extracted: the record JSONL hash is
identical, so the previous frozen feature cache is reused exactly.

## Label support and persistence baseline

Both classes occur in each split. The fraction of one-second future labels
that preserve the same-time gripper command is 78.60% in train and 79.07% in
validation (394/1,841 and 443/2,117 changes, respectively). Train and validation
class counts are:

| Split | Open | Close | Same-time command persists |
|---|---:|---:|---:|
| Train | 908 | 933 | 78.60% |
| Validation | 1,035 | 1,082 | 79.07% |

A persistence baseline predicts that the current command continues. Its
confidence was set from train only: `P(continue)=0.7859859`, with remaining
probability assigned to a transition. This baseline achieved 79.07% Accuracy,
NLL 0.5130, Brier 0.3310, and ECE-15 0.0048 on validation. It was not fit or
selected on validation. Its use assumes a controller may retain its current
command; it is a task baseline, not a sensor-only model.

## Fixed readout comparison

All feature routes use the exact same train/validation IDs and seed 17. A
full-batch LBFGS linear readout with fixed weight decay `1e-3` was fit once for
each route. No early stopping, hyperparameter sweep, or validation checkpoint
selection was performed.

| Input route | Accuracy | NLL | Brier | ECE-15 | Macro Accuracy | Train Accuracy / NLL |
|---|---:|---:|---:|---:|---:|---:|
| Task only | 60.89% | 0.665 | 0.472 | 0.023 | 59.66% | 60.46% / 0.669 |
| Task + current state | 69.11% | 0.571 | 0.388 | 0.026 | 67.57% | 70.34% / 0.571 |
| Task + state without `gripper_qpos` | 60.60% | 0.655 | 0.460 | 0.031 | 59.25% | 59.86% / 0.641 |
| Task + one current frame | 61.74% | 1.400 | 0.628 | 0.271 | 61.21% | 89.03% / 0.278 |
| Task + four-frame video | 69.34% | 1.667 | 0.535 | 0.248 | 68.91% | 100.00% / 0.014 |
| Task + state + text + four-frame video | 72.56% | 1.562 | 0.490 | 0.225 | 71.92% | 100.00% / 0.012 |
| **Train-derived command persistence** | **79.07%** | **0.513** | **0.331** | **0.005** | — | — |

The best learned Accuracy is still below persistence and is severely
overconfident. Four-frame routes fit the training examples almost perfectly,
but generalize poorly to held-out scene groups. The input route has only 6,954
trainable readout parameters, yet there are only 1,841 training queries across
198 scene groups; repeated samples within an episode are not independent.

Per-task future-command results:

| Task | Count | Persistence Accuracy | Learned state+text+video Accuracy / NLL / Brier / ECE-15 |
|---|---:|---:|---|
| CounterToStove | 369 | 73.71% | 67.75% / 1.633 / 0.572 / 0.269 |
| DrawerToCounter | 621 | 83.25% | 77.46% / 1.218 / 0.398 / 0.179 |
| SinkToCounter | 435 | 77.47% | 70.34% / 1.833 / 0.531 / 0.252 |
| ToasterToCounter | 692 | 79.19% | 72.11% / 1.661 / 0.504 / 0.237 |

The paired scene-group bootstrap used 198 validation groups, 2,000 replicates,
seed 17. For learned state+text+video minus persistence, the Accuracy
difference 95% CI is -8.51 to -4.50 percentage points; the NLL difference CI
is +0.884 to +1.228. The direction is worse for the learned readout on both
metrics. The validation cohort is exposed and this interval is only a
development-set diagnostic.

## Data interpretation

The one-second label has enough transitions to ask a more temporal question
than same-time action reproduction, but about four out of five commands still
persist. The persistence policy is therefore a strong baseline. Current
features and the current 1,841-row train sample do not beat it; visual routes
memorize train data. This points to limited unique trajectories and weak
event/transition coverage as data bottlenecks. It does not establish a limit
of DINOv2, a shared decoder, or multimodal models generally.

Do not respond by increasing model capacity or adding branch-specific losses.
Before another fit, expand unique training scenes/tasks and explicitly audit
transition events, keep all frames from a layout/style group together, and
retain the persistence baseline. A new, untouched scene cohort is required for
generalization claims. RoboCasa has no audio; this remains a narrow robotics
task and says nothing about four-modality quality.

## Reproduction and artifacts

Reproduction uses the same four archive paths and frozen split manifest as
`R2_ROBOCASA_PICKPLACE_GRIPPER_DECISION_20261201.md`, but writes into a new
attempt directory. Existing outputs must not be overwritten.

```powershell
$source = 'C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-pickplace-cross-task-pretrain-20261201-attempt-02'
$samples = 'C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-pickplace-future-command-20261201-attempt-01\samples'
$features = 'C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-pickplace-gripper-decision-20261201-attempt-01\frozen-features'
$output = 'C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-pickplace-future-command-20261201-attempt-01\decision-readouts-future-v1'
$archives = @('--archive', "PickPlaceCounterToStove=$source\pickplacecountertostove-pretrain-human.tar", '--archive', "PickPlaceDrawerToCounter=$source\pickplacedrawertocounter-pretrain-human.tar", '--archive', "PickPlaceSinkToCounter=$source\pickplacesinktocounter-pretrain-human.tar", '--archive', "PickPlaceToasterToCounter=$source\pickplacetoastertocounter-pretrain-human.tar")
python -m scripts.pretrained_reuse.prepare_robocasa_samples @archives --split-manifest 'C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-pickplace-gripper-decision-20261201-attempt-01\split-manifest.json' --output $samples --disable-stage-labels
python -m scripts.pretrained_reuse.fit_robocasa_pickplace_gripper_decision --samples $samples --features $features --output $output --target-field future_action_targets
```

Sample records SHA-256 is
`3989b484052990f43c67aad66ec28ef446de2f082fd8cd7449d10da53a8127e6`, matching
the source feature cache. The new `targets-and-inputs.npz` SHA-256 is
`9ca1aa9fc52e1755485409791dd2f4f1842c471d4de86cb97498be77917100ea`. Readout
run metadata SHA-256 is
`d59b98d144a1783fbfb2cb1d6de31ed90b94e0192ca56c53f33c2580b85e63ed`; validation
predictions SHA-256 is
`f79c7476196127df932e2952c44a8c0b52a35da32fc1a812a22744efa4f22742`. Train
metrics were calculated post-hoc from saved coefficients, without refitting;
their SHA-256 is
`fa7f4b493f8639c7e4c6b8616881e96941e2e2fc56ae49da5e645b9b9d92ccac`. The
persistence baseline receipt SHA-256 is
`fc0ff4d86f49c7446bec4312b07a9353b564dfe7c21001d9c25934dad4f448cc`.

Readout fitting used CPU only. The already-extracted frozen features were
reused; no GPU extraction, cloud compute, or paid resources were used for this
future-target run.
