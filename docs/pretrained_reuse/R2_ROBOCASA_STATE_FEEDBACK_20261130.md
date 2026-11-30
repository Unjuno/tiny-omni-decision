# RoboCasa predicted-state feedback diagnostic — 2026-11-30

## Question and disposition

Does the existing shared-latent, three-output model remain useful when its own
predicted future proprioception is reinserted into later input histories?

**The fixed model degrades under this state-feedback condition.** This is a
single post-hoc diagnostic on the already checkpoint-selected RoboCasa scene
validation set, not blind evidence and not an autonomous world-model test. It
supports the narrower conclusion that the current teacher-forced predictor is
not robust to its own state prediction errors. It does not prove feedback or
multi-branch models are generally ineffective.

## What was actually evaluated

The saved cross-attention multi-task checkpoint emits independent action,
future-state, and simulator-stage branches from one shared latent. Each branch
was trained with loss weight 1.0, using frozen DINOv2-small video features,
frozen MiniLM instruction features, and proprioceptive histories. It has
736,320 trainable readout parameters; including the two frozen encoders, the
underlying parameter total is 40,182,720. The checkpoint is 2,960,894 bytes.

The existing checkpoint was loaded on CPU and not changed. On 1,455 validation
windows from 64 episodes / 57 scene groups, the teacher-forced condition used
four observed state inputs. In the feedback condition, each predicted state at
`t+1s` replaced the matching state entry in later windows from the same episode.
The recorded video features and instruction remained observed at every step.
This exercised 5,180 replacements in 1,391 windows. The saved CUDA reference
predictions were matched by sample ID and reloaded outputs; maximum absolute
CPU-versus-reference delta was 0.001504 across outputs, under the fixed
`rtol=0.001, atol=0.002` backend-comparison tolerance. CPU wall time was not
instrumented, so this report makes no latency claim.

This did **not** feed predicted video/audio back, feed the action output into an
environment, or test speech/drawing outputs or autonomous control. The dataset
has no such supervision. It is human action imitation with 1-second future
state prediction and simulator-derived stage labels, not a supplied-option
Omni Decision benchmark. Existing target-label analysis also found constant
and near-constant action channels, further limiting interpretation.

## Results

Lower is better for MAE; higher is better for stage Accuracy. State-feedback
minus teacher-forced scene-paired differences use 10,000 bootstrap replicates
and seed 17. These are descriptive intervals from validation data that selected
the checkpoint.

| Metric | Teacher forced | Predicted-state feedback | Difference / interpretation |
| --- | ---: | ---: | --- |
| Macro task action MAE | 0.07780 | 0.13026 | +0.05246; 95% scene bootstrap CI [+0.04354, +0.06214] |
| Macro task future-state MAE | 0.09458 | 0.24691 | +0.15234; 95% scene bootstrap CI [+0.13207, +0.17263] |
| Stage Accuracy (876 labeled Coffee windows) | 0.97603 | 0.57763 | Large decline |
| Stage NLL | 0.09791 | 4.57747 | Large decline |
| Stage Brier | 0.03829 | 0.81908 | Large decline |
| Stage ECE-15 | 0.01912 | 0.40575 | Large decline |

The degradation increases with feedback depth. Future-state MAE rises from
0.10435 at step 0 to 0.15709 at steps 1–4 and 0.32606 from step 5 onward.
Action MAE rises from 0.08223 at step 0 to 0.08995 at steps 1–4 and 0.12947
from step 5 onward. Step 0 has no substituted state; later bins have observed
video and instruction but increasingly model-generated state history.

The earlier matched branch comparison found that cross-attention multi-task
was better than late fusion on action/future-state losses, but mixed against
cross-attention action-only; video removal did not hurt those readouts. Thus,
separate heads and distinct losses demonstrate functional output separation,
not automatically distinct or more useful cognition. The stage objective also
saturated early in training and its label is simulator-derived.

## Integrity, artifacts, and reproduction

- Fit commit: `00de4c3987055bd88c52c851bcb28c7a43a0c87b`.
- Frozen feature cache SHA-256: `caaf2324a678452c9fc525503963591f0de1a418a0009b878e3e20f95246fd01`.
- Frozen split SHA-256: `439eede7bc72f36dd08bdb81da30a50284f18cc535f152dafc82602127797228`.
- Checkpoint SHA-256: `790184eaf6191541f0630ac9bb3cf08bff71b82c10fea36c37d82f9f9ffeae24`.
- Authoritative diagnostic outputs remain external under
  `D:\CodexArchiveRelocated\CodexArtifacts\pretrained-reuse-r2\robocasa-state-feedback-20261130-attempt-03`.
  Result JSON SHA-256: `bbe0520aef81f2266bc14b35d7d5bcca0a7c9351bcdc579f1a9f4d58546e449e`;
  paired predictions SHA-256:
  `07cf0d918bc5c90703744787540501d24a6962ae1289dee03ca09d77bab96e06`.
- CPU only; no training, GPU, cloud compute, or checkpoint-selection operation.
  Evaluation used the development validation already exposed to model selection.
- Attempts 01 and 02 are retained with `superseded.json` notes. Attempt 01
  compared normalized actions to raw labels; attempt 02 left the teacher-forced
  action predictions normalized. Neither attempt's action metrics or action
  bootstrap is valid. Attempt 03 is authoritative.

Reproduce from the repository root with the pinned local artifacts:

```powershell
python -m scripts.pretrained_reuse.evaluate_robocasa_state_feedback `
  --samples C:\CodexArtifacts\pretrained-reuse-r2\robocasa-multitask-samples-20261130-attempt-01 `
  --features C:\CodexArtifacts\pretrained-reuse-r2\robocasa-frozen-features-20261130-attempt-01 `
  --checkpoint C:\CodexArtifacts\pretrained-reuse-r2\robocasa-multitask-shared-branches-20261130-attempt-01\cross_attention_multitask\best.pt `
  --output <new-empty-output-directory>
```

## What this changes in the next decision

Do not select the state-feedback model or add output feedback to the product
path from this result. If a future task genuinely needs feedback, first provide
source-valid, independently grouped temporal targets, then train with a
predeclared rollout-aware objective and evaluate on a fresh scene split with
input-necessity controls. Speech and drawing heads need their own licensed,
reliable targets; they cannot be inferred from RoboCasa. The present result is
useful as a negative engineering measurement and does not close R2-M or any
product quality gate.
