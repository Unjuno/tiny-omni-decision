# Branch-specific losses, shared latent, and ensembles: evidence review (2026-12-06)

## Decision

The proposed pattern—several specialized outputs trained with different
losses, gradients shared through a latent trunk, optional cross-attention, and
an ensemble—has already had a real pilot in this repository. Do not launch a
duplicate architecture run on the same small MAVD or RoboCasa cohorts. Keep
the architecture hypothesis alive, but make data support the next gate.

## What is already measured

| Evidence | Result | What it means |
|---|---|---|
| MAVD audio/video conjunction, four held-out sites | Shared cross-attention + GRU: 85.79% Accuracy / 1.036 NLL. Audio-only: 82.22%; video-only: 68.75%. | Joint fusion helped this narrow class-presence task over either individual Decision branch. It is not a general Omni result; 540 clips came from 19 parent recordings at four sites. |
| MAVD shared trunk with separate audio, video, and conjunction losses | Decision NLL improved 1.036→0.971, but Accuracy fell 85.79%→85.09%; Brier worsened 0.138→0.142; ECE changed 0.137→0.138. Audio/video auxiliary heads reached 81.11% / 83.94% on their own targets. | Different losses did make the auxiliary heads measurable, but did not improve all Decision metrics. Training reached 100% accuracy while held-out accuracy stayed near 85%; overfitting is clear. |
| MAVD shared-gradient diagnostic | Decision/audio gradient cosine was negative in 3/4 folds; Decision/video and audio/video were negative in 2/4 folds. | Shared gradients can conflict. This sample does not justify PCGrad or automatic loss reweighting. |
| MAVD same-target audio/video probability ensemble | 50:50 unimodal ensemble: 82.22% Accuracy, NLL 0.536, Brier 0.146. | A fixed ensemble improved probability quality over either unimodal branch, but not Accuracy and not the joint model's Accuracy. Only outputs with identical target meaning were combined. |
| RoboCasa action/future-state/stage multi-task comparison | Shared cross-attention multi-task Accuracy 60.7% vs 57.3% action-only; NLL 0.7855 vs 0.7843; scene Accuracy interval spans zero. Future-state and DINO-latent prediction lost to persistence. | Extra output heads alone did not establish a reliable decision benefit; the target and persistence baseline matter. |
| RoboCasa generated-state feedback | Action MAE 0.07780→0.13026; future-state MAE 0.09458→0.24691; stage Accuracy 97.60%→57.76%. | Feeding predicted state back into later inputs was not robust on this checkpoint and split. This did not test environment interaction or audio/visual closed loop. |
| New future-gripper transition train-only grouped CV | Temporal-video route: 43.15% transition recall / 61.35% balanced Accuracy, but 71.75% Accuracy and NLL 1.452 vs continuation prior 78.60% / 0.520. | Video contains some event signal, but the current label distribution and readout are not adequate to support another architecture run. |

Full protocols, group definitions, limits, and artifacts remain in the linked
reports; this summary does not replace or reinterpret them:

- [MAVD shared-latent pilot](R2_MAVD_SHARED_LATENT_PILOT_RESULTS_20261201.md)
- [MAVD fixed ensemble](R2_MAVD_FIXED_AUDIO_VIDEO_ENSEMBLE_20261201.md)
- [RoboCasa shared-latent experiment](R2_ROBOCASA_SHARED_LATENT_MULTITASK_20261130.md)
- [RoboCasa multi-task ensemble](R2_ROBOCASA_MULTITASK_ENSEMBLE_20261202.md)
- [RoboCasa state-feedback diagnostic](R2_ROBOCASA_STATE_FEEDBACK_20261130.md)
- [Future-gripper transition train CV](R2_ROBOCASA_FUTURE_GRIPPER_TRANSITION_TRAIN_CV_20261206.md)

## Next experiment gate

Before another multi-loss or ensemble fit, admit a source only when it has:

1. Two or more semantically distinct, time-aligned target heads for the same
   examples (e.g. action/state prediction plus a decision label), with source
   rights and base-model/media provenance resolved.
2. Independent groups sufficient for fixed group-held-out evaluation, with
   target support reported by group and by class/task—not just window count.
3. A defensible target contract and strong target-specific baselines, including
   persistence where outputs evolve slowly.
4. Matched unimodal, shared-decision-only, auxiliary-loss, and fixed ensemble
   comparisons. Only same-semantic outputs may be averaged; auxiliary outputs
   with different targets must remain separate heads.
5. Per-task Accuracy, NLL, Brier, ECE, calibration, group-level uncertainty,
   modality ablations/reassignment, and gradient-conflict diagnostics. Loss
   weights and architecture must be fixed before any untouched audit.

If all gates pass, the most defensible next comparison is a compact shared
cross-attention/temporal latent with a Decision head plus one or more
independently supervised auxiliary heads, against a matched Decision-only
control. Add an ensemble only if it improves predeclared Decision metrics on
the same untouched groups. Do not add speech, drawing, or motor outputs where
the dataset has no ground-truth targets for them.

This is a development decision record, not a quality result or model selection.
No data, model, checkpoint, or sealed-audit artifact was opened or modified
for this synthesis.
