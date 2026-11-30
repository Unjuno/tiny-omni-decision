# RoboCasa shared-latent multi-task experiment (2026-11-30)

## Result and decision

This is a CPU-only, task-specific diagnostic built on the frozen OpenDrawer
pretrain cohort and pinned frozen DINOv2-small / MiniLM-L3 features. It tests
the user's proposed idea in a bounded form: separate temporal input encoders,
a shared latent read by cross-attention, a supplied-option movement Decision,
and distinct future-state / future-visual-latent prediction losses. It does
not train a new world model, and it is not evidence for all-modality Omni
quality.

**Correction to the preceding Path A readout:** the prepared sample cache does
contain a one-second-future `future_state_targets` array. That earlier report
incorrectly said that no future-state output target existed; it had not yet
been inspected or used in the action-only comparison. The cache contains no
speech or drawing targets and no human task-completion judgment. The present
report tests the available future-state targets plus frozen future-video
features explicitly.

**The multi-task arm has an inconclusive directional gain on the action
Decision, while its two future-prediction tasks fail the persistence baseline.**
On exactly the same 443 train / 117 validation windows, action Accuracy rose
from 57.3% to 60.7% (+3.4 percentage points), but NLL changed from 0.7843 to
0.7855, slightly worse. The scene-group bootstrap interval for the Accuracy
difference is −3.8 to +10.3 points. Future state and DINO-latent predictions
are both worse than copying the current observation. The result does not
support adding this branch to a product model or trying PCGrad.

The experiment is also underpowered for a strong architecture decision: it
uses one seed, 79 training scenes, 20 validation scenes, two instruction
strings, a provisional action threshold, and validation previously exposed
to aggregate data-quality review. All results are development evidence, not a
blind audit.

## Data and target integrity

The pinned source is RoboCasa revision
`e1e5355827e76b937255d252d053017e9a225bbd`; the pretrain-human archive SHA-256
is `c2d29d888d8dbff2523f21f2a9611498968d569df395bd5e7c5ebd0b36dee633`. The
frozen 79/20 scene split has hash
`b6fbca040b3d60fb136f22ca606177be8e3a121f175160b0043e203092c9b8be`.

The prepared cache has 524 train and 138 validation windows. Each sample has
four 1 Hz history video frames, four corresponding state vectors, action at
the current query, and state at query + 20 frames. A future video target is
available from the next query's last history frame for 443/524 train rows
(84.5%) and 117/138 validation rows (84.8%). The unmatched rows are the last
query window in each episode; they were omitted consistently from both arms,
not imputed. Scene groups do not cross splits.

Train-only target-quality audit found:

- Action channels 0–4 are constant; continuous movement uses only dimensions
  5–10. Gripper dimension 11 is categorical and is not regressed.
- The Decision target is action dimension 6 with an exploratory ±0.05
  deadband. It is not a frozen product label contract.
- Future state has 14 varying dimensions after excluding dimensions with
  train standard deviation below `1e-4`.
- The mean cosine between the current and one-second-future DINO frame
  features is `0.9444`, suggesting a strong persistence baseline.
- Matched train counts are 153 negative-Y / 150 neutral / 140 positive-Y.
  Validation counts are 46 / 47 / 24.
- Train instructions are 208 left / 235 right. Validation instructions are
  33 left / 84 right. This substantial shift limits transfer conclusions.

The audit read no target-human or sealed-audit examples. DINOv2-small and
MiniLM-L3 are frozen; no encoder or projector parameter is updated.

## Architecture and fixed comparison

Both arms use the same 286,103-parameter learned model: independent
unidirectional LSTMs for four video and four state tokens, a text projection,
two learned shared latent queries, cross-attention over the nine modality/time
tokens, a residual feed-forward block, and four output heads. The trained
outputs are a 3-way action Decision, continuous action dimensions 5–10,
future state, and future DINO feature.

The action-only control trains just the Decision loss while retaining the
same model shape and initialization. The multi-task arm adds three separate
train losses, each weighted `0.2`: standardized continuous-action MSE,
standardized future-state MSE, and standardized future-DINO-latent MSE. Both
use Decision cross-entropy plus `0.2 * multiclass Brier`, AdamW at `1e-3`,
weight decay `1e-4`, batch size 64, seed 17, gradient clipping 1.0, and a
maximum of 100 epochs. Checkpoint selection is minimum validation Decision
NLL, `min_delta=1e-4`, patience 10. Both selected epoch 3 and stopped after
13 epochs. Validation is exposed and used for selection.

| Arm | Selected epoch | Train Accuracy / NLL | Validation Accuracy | Balanced Accuracy | Macro F1 | NLL | Brier | ECE-10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Action-only | 3 | 63.7% / 0.7452 | 57.3% | 61.5% | 59.1% | 0.7843 | 0.5082 | 0.0642 |
| Action + future prediction losses | 3 | 69.5% / 0.7332 | 60.7% | 63.1% | 61.7% | 0.7855 | 0.5046 | 0.0606 |

The paired scene-group bootstrap used 2,000 replicates, seed 17, and the same
117 validation IDs. Multi-task minus action-only Accuracy 95% percentile
interval: **−3.81 to +10.26 pp**. NLL interval: **−0.0192 to +0.0227**.
Both span zero. This is a single-seed, post-selection development comparison.

### Auxiliary-task results versus simple baselines

Errors are mean squared error in train-normalized coordinates on the same
validation rows. “Train mean” predicts normalized zero. “Persistence” copies
the latest observed state or current video feature.

| Target | Train-mean baseline | Persistence baseline | Action-only model | Multi-task model |
|---|---:|---:|---:|---:|
| Continuous action dimensions 5–10 | 1.0681 | — | 1.4941* | 1.0452 |
| Future state (14 active dimensions) | 0.9751 | **0.3246** | 1.4563 | 0.8590 |
| Future DINO feature (768 dimensions) | 1.0039 | **0.2077** | 1.3552 | 1.0505 |

`*` The action-only arm's continuous-action head is untrained and is shown only
as an initialization diagnostic. Multi-task improves future-state prediction
over train mean but remains far worse than persistence. It does not beat
train mean on future-video prediction. Thus the branch losses do change
learning pressure, but the current result does not show useful one-second
world-state prediction.

### Input interventions and calibration

On the selected multi-task checkpoint, fixed validation interventions give:

| Input condition | Accuracy | NLL | Brier | ECE-10 |
|---|---:|---:|---:|---:|
| All inputs | 60.7% | 0.7855 | 0.5046 | 0.0606 |
| Instruction zeroed | 39.3% | 1.2192 | 0.7295 | 0.1986 |
| State zeroed | 58.1% | 0.7977 | 0.5147 | 0.0609 |
| Video zeroed | 62.4% | 0.7935 | 0.5139 | 0.1118 |
| Video shuffled within instruction | 52.1% | 0.8053 | 0.5241 | 0.0785 |

The model relies strongly on instruction, which names the drawer side and
correlates with Y direction. State contributes modestly. Video zeroing raises
Accuracy slightly while worsening NLL; same-instruction video shuffling lowers
Accuracy by 8.5 points, but its scene-bootstrap interval includes zero. These
are selected-checkpoint interventions on 20 exposed scenes and may be
out-of-distribution. They are not causal proof of robust video use.

### Shared-gradient diagnostic

At the selected multi-task checkpoint, pairwise gradients were measured on
seven deterministic, shuffled TRAIN batches (443 rows), without optimizer
updates. Mean cosine similarities on the shared temporal/core parameters were
positive for all pairs: Decision/action `+0.044`, Decision/future-state
`+0.107`, Decision/future-video `+0.127`, action/future-state `+0.034`,
action/future-video `+0.179`, and future-state/future-video `+0.178`. Some
individual batches were negative (up to 43% for selected pairs), but means
were weakly positive and the estimate is based on only seven batches.
This does not justify PCGrad or other gradient surgery yet.

## Cost and saved artifacts

- Python `3.11.9`; PyTorch `2.6.0+cu124`; NumPy `2.4.6`; CUDA build present,
  but every operation in this experiment explicitly ran on CPU.
- Multi-task fitting: 6.62 seconds; intervention replay: 3.09 seconds;
  gradient diagnostic: about 3 seconds. GPU time and VRAM: zero.
- Frozen parameter count: DINOv2-small `22,056,576` plus MiniLM-L3
  `17,389,824`. Learned model: `286,103`. Total for this task-specific
  configuration: `39,732,503` parameters.
- The two frozen model weight files total `157,819,448` bytes. The selected
  multi-task checkpoint is `1,153,388` bytes. This `158,972,836`-byte subtotal
  omits tokenizer/processor assets and is not a product package measurement.
- The selected multi-task checkpoint reload reproduced validation
  probabilities exactly (`max absolute difference 0.0`). Both saved checkpoints
  passed this check.

External artifacts remain outside Git under
`C:\CodexArtifacts\pretrained-reuse-r2-local\`:

- feature cache:
  `robocasa-open-drawer-patha-feature-cache-20261130-attempt-01`
- target-quality audit:
  `robocasa-open-drawer-decision-20261130-attempt-01\multitask-target-quality.json`,
  SHA-256 `BB41EE86587230AD22E96185745A4D535F7B8012CADECA2912CD3905462FE916`
- smoke (2 epochs; excluded from selection):
  `robocasa-open-drawer-shared-latent-smoke-20261130-attempt-01`
- fixed comparison:
  `robocasa-open-drawer-shared-latent-multitask-20261130-attempt-01`
- fixed input interventions:
  `input-interventions.json`, SHA-256
  `96daa4f34a35ca4c6d7048f2a379f1e08f6739c3f1c637c4abc26e9ddba3ff31`
- TRAIN-only gradient audit:
  `train-gradient-conflict.json`, SHA-256
  `B400BE3DBF19472D1CE15874CB80CE194F1BBFA7499B23A37F630498299BD165`
- experiment definition SHA-256:
  `3e9dd6019d82cbc09d09350a86c111d3e7b7281682bb8563e2fc8ec25cc30640`
- run metadata SHA-256:
  `41e4a3380bd2e9fa1b0eeb2b9f4ba7ab09d7979605a8a84d37060d7d96f47881`
- code hashes (the files are committed by this follow-up and CI-checked):
  - multi-task runner: `528D84E78BEC57F8425D72AD8D9E48E51965DE1F559758226F7BDA1621A726C9`
  - train-only target audit: `F8958FAAF41BF625B48AAAF6D8773ACC084B9D0B4FA2A1AFCC4A0EA1C0111AF6`
  - input-intervention evaluator: `1D447C7DB5F38346DC79064B64CD9BB3A15FA8F501CF0E1CC8F0A2740C35208B`
  - gradient-conflict audit: `5E78390039CEBB589A586E21E5BE80B2D25480FE74739C4D6E160FD08100951A`

The feature cache was generated from source commit `ed127418f479655a18a5748348572111f399e934`.
The readout run was launched from branch baseline commit
`06cac4220418dcb071f0cffbaaf6e1a0f722bdb5` with the new runner then uncommitted;
the runner's recorded file hash above binds the executed code to the follow-up
commit. No existing run or artifact was overwritten.

The source feature cache SHA-256 is
`941fa794f64a1aee23d815be1cd3492f4159057321077e8902422c399161034b`; its
sample config SHA-256 is
`51a55fc0a079a9640b3046000dadb5cfc1835473b5e60b3cac1d128cfa22676f`.
Implementation hashes are recorded by the commit and verified in CI.
No archive, media, or checkpoint was added to Git. Existing v1/v2 runs and
worktrees were left untouched; the separate Orbitune GPU process was not
stopped or modified.

## Decision on next steps

Keep the frozen-feature Path A as the baseline. Do not scale this multi-task
architecture or tune loss weights from the same validation. The useful next
step is better data: more independent scenes, more varied language/action
contexts, a preregistered movement-option definition, and repeated
time-aligned records with enough future-state change to beat persistence.
Then test one matched multi-task comparison on a newly frozen development
split. Audio, image, and general video Decision gates remain open. Do not
claim 95–98% quality, broad world-model ability, or a product pass.
