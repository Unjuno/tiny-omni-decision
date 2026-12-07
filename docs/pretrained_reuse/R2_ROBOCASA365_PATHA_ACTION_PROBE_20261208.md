# RoboCasa365 frozen Path A action probe — 2026-12-08

## Why this probe exists

The proposed shared-latent, separate-loss design has already been tested on a
smaller RoboCasa source. There, adding a future-gripper auxiliary loss to a
cross-attention shared latent did not improve the action-related readout over
the action-only variant; the group-bootstrap interval included zero. A second
four-task comparison found the multi-output variant slightly worse on action
normalized MAE than action-only. Those results argue against assuming that
more output heads or losses help by themselves.

This follow-up uses the frozen five-task RoboCasa365 TRAIN source revision
`522e4ffa3bb9d9729f79b241c65fc9e589f2659c` and its existing seed-17
layout/style-group split. It asks a narrower data-first question: do frozen
VideoPrism features add useful information for one-second action prediction
when combined with proprioception, and does an auxiliary future-state loss
help the shared representation?

The source has no audio, no user-supplied options, and no calibrated choice
probabilities. This probe therefore cannot measure the desired general
multimodal Decision quality or justify a product architecture.

## Identity and source integrity

The older four-task Path A source has 695 frozen scene groups across
CloseBlenderLid, LoadDishwasher, NavigateKitchen, and StirVegetables. The new
cohort has 243 frozen scene groups across five different tasks. The groups are
normalized to `layout:style` before comparison; overlap is zero.

All source TAR files were rehashed against their receipts. The exact encoded
video payloads for selected episodes were then hashed and compared across the
two cohorts. The new cohort contributes 831 selected camera files across its
277 episodes; there is zero exact media-hash overlap with any of the four prior
archives, and zero exact media-hash overlap among the five new task archives.
The machine-readable result is kept outside Git at
`D:/CodexArtifacts/pretrained-reuse-r2-local/robocasa365-five-task-union-20261208-attempt-06/patha-identity-reconciliation.json`
and is bound by
[`robocasa365-prior-patha-overlap-reconciliation-20261208.json`](../../manifests/pretrained_reuse/robocasa365-prior-patha-overlap-reconciliation-20261208.json).

This establishes disjoint scene and encoded-video identities from the listed
local Path A runs. It does not establish that the data were absent from the
pretraining corpus of VideoPrism or any other external model.

## Fixed task and model comparison

- Source inputs: exactly the five pinned archive files and frozen scene split.
- Sample selection: three deterministic query frames per eligible episode,
  rounded from equally spaced positions between frame 20 and `length - 21`.
- Input context: eight frames sampled from the one second ending at query frame
  `q`, plus the 16D proprioceptive state at those same frames.
- Targets: 12D action and 16D proprioceptive state at `q + 20` (one second
  later at 20 Hz). Future frames and future state are never read as inputs.
- Visual encoder: frozen VideoPrism-B at revision
  `be719a406d563b66f0ac969e7c94bab8e997c81a`, checkpoint SHA-256
  `61fa62eedbe4f8d4ba76a99a8b79abd0137426a4931c48204ab70446b6411f29`.
- Sensor/input fusion: task-family ID is available; natural-language task
  instruction text is not encoded in this first pass.
- Readouts: state-only, video-only, concatenation, bidirectional
  cross-attention, a fixed 50/50 arithmetic ensemble of video-only and
  state-only action predictions, and the same cross-attention model with an
  auxiliary future-state-delta head.
- Primary quality metric: macro across five tasks of mean absolute action
  error standardized by per-task, per-dimension TRAIN standard deviation.
  Raw action MAE and per-task results are secondary. The auxiliary state loss
  is mean squared error after TRAIN-only state-dimension normalization.
- Training: seed 17, CPU, AdamW at 1e-3, batch size 64, at most 120 epochs,
  early stopping after 15 epochs without at least 1e-4 macro normalized-MAE
  improvement. Best weights are selected only by the fixed validation split.
- No encoder weights are updated; no sealed/target split is accessed.
- For the selected auxiliary-head model, action-loss vs future-state-loss
  gradient cosine is measured at the shared latent on a fixed TRAIN-only
  diagnostic of at most ten scene groups per task.

The action-plus-state model uses an equal sum of action Smooth-L1 loss and
future-state-delta MSE. It is a deliberately small test of whether a second,
different objective helps the shared cross-attention latent. It is not a claim
that this loss weighting is generally optimal.

## Results and data interpretation

The full frozen extraction completed on CPU in 2,806.6 seconds (46m 47s),
covering 225 training episodes / 194 train scene groups and 52 validation
episodes / 49 validation scene groups. There are three queries per episode.
The feature archive contains 675 train and 156 validation samples; all arrays
are finite, sample IDs are unique, media and scene identities are split-safe,
and the cache hash is recorded in the external run provenance. No GPU was
used, pretrained weights were not updated, and no sealed or target split was
read.

The selected validation macro metric is task-normalized action MAE (lower is
better):

| Readout | Validation macro normalized action MAE | Trainable parameters |
|---|---:|---:|
| State only | 0.32348 | 37,268 |
| Video only | 0.33388 | 86,900 |
| Concatenation | 0.32698 | 96,916 |
| Bidirectional cross-attention, action only | 0.31829 | 138,388 |
| Cross-attention + future-state auxiliary loss | 0.33223 | 139,428 |
| Fixed 50/50 state/video prediction ensemble | **0.31213** | 124,168 across both heads |

The fixed ensemble was not tuned on validation. Its advantage over state-only
was −0.01135 normalized MAE (scene-group paired bootstrap 95% percentile CI
−0.01782 to −0.00449); its advantage over video-only was −0.02175 (CI −0.02897
to −0.01459). The difference from cross-attention action-only was −0.00616
(CI −0.01462 to +0.00168), so those data do not establish that ensembling is
better than the best single shared readout. Cross-attention vs concatenation
was a small −0.00869 (CI −0.01707 to −0.00016), while cross-attention vs
state-only was −0.00519 (CI −0.01494 to +0.00500), still uncertain. The
auxiliary future-state loss worsened action error by +0.01393 vs the same
cross-attention action-only readout (CI +0.00461 to +0.02336). Its future
state normalized MAE was 0.21241, worse than the validation persistence
baseline 0.17177. Gradient cosine between the two losses at the shared latent
was +0.04015 on the fixed train-only diagnostic: weakly aligned / near
orthogonal, not evidence of strong gradient conflict.

Per-task normalized action MAE shows why aggregate numbers need care:

| Task | State only | Video only | Cross-attention action only | Fixed ensemble |
|---|---:|---:|---:|---:|
| ChooseRipeFruit | 0.29905 | 0.30723 | 0.30508 | **0.28190** |
| GetToastedBread | 0.22790 | 0.23144 | 0.22009 | **0.21440** |
| MultistepSteaming | 0.41903 | **0.39666** | 0.41149 | 0.39465 |
| PortionOnSize | 0.35422 | **0.32343** | 0.34366 | 0.32599 |
| SizeSorting | **0.31722** | 0.41066 | 0.31115 | 0.34372 |

The ensemble loses to state-only and cross-attention on SizeSorting. So even
within this small task family, averaging is not uniformly beneficial. This is
an exploratory single-seed result on a fixed development validation set, not
a general architecture ranking.

### Data quality and limits

The five tasks use simulator-provided state/action trajectories and future
action vectors as labels. This gives deterministic, mechanically aligned
targets, but it tests short-horizon action imitation rather than whether the
model follows a user’s natural-language intent, chooses among supplied
options, or produces calibrated probabilities. Task-family ID is supplied;
instruction text is absent. The task mix also varies in sample count
(training: 108–156 queries per task; validation: 24–42), and each validation
task contains only 8–14 scene groups. Grouped bootstrap intervals therefore
remain wide and have only 49 validation groups overall.

Scene/layout/style and exact encoded-video hashes are disjoint from the four
older local Path A task archives, but this does not rule out overlap with
VideoPrism pretraining, establish that these simulator trajectories represent
real deployments, or independently validate the action annotations against
expert judgments. These are the next data gates before interpreting this as a
useful decision capability: larger source-held-out scene coverage, an
independent quality check of state/action targets, and a user-intent-aligned
choice task with fixed options and appropriate unimodal controls. No claim is
made about text/image/audio/video Decision accuracy, and continuous action MAE
cannot be translated into the 95–98% target.

An additional read-only label-support audit on the exact feature cache found
that the 675 TRAIN query rows are not 675 independent action labels: they are
three correlated windows from each of 225 episodes. Within-episode adjacent
query action-vector cosine had a median of 0.918 for GetToastedBread (104
pairs) and 0.806 pooled across all tasks (450 pairs). With action vectors
rounded to 1e-5, GetToastedBread has 118 distinct vectors among 156 train rows
(24.4% duplicate rows); validation has 24 distinct among 33 rows (27.3%
duplicate rows). This suggests repeated/near-repeated controller commands
inflate the apparent row count, but does not establish label errors.

Several action dimensions have exactly zero variance over sampled query
targets. In TRAIN, dimensions 0–4 are constant for ChooseRipeFruit,
GetToastedBread, and SizeSorting; dimension 3 is constant for
MultistepSteaming and PortionOnSize, and dimension 11 is also constant for
PortionOnSize. In validation, dimensions 0–4 are constant for ChooseRipeFruit,
GetToastedBread, and SizeSorting; dimensions 3 and 11 for MultistepSteaming;
and dimensions 3 and 11 for PortionOnSize. The audit does not infer semantic
names for these vector coordinates. These are fixed-cache support findings,
not proof that the publisher's full action targets are invalid. They do mean
the current regression metric partly rewards predicting dimensions that are
constant for a task and that raw query count overstates distinct control
variation. Future data admission should inspect the documented action schema,
count independent episodes/groups and distinct target behaviors, and validate
targets against task success or expert review before treating this as a
Decision-quality dataset.

The publisher `modality.json` resolves those coordinate ranges: action[0:4] is
`base_motion`, action[4] is the categorical `control_mode`, action[5:8] is
end-effector position, action[8:11] is end-effector rotation, and action[11]
is `gripper_close`. All five locally pinned task archives carry the same
`modality.json` SHA-256
`59589093ca5f946ed06328319cb43d0609492dbd6c583b1c2617803ae3e473fb`.
Thus the current 12D Smooth-L1/regression head and normalized MAE mix
continuous motion with an encoded categorical control mode. A future action
benchmark should score those targets with type-appropriate losses/metrics,
rather than treating every coordinate as a continuous scalar.

More importantly, an exact archive-to-cache reconciliation compared the three
sampled `q+20` targets with every action frame in the same 277 selected
episodes (no videos decoded). Each query target represents only about
0.18–0.74% of selected episode frames, depending on task/split. For
GetToastedBread, full-frame base motion is active on 17.0% of TRAIN rows and
17.3% of validation rows, but **none** of the sampled query targets has active
base motion; the full streams contain both control-mode values, while all
sampled query targets have mode `-1`. For PortionOnSize, gripper-close takes
both values on 59.8% of TRAIN full frames and 60.0% of validation full frames,
but the sampled validation target is `-1` in all 27 queries. This directly
shows that the sparse uniform query policy can miss meaningful action modes
and events. It is a sampling/coverage limitation of this probe, not evidence
that the publisher omitted those behaviors. Therefore, its score is not a
reliable measure of full-trajectory action coverage, especially for those
events. Do not fix this by reusing the exposed validation for tuning: design a
new frame/segment sampling protocol on training data, then freeze a new
group-disjoint validation cohort before another fit.

The source-frame reconciliation script and report are
[`audit_robocasa365_query_action_coverage.py`](../../scripts/pretrained_reuse/audit_robocasa365_query_action_coverage.py)
and [`robocasa365-query-action-coverage-audit-20261208.json`](../../manifests/pretrained_reuse/robocasa365-query-action-coverage-audit-20261208.json).
It verifies all five archive hashes, action schema hashes, selected group and
episode IDs, and exact equality between cached targets and the source Parquet
frame at `q+20`. It processed 277 episodes, 225 train and 52 validation, and
did not fit a model or read sealed/target data.

The audit is reproducible with
[`audit_robocasa365_action_label_support.py`](../../scripts/pretrained_reuse/audit_robocasa365_action_label_support.py);
its machine-readable receipt is
[`robocasa365-action-label-support-audit-20261208.json`](../../manifests/pretrained_reuse/robocasa365-action-label-support-audit-20261208.json).
It verifies the feature-cache SHA, reads no raw media, performs no fitting,
and refuses to overwrite an existing report.

### TRAIN-only event-sampling comparison

To estimate how much event coverage is available without touching validation,
a separate deterministic sampler audit processed TRAIN episode actions only.
It compared the current three evenly spaced queries with a candidate that
greedily picks up to three target frames to cover base-motion activity,
control-mode transitions and gripper-close transitions, then fills any
remaining slots with current uniform positions. The number of queries per
episode stays at three.

On TRAIN, event-aware coverage reached every episode where each event existed:
GetToastedBread base-motion/control-mode/gripper transitions 52/52 each,
MultistepSteaming all three 48/48 each, PortionOnSize all three 46/46 each,
ChooseRipeFruit gripper transitions 43/43, and SizeSorting gripper transitions
36/36. Under the uniform policy, the corresponding coverage was 0/52 for all
three GetToastedBread event types, 15/48 base motion and 2/48 for each of the
other two MultistepSteaming event types, 45/46 base motion but 0/46 for
PortionOnSize mode and gripper transitions, 1/43 ChooseRipeFruit gripper
transitions, and 0/36 SizeSorting gripper transitions.

This is evidence of sampling coverage only, not better action quality. The
event-aware policy is target-label-conditioned and deliberately oversamples
rare event frames; its distribution cannot be used for validation or
checkpoint selection. Any later training comparison must freeze this policy
on TRAIN, keep evaluation sampling independent of target labels, use
type-appropriate metrics for categorical control mode, and obtain new
group-disjoint validation data first. The screened 243 fresh scene groups
have all already been assigned to the existing TRAIN/validation split, so this
cohort contains zero new unexposed validation groups. No model was trained or
evaluated in this audit.

Reproduction code and its SHA-bound receipt are
[audit_robocasa365_train_event_sampling.py](../../scripts/pretrained_reuse/audit_robocasa365_train_event_sampling.py)
and [robocasa365-train-event-sampling-audit-20261208.json](../../manifests/pretrained_reuse/robocasa365-train-event-sampling-audit-20261208.json).
The script verifies source archive hashes, group identity and equality of the
previously cached TRAIN target labels to source Parquet values.

### Training curve and reproducibility

Each readout used seed 17 and early stopping on validation macro normalized
action MAE (min delta 1e-4, patience 15). Training error continued falling
while validation error rose after the selected epoch, consistent with
overfitting on this small cohort. For example, state-only selected epoch 16 at
0.32348 and stopped at epoch 31 with train error 0.12406 / validation 0.34964;
cross-attention selected epoch 11 at 0.31829 and stopped at epoch 26 with train
0.10113 / validation 0.34375. Rolling train loss is not a fixed-example
generalization-gap estimate.

Full feature cache: `D:/CodexArtifacts/pretrained-reuse-r2-local/robocasa365-video-state-action-features-20261208-attempt-01/features/frozen-action-features.npz`, SHA-256 `394d03063e984f09ac20fc1d7b84a4e9df4fe1e5ce8947c7da2443251707b966`.
Readout run provenance: `D:/CodexArtifacts/pretrained-reuse-r2-local/robocasa365-video-state-action-readouts-20261208-attempt-01/run-provenance.json`; it records the exact command, source commit, script and input hashes, environment, variant sizes, elapsed time (19.7 seconds), and selected metrics. The selected checkpoints and per-example validation predictions remain in that external attempt directory. The test archive and sealed audit were not opened.

The action-plus-state run’s serialized diagnostic description originally said
“first sample per sorted scene group”; the implementation actually uses the
first sample encountered in extractor order for each scene, capped at ten
groups per task, TRAIN only. This wording was corrected in source after the
run; the saved run output was not rewritten. The diagnostic is secondary and
does not affect training or checkpoint selection.

### Decision

This experiment supplies a concrete but narrow check of the proposed shared
latent plus multiple losses: the auxiliary state objective did not help the
action objective, and did not beat a simple persistence forecast on its own
target. A fixed unimodal ensemble beat each unimodal component on this
validation set, but its difference from cross-attention was uncertain and it
regressed on SizeSorting. Data coverage and target/task validity remain larger
open questions than the case for adding more heads. Do not promote any readout
to a product model from these results. The identity reconciliation, feature
extraction, and CPU readout fitting are complete; the required four-modality,
user-intent Decision benchmark and deployment-size/runtime gates remain open.
