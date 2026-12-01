# RoboCasa Pick-and-Place Gripper Decision Diagnostic (2026-12-01)

## What was tested

This is a narrow, development-only binary decision task: reproduce the
demonstrated `open` or `close` gripper command at the query timestamp.
The frozen four-task group split from the accompanying metadata audit was
materialized into 3,958 query examples (1,841 train, 2,117 validation). The
corpus stores four frames at -3, -2, -1, and 0 seconds, a four-step state
sequence, and the task instruction. Linear routes use the four visual frames,
but only the current state vector. The label is the sign of action dimension
11 (`gripper_close`) at the query timestamp; this is a command label, not task
success or a human judgment of the best action.

The readout tests same-time command recovery, not future-action prediction.
Future-action prediction remains untested; do not interpret these results as
anticipatory decision quality. The label/input alignment is a data/task
contract issue to resolve before another fit.

Video features use the left agent-view stream from frozen DINOv2-small
(`facebook/dinov2-small`, revision
`ed25f3a31f01632728cabb09d1542f84ab7b0056`, 22,056,576 parameters). Instruction
features use frozen `sentence-transformers/paraphrase-MiniLM-L3-v2`, revision
`4ca70771034acceecb2e72475f72050fcdde4ddc` (17,389,824 parameters). Both
checkpoint hashes match the pinned local audit receipts (39,446,400 frozen
encoder parameters total). The readout is a
full-batch CPU LBFGS linear classifier with fixed seed 17 and weight decay
`1e-3`; no validation-based early stopping, hyperparameter selection, or
checkpoint selection was used. The fixed route comparison was repeated only to
add the gripper-state shortcut controls identified in the first pass.

The validation examples and labels were read during sample-corpus creation and
then used in three fixed route-comparison runs. This is an exposed development
cohort, not a blind audit set. No sealed audit or target-human data was
accessed.

## The data shortcut found

The source `modality.json` maps `observation.state[14:16]` to `gripper_qpos`.
Those dimensions describe the current gripper position, while the target is the
same-time gripper command. On the fixed validation cohort:

| Route | Accuracy | NLL | Brier | ECE-15 | Macro Accuracy |
|---|---:|---:|---:|---:|---:|
| Task identity only | 61.22% | 0.663 | 0.470 | 0.021 | 59.94% |
| Task + gripper position only | 89.51% | 0.304 | 0.168 | 0.042 | 88.56% |
| Task + all current state | 89.14% | 0.295 | 0.164 | 0.023 | 87.95% |
| Task + state excluding gripper position | 68.02% | 0.628 | 0.424 | 0.049 | 68.00% |
| Task + four-frame video | 72.46% | 1.477 | 0.482 | 0.228 | 72.31% |
| Task + non-gripper state + text + four-frame video | 74.96% | 1.344 | 0.441 | 0.204 | 74.59% |

Gripper position alone nearly matches the full state score, and removing those
two dimensions lowers state-only Accuracy by 21.1 percentage points. Thus the
89% result is mostly a current-state shortcut for reproducing the demonstrated
command. It is not evidence of visual understanding or high-quality planning.

The video routes also overfit. For the non-gripper-state + text + video route,
train Accuracy was 100.0% with train NLL 0.0115, while validation Accuracy was
74.96% with NLL 1.344. Its 6,950 trainable linear parameters were fit on 1,841
correlated query rows from 198 scene groups. Video-only similarly reached 100%
train Accuracy but only 72.46% validation Accuracy, with NLL 1.477 and ECE
0.228. These gaps indicate memorization/overconfidence, not a capacity win.

The paired bootstrap sampled 198 layout/style scene groups with replacement
for 2,000 replicates (seed 17):

| Paired comparison (left minus right) | Accuracy difference 95% CI | NLL difference 95% CI |
|---|---:|---:|
| Non-gripper state + text + video vs non-gripper state | +4.71 to +9.24 pp | +0.576 to +0.860 |
| Non-gripper state + text + video vs task-only | +11.55 to +15.84 pp | +0.533 to +0.829 |
| Full state + video vs full state | -6.74 to -2.20 pp | +0.256 to +0.459 |

The no-gripper video route improves Accuracy over the weak-input controls, but
its probability quality is substantially worse. Adding video to the full
state route reduces Accuracy and worsens NLL. No route is selected as a model
candidate.

## Per-task metrics

Metrics below are Accuracy / NLL / Brier / ECE-15 on the same exposed
validation cohort. They are task-specific command reproduction results.

| Task | Task-only | Non-gripper state | Non-gripper state + text + video |
|---|---|---|---|
| CounterToStove (n=369) | 55.56 / 0.687 / 0.494 / 0.009 | 65.31 / 0.655 / 0.463 / 0.077 | 72.09 / 1.206 / 0.488 / 0.232 |
| DrawerToCounter (n=621) | 66.67 / 0.637 / 0.445 / 0.019 | 71.18 / 0.651 / 0.411 / 0.067 | 77.62 / 1.326 / 0.406 / 0.192 |
| SinkToCounter (n=435) | 53.10 / 0.697 / 0.504 / 0.052 | 70.34 / 0.609 / 0.418 / 0.085 | 73.79 / 1.398 / 0.468 / 0.223 |
| ToasterToCounter (n=692) | 64.45 / 0.651 / 0.458 / 0.011 | 65.17 / 0.605 / 0.418 / 0.070 | 74.86 / 1.399 / 0.430 / 0.200 |

ToasterToCounter has only one instruction in all 105 episodes, so that task
cannot evaluate language grounding or prompt generalization. The dataset has
video, robot state, and task text, but no audio. The source license declares
the dataset/assets CC BY 4.0; third-party asset provenance remains unresolved.

## Runs and integrity

The split is recorded in the external `split-manifest.json`; the sample corpus
and feature cache were written into new attempt directories. Reproduction from
the repository root:

```powershell
# For any rerun, use a new attempt directory; tools refuse to overwrite outputs.
$source = 'C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-pickplace-cross-task-pretrain-20261201-attempt-02'
$out = 'C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-pickplace-gripper-decision-20261201-attempt-01'
$manifestOut = "$out\split-manifest-reproduced.json"
$audit = "$source\pretrain-data-audit-v4-stratified.json"
$receipt = "$source\download_receipt.json"
$drawerReceipt = "$source\download_receipt_drawer_addendum.json"
$archives = @(
  '--archive', "PickPlaceCounterToStove=$source\pickplacecountertostove-pretrain-human.tar",
  '--archive', "PickPlaceDrawerToCounter=$source\pickplacedrawertocounter-pretrain-human.tar",
  '--archive', "PickPlaceSinkToCounter=$source\pickplacesinktocounter-pretrain-human.tar",
  '--archive', "PickPlaceToasterToCounter=$source\pickplacetoastertocounter-pretrain-human.tar"
)
python -m scripts.pretrained_reuse.freeze_robocasa_pickplace_sample_manifest `
  --audit $audit --receipt $receipt --drawer-receipt $drawerReceipt --output $manifestOut
$archiveArgs = @($archives)
python -m scripts.pretrained_reuse.prepare_robocasa_samples `
  @archiveArgs `
  --split-manifest $manifestOut --output "$out\samples" --disable-stage-labels
python -m scripts.pretrained_reuse.cache_robocasa_frozen_features `
  --samples "$out\samples" @archiveArgs `
  --dino-model 'C:\CodexArtifacts\pretrained-reuse-r1\dinov2-small-audit-01\model' `
  --text-model 'C:\CodexArtifacts\pretrained-reuse-r2-local\models\text-minilm-en' `
  --output "$out\frozen-features" --device cuda --batch-size 32
python -m scripts.pretrained_reuse.fit_robocasa_pickplace_gripper_decision `
  --samples "$out\samples" --features "$out\frozen-features" `
  --output 'C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-pickplace-gripper-decision-20261201-attempt-03\decision-readouts-gripper-excluded-v3'
```

The four `--archive` arguments are expanded identically for sample preparation
and feature extraction. The v1/v2/v3 run records
and their `linear-readouts.npz`, per-row probabilities, and metadata are kept
in their respective external attempt directories. A separate post-hoc
`train-metrics.json` was computed from the saved v3 coefficients without
refitting; SHA-256 is recorded in the machine manifest.

| Run | Source commit | Run metadata SHA-256 | Validation predictions SHA-256 | Result |
|---|---|---|---|---|
| Route screen v1 | `110f0d99062fb6374122b46adc7d90150ab0630e` | `e84744db68911c569530a426ce92c8c2e1778e76151d36d0dcc602b586dae770` | `515c753804320195e2e71adc972c2d831521d1f105bebe6120936ebc2c3bd631` | Found strong state-only result; shortcut hypothesis raised |
| State shortcut v2 | `e5d55813fef045afe78df0e00a11bc84f9b12969` | `432b6e6f6c15444dfe11b852528de3f31d56e53bb237b17b947298babb2ad19d` | `fe511db4cbeb24b15c076c526ea1d8d1bf63c57a30d91c5180914f9d46938782` | Confirmed gripper-position shortcut |
| Gripper-excluded v3 | `39b430c1da72394ba16dd116ace6032f7fe3a34b` | `b155e611b41a3979fe983de174356940df491531bf2b75ccf6699cbf87653616` | `f0f6a20a7803db218077aaa07fbe641bc4ca49ec3c2f6f2e93e6a06933d5f4d0` | Video adds accuracy but overfits and harms calibration |

All runs use the same 3,958 sample records and frozen feature cache. Sample
records SHA-256 is
`3989b484052990f43c67aad66ec28ef446de2f082fd8cd7449d10da53a8127e6`; the
frozen feature file SHA-256 is
`aceb8a2fae5ec5b4fd3afee2f0699006bd77d088cc34af8ecdb2f7c0ab43aa57`. The
feature cache contains 5,230 unique DINO frames and 69 unique instruction
embeddings. It loaded both encoders strictly with zero trainable encoder
parameters. Feature extraction used the local RTX 3080 Laptop GPU for 73.1 s;
measured peak allocated VRAM was 362,429,952 bytes. The three linear readout
runs used CPU only (about 4.8 s for v3). No cloud compute or paid resources
were used.

The first v1 invocation hit an implementation indexing error while constructing
per-task metrics. It terminated before creating an output directory or saving
readouts. The indexing fix was committed as `110f0d99`; the successful rerun is
the v1 record above. No failed output was reused.

## Decision and next data gate

This candidate does not justify multi-branch output losses, cross-attention,
PCGrad, or an LSTM/xLSTM change. The data currently asks a same-time command
reproduction question with a direct current-gripper shortcut, while visual
features are severely overfit. Keep the result as a warning about label/input
alignment. Do not tune weight decay or select a route on this exposed
validation. Before any further fit, define and test a genuinely predictive
future-action target, retain scene-group separation, and expand independent
training groups and prompt/task diversity. Then compare task-only, non-gripper
state, visual, and combined controls with a new untouched evaluation cohort.

This is not a product Teacher, does not satisfy any four-modality or 95–98%
quality objective, and cannot be promoted as general Decision quality.
