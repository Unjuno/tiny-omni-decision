# RoboCasa SteamInMicrowave fresh-group split audit — 2026-12-06

## Decision

Retain this as a **candidate development source** for a narrow video/state/text
temporal-decision experiment. The group-disjoint split is constructible, but
the source is not evidence for a general multimodal decision model: it is one
simulated kitchen task family, has no paired audio input, and its primary
transition target is a proxy derived from gripper action state. Do not use it
to claim broad modality quality or to justify a larger architecture by itself.

No model was trained, no video payload was opened or decoded, and no GPU was
used for this audit.

## Pinned source and local artifact

- Upstream: [`robocasa/robocasa` at `e1e5355827e76b937255d252d053017e9a225bbd`](https://github.com/robocasa/robocasa/tree/e1e5355827e76b937255d252d053017e9a225bbd)
- The pinned upstream README identifies assets and datasets as CC BY 4.0; the
  code is MIT licensed. Preserve attribution and any third-party asset notices.
- Downloaded only the `pretrain/composite/SteamInMicrowave/20250714` LeRobot
  archive, from the training split. The target/evaluation split was not
  requested or accessed.
- Archive SHA-256:
  `3cd50388e7f37a32806ac25d5b7bff1414033868db47d7bedadcfaf04edbe8f4`
- Archive size: 387,635,200 bytes.
- External artifact directory:
  `C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-steam-in-microwave-pretrain-20261206-attempt-01`
- Split manifest:
  `fresh-group-split-seed17.json` in that directory.
- The audit read metadata, parquet state/action arrays, and group identifiers;
  it did not read video bytes, decode frames, or access any sealed/target split.

## Integrity and provenance checks

The archive contains 102 episodes, 92,064 rows at 20 Hz, 17 exact instruction
strings, and 306 listed camera-video files. All 102 parquet row counts match
the episode manifest; frame indices are contiguous, timestamps are finite and
strictly increasing, and the audited action values are finite. The 306 video
files were listed only, not opened.

The source metadata maps action index 11 to `gripper_close`. For a descriptive
support check, the audit compared its sign at non-overlapping frame queries
`q` and `q+20` (a one-second horizon), excluding zero-valued endpoints. Across
all 99 layout/style groups this produced 4,548 valid query windows, 510 sign
changes, and 4,038 unchanged signs. This is only a deterministic label-support
count; it does not establish that the label is a useful or visually inferable
decision target.

## Leakage screen and fixed candidate split

Group identity is `layout_id:style_id`. The candidate archive has 99 such
groups (43 layout IDs and 45 style IDs). Comparing identity fields only with
the previous PickPlace source records found eight groups overlapping prior
training and eight overlapping prior validation. No old validation labels,
metrics, or predictions were read. All 16 overlapping groups were excluded.

The remaining 83 fresh groups contain all 17 exact instruction strings. Some
layout/style groups contain episodes with different ingredient instructions,
so independently stratifying rows by instruction would split a group. The
fixed seed-17 procedure therefore assigns whole groups: a deterministic greedy
set-cover puts every instruction in validation while retaining at least one
fresh training group for every instruction. It assigns 15 groups (17 episodes)
to validation and the remaining 68 groups to training. Cross-split group
overlap is zero.

| Split | Groups | Episodes | Query windows | Positive transitions | Unchanged |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 68 | 68 | 3,045 | 340 | 2,705 |
| Validation | 15 | 17 | 731 | 85 | 646 |

Sample-ID order hashes are recorded in the external split manifest. Since
this is a candidate development split assembled from a single source, it is
not a blind audit set and should not be repeatedly described as independent
from all prior model development without checking the full experiment ledger.

## Data-quality limits and next gate

- The source has many frames but only 83 fresh layout/style groups after the
  prior-split exclusion. Frames are not independent examples.
- All examples share one high-level task family; instruction variants mostly
  replace the food item. It tests within-family transfer, not broad reasoning.
- The same exact task instructions intentionally occur in both train and
  validation so temporal dynamics can be compared on held-out scene groups.
  This is not a prompt-held-out or language-generalization split; the
  instruction-ID baseline makes the effect visible rather than hiding it.
- The transition label comes from a low-level action channel. Before fitting,
  verify the sign convention against the upstream dataset implementation and
  manually inspect a small, predeclared set of decoded training clips only if
  the storage/GPU budget permits. Do not tune against validation by changing
  the target definition.
- The archive includes video paths and proprioception/action, plus language
  instructions, but there is no paired audio. It cannot test audio/video
  fusion, output-branch specialization across speech/drawing/motion, or
  multimodal complementarity.
- The 731 validation windows come from 15 groups. Report group-level
  uncertainty and keep every episode from a group on one side of the split.
- Before a model fit, finish the pinned checkpoint/license/runtime audit (R1),
  verify the actual visual/state feature path, and pre-register the task,
  losses, comparison baselines, and group-level metrics. If these checks fail,
  retain this as a data-screen result and continue source discovery rather than
  expanding the model.

## Annotation semantics and real-input feature smoke

The [official RoboCasa subtask documentation](https://robocasa.ai/docs/build/html/use_cases/subtask_annotations.html)
says `annotation.human.subtask_name`
marks the skill being performed at each frame; its segments are derived from
privileged simulator state and are reproducible. This supports using it as a
future-stage label for an internal representation probe, but it is not a
human-rated task-success outcome and is not an approved RoboCasa leaderboard
target. The task is defined as: given the previous 1.0 seconds of video and
proprioception ending at frame `q`, predict the `subtask_name` at `q+20` (20 Hz).
The auxiliary target is whether `action.gripper_close` changes sign between
`q` and `q+20`. Both are option-classification outputs with separate losses.

A train-only manual check of episode 0 found the first `58 -> 59` subtask label
change at frames 220/221. A contact sheet showed the robot still interacting
with the sink object around frame 240; the annotation identifies the active
next skill boundary, not completion of the entire high-level task. The sample
does not establish visual predictability or prove the annotation is erroneous.
The future endpoint is kept strictly out of the model input: the video history
ends at `q`, and state features are sampled only at those history frames.

The exact pinned VideoPrism-B implementation was run against one real,
training-only RoboCasa camera clip on CPU. At episode 0, query frame 220, the
input indices were `[200, 203, 206, 209, 211, 214, 217, 220]`; resize-short-side
and center-crop preprocessing produced `[1, 8, 288, 288, 3]`. The forward
returned finite `[1, 2048, 768]` tokens and a finite `[768]` spatially pooled
feature in 9.03 seconds including startup. The checkpoint hash and feature
hash are recorded in
`C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-videoprism-cpu-smoke-20261206-attempt-01\result.json`.
This verifies the actual frozen feature path for one input, not task quality or
full-corpus throughput.

The new extraction CLI
`scripts/extract_robocasa_frozen_videoprism_features.py` binds to the frozen
split and the pinned model/source hashes, verifies cross-split scene and media
identities, preserves temporal per-frame features `[N, 8, 768]`, stores
proprioception `[N, 8, 16]`, and writes targets for both outputs. CPU tests
cover causal frame selection, immutable group membership, sample ordering, and
future-target separation. Full feature extraction completed in a CPU-only
separate attempt directory. It did not modify the RoboCasa archive, model
checkpoint, or earlier audit attempt. The extractor checked frozen sample
order and source hashes before writing its cache.

## Registered shared-latent Decision comparison

To test the user's output-branch idea with targets this dataset can support,
the pre-registered CPU readout comparison has two branches from a shared
video/state latent: six-way next-subtask prediction and binary future gripper
transition prediction. Each branch has its own cross-entropy loss; the
multitask candidate sums them with equal weight. The run also records the cosine
between each loss gradient at the shared latent, so a negative value is direct
evidence of local gradient conflict on the fixed train diagnostic batch.

Fusion candidates keep the frozen VideoPrism encoder fixed and compare
VideoPrism-only and proprioception-only LSTMs, simple feature concatenation
plus LSTM, and bidirectional video-to-state/state-to-video cross-attention plus
LSTM. An instruction-ID-plus-progress model and a train class-prior predictor
measure how much the task and label distribution can solve without visual
features. Every readout uses the same validation macro-NLL selection rule;
these metrics are development evidence, not a blind audit.

An additional diagnostic extracts the annotated subtask at `q` and fits a
Laplace-smoothed train transition table to predict the label at `q+20`. This
uses a privileged annotation that a deployed model would not receive, so it is
explicitly excluded from the product-input candidates. Its purpose is to
measure how much of the validation score can be explained by label persistence
alone; the feature-based models must be interpreted against this reference.

This can test whether a distinct auxiliary movement objective changes a
shared representation for a simulated video-and-state task. It cannot test
speech, drawing, image inputs, natural-language generalization, real-world
movement, or broad multimodal decision quality because the admitted source has
no paired audio or human-rated task-success labels. A successful
cross-attention result would justify only this narrow temporal task, not the
full proposed multimodal architecture.

## Measured frozen-feature result

The pinned VideoPrism checkpoint processed all 3,045 train and 731 validation
windows on CPU in 4,267.426 seconds (71.12 minutes). It produced finite
`[N,8,768]` frame features and `[N,8,16]` state windows. The feature cache is
87,668,396 bytes, SHA-256
`bcef0a745a5e0047b2f21159d36fa5b9ba0605d942335394a88b2f3b66df9f07`.
The extraction metadata confirms train/validation order hashes match the
frozen split, cross-split layout/style overlap is zero, and cross-split video
SHA overlap is zero. It read no sealed or target split and updated no encoder
parameters.

The CPU readout experiment used seed 17, AdamW at 0.001, batch 64, maximum 120
epochs, patience 12, and validation macro-NLL checkpoint selection. All
variants used the same feature cache and train/validation IDs. Results below
are validation results for six future subtask classes; the macro metrics
weight classes equally, while Accuracy/NLL/Brier are sample-weighted.

| Candidate | Selected epoch | Accuracy | Balanced Acc. | NLL | Macro NLL | Brier | Macro Brier | ECE-15 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Instruction ID + progress² | 40 | 79.62% | 77.98% | 0.461 | 0.482 | 0.284 | 0.303 | 0.029 |
| Proprioception-only LSTM | 12 | 83.31% | 79.01% | 0.411 | 0.505 | 0.237 | 0.301 | 0.040 |
| VideoPrism-only LSTM | 8 | 82.76% | 73.84% | 0.459 | 0.542 | 0.247 | 0.324 | 0.060 |
| Feature concatenation + LSTM | 3 | 87.28% | 77.71% | 0.329 | 0.456 | 0.179 | 0.261 | 0.018 |
| Bidirectional cross-attention + LSTM, stage loss | 4 | 85.23% | 83.90% | 0.397 | 0.458 | 0.216 | 0.255 | 0.024 |
| Same cross-attention, stage + gripper losses | 12 | 87.69% | 86.72% | 0.394 | 0.426 | 0.188 | 0.216 | 0.070 |
| Train class prior | — | 24.35% | 16.67% | 1.645 | 2.055 | 0.797 | 0.869 | 0.005 |
| Current-label transition diagnostic¹ | — | 86.46% | 72.06% | 0.421 | 0.687 | 0.233 | 0.441 | 0.012 |

¹ The transition diagnostic reads the annotated stage at `q`; it is privileged
and is not a product-input baseline. The feature models have no such label
input. Its high sample accuracy shows that stage persistence is a strong
property of this target and should temper claims about video understanding.

² The progress fraction is calculated as `q / (actual_episode_length - 1)`.
That denominator is only known after the recorded episode ends, so this row is
an offline oracle/reference and must not be presented as an online deployable
baseline. The measured video/state candidates do not consume this progress
fraction.

The selected multitask cross-attention checkpoint is the best of these
readouts on validation macro-NLL and balanced Accuracy. Its raw Accuracy is
0.41 percentage points above simple concatenation, but cross-attention alone
does not beat concatenation: stage-only cross-attention is 2.05 points lower
in Accuracy and has nearly identical macro-NLL (0.458 vs 0.456). The auxiliary
objective changes that result: relative to stage-only cross-attention, the
multitask variant has +2.49 points Accuracy, +2.82 points balanced Accuracy,
0.032 lower macro-NLL, and 0.039 lower macro-Brier. Its ECE is worse (0.070
vs 0.024). The shared-latent gradient cosine was `+0.00369` on the fixed
128-example train diagnostic batch: near orthogonal and not evidence of a
strong conflict or strong alignment.

Group-paired bootstrap used 2,000 resamples of the 15 validation
layout/style groups (seed 17, percentile 95% interval). For Accuracy, the
stage-only cross-attention difference was +2.42 points vs video-only
(`[-1.67,+6.31]`) and +1.84 points vs state-only (`[-2.30,+5.15]`). The
multitask-vs-stage-only difference was +2.49 points (`[-0.73,+6.24]`). Each
interval includes zero. Stage-only cross-attention was -1.28 points against
the privileged persistence diagnostic (`[-5.62,+2.33]`). These small-sample,
validation-selected comparisons are uncertain, not a blind confirmation.

| Future stage ID | Validation count | Multitask Accuracy | NLL | Brier |
|---:|---:|---:|---:|---:|
| 58 | 186 | 86.02% | 0.457 | 0.201 |
| 59 | 131 | 75.57% | 0.873 | 0.387 |
| 60 | 14 | 85.71% | 0.571 | 0.322 |
| 61 | 178 | 94.38% | 0.182 | 0.097 |
| 62 | 87 | 81.61% | 0.330 | 0.228 |
| 63 | 135 | 97.04% | 0.143 | 0.060 |

Stage 60 has only 14 validation examples. The auxiliary gripper branch reached
90.01% Accuracy, 0.218 NLL, 0.141 Brier, and 0.033 ECE-15 on 731 examples
(85 positive transitions); its high Accuracy partly reflects the 646 negative
examples. This is a future event-prediction result, not action-generation
quality.

The largest selected readout has 135,528 trainable parameters and a 551,394
byte checkpoint. Including frozen VideoPrism-B gives 114,500,712 resident
parameters. The encoder and projector remained frozen; all training/evaluation
used CPU. The readout comparison took 64.223 seconds. No paid compute was
used. Host snapshot: Intel processor family/model reported by Windows as
`Intel64 Family 6 Model 154`, 20 logical CPUs, 32 GiB RAM; 8.9 GB available at
the later measurement. PyTorch 2.6.0+cu124 ran with the CPU device, NumPy 2.4.6,
PyArrow 25.0.1, and PyAV 18.1.0. The isolated VideoPrism worker used its pinned
JAX/Flax runtime on CPU.

There is visible overfitting. For the selected candidates, final training
Accuracy reached 97.50% (concat), 97.14% (stage-only cross-attention), and
97.93% (multitask), with final train NLL 0.062, 0.079, and 0.054. After their
best macro-NLL epochs, early stopping ran 15, 16, and 24 epochs respectively;
final validation macro-NLL rose to 0.474, 0.550, and 0.691. The selected
checkpoints were retained separately and were not overwritten by final
weights. Accuracy at the final epoch can be higher while the selected
probabilities are better calibrated under the fixed macro-NLL rule.

### Reproduction and CI

The config SHA-256 is
`37c3398c87ca8dd9c8c39ef24fd46b0cf1a96162e8f8005978571d31d5ce11e3`; the
feature metadata SHA-256 is
`8c42f84343ea9c0688d9f0770d456ae349afacc3e2a5b4dbf95eca296d9e994e`; and the
stage-persistence sidecar SHA-256 is
`c47ba20557cd7480bab136273a898766688bf948d6f80801024e5bc8af3fbf35`. Training
run metadata SHA-256 is
`9b1a1dde0e5690491efdf4e4d4d869a6d1eaf7e1131258db4ee3235a25f44cdb5`.
The sidecar preflight first correctly failed because the initial feature
extractor version omitted episode lengths. A separate sidecar attempt added
that metadata without changing the feature cache, and the repeated preflight
passed sample order, source hash, future-target alignment, and frame-boundary
checks.

The first pushed commit's CI `Test` job failed at collection because the
normal CI extra installs no PyTorch, while this model test imported it
unconditionally. The test now uses `pytest.importorskip("torch")`, keeping
model-specific tests outside minimal CI. At the time of the fix, the whole
local suite passed with **2,953 passed, 11 skipped**. The fix commit
`6c3167a3f24d2d569a96a3e38c9b4543f271a600` subsequently passed its hosted CI
`test` job (run [47670427422](https://github.com/Unjuno/tiny-omni-decision/actions/runs/47670427422/job/146148009080)).
The later full local suite on the current continuation branch passed with
3,028 passed and 11 skipped; Ruff also passed. This resolves the earlier
pending-CI note only, and does not change the experiment's single-source,
small-group or validation-selection limitations.

External artifacts are preserved under
`C:\CodexArtifacts\pretrained-reuse-r2-local\`:

- `robocasa-videoprism-temporal-features-20261206-attempt-02/`
- `robocasa-stage-persistence-20261207-attempt-02/`
- `robocasa-temporal-decision-readouts-20261207-attempt-01/`

This result is a narrow simulated video/state temporal Decision probe. It is
not a quality pass for the desired text/image/audio/video model, and does not
reach the 95–98% aspiration on a broad task battery. The evidence favors
keeping the two-loss shared-latent cross-attention candidate for a future
source-diverse replication, but the small group bootstrap, ECE increase,
stage persistence, rare class, and single seed do not justify architecture
promotion or more capacity. Next, improve source and task diversity before
spending compute on wider model searches.

## Reproduction records

External audit scripts and outputs are in the artifact directory above:

- `audit_train_archive_v2.py` / `metadata-audit-v2.json`
- `build_fresh_split.py` / `fresh-group-split-seed17.json`
- `download-receipt.json`

The first split-builder attempt correctly failed when it discovered that some
groups contain multiple instructions. The final builder was changed to select
whole groups with instruction coverage; the resulting manifest asserts both
zero group overlap and train/validation support for every instruction.

## 2026-12-08 TRAIN-only auxiliary-target semantics follow-up

The registered binary auxiliary target compares `sign(action[11])` at `q` and
`q+20`. A concern was that this endpoint comparison might miss an intermediate
command reversal. A separate CPU audit recomputed the full 21-sample command
window for every frozen TRAIN query, without reading validation rows, decoding
media, loading a model, or fitting a checkpoint.

| TRAIN-only check | Result |
|---|---:|
| Frozen query windows / episodes / layout:style groups | 3,045 / 68 / 68 |
| Registered endpoint-positive windows | 340 (11.17%) |
| Windows with any adjacent sign change, including zero | 340 |
| Windows with a nonzero sign reversal after removing zeros | 340 |
| Windows with 0 / 1 / 2 / 3+ adjacent sign changes | 2,705 / 340 / 0 / 0 |
| Endpoint target agreement with either window-event definition | 100% |
| `action[11]` signs over the selected TRAIN episodes | negative / zero / positive counts: 26,531 / 0 / 35,139 |

All 340 positive windows contain exactly one sign change and all 2,705
negative windows contain none. There are no zero-valued `action[11]` samples
in the selected TRAIN episodes, so the two explicit zero-handling conventions
also agree here. This supports the current endpoint target as a faithful label
for **command-sign change in this fixed cohort and 1-second query horizon**.
It does not prove physical gripper-state change, task success, or visual
predictability, and it does not remove the one-task-family / 68-group limits.

The audit used the pinned source archive SHA-256
`3cd50388e7f37a32806ac25d5b7bff1414033868db47d7bedadcfaf04edbe8f4` and
the frozen feature cache SHA-256
`bcef0a745a5e0047b2f21159d36fa5b9ba0605d942335394a88b2f3b66df9f07`. The
TRAIN sample-order hash is
`0ba91cae72e6bf8ee5e3fe90a11555f7645a3c9050717fc7b87e6d1618ab498b`.
Reproduction code is
[`audit_robocasa_gripper_endpoint_targets.py`](../../scripts/pretrained_reuse/audit_robocasa_gripper_endpoint_targets.py);
five focused CPU tests cover endpoint versus interior changes, zero handling,
window bounds, and nonfinite rejection. The aggregate receipt is preserved
outside Git at
`D:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-gripper-endpoint-target-audit-20261208-attempt-01\result.json`.
The focused tests pass; the full local suite reports **3,289 passed, 11
skipped**, and `ruff check .` passes. No media was decoded,
validation/sealed-audit data were not read, and no GPU was used.
