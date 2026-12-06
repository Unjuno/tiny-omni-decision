# Native Path A readiness reconciliation — 2026-12-06

## Purpose and scope

This follow-up corrects the latest data-admission recheck's factual statement
that the common task binding and attention/LSTM Path A fit had not yet been
completed. It keeps the historical recheck unchanged and does not authorize a
new fit. It also reconciles existing data interventions against their run
receipts. No model was loaded, no exposed validation set was re-evaluated, and
sealed audit data was not read.

## What the pinned evidence establishes

The read-only audit verified the frozen common-corpus, query-feature cache and
replay, attention and LSTM fits, long-budget attention run, data-intervention
receipts, and the historical pipeline audit. The full result is stored at
`D:\CodexArtifacts\pretrained-reuse-r2\native-training-readiness-20261206-attempt-09\result.json`
(SHA-256 `7364854238ad1ff29ae6759b7943c3870d48460350990c7f3f6f6f8b59cd7594`).

| Evidence | Observed result | Interpretation |
|---|---|---|
| Frozen task corpus | 100,580 train / 24,346 exposed-validation questions; 24,950 question/candidate pairs | Existing common Path A task contract and feature binding are present. |
| Feature binding/replay | 22,328 reused pairs + 2,622 independently cached/replayed pairs; replay max absolute error 0 | Text-query cache is already bound to the common task inventory. |
| Attention readout | 2,048 updates; selected step 1,792; macro Accuracy 0.3071, NLL 1.6865 | Existing fit; development validation was exposed. |
| LSTM readout | 2,048 updates; selected step 1,536; macro Accuracy 0.3019, NLL 1.6967 | Existing fit; it did not beat the attention baseline. |
| Long-budget attention | 32,768 updates / 262,144 presented examples; 6,656 unique questions, 255,488 repeats, 3,114 unique assets | Only 6.62% of the 100,580 train questions were consumed uniquely; this supports a coverage concern, not a guarantee that more data improves quality. |
| Prior data audit | 124,926 label/question-target associations checked; no conflicting labels; zero optimizer updates | Existing pipeline review found support/coverage and preprocessing limitations, not a demonstrated generalized label-noise rate. |

The sampler's video subset had only 512 unique questions among the 6,656 unique
questions and presented those video questions 65,536 times. This is a concrete
reason not to infer temporal-representation limits from the long run alone.

## Unique-coverage interventions already completed

The earlier report's recommendation to “increase unique coverage before
another fit” was incomplete: this exact intervention was already compared at
both 2,048 and 32,768 updates. The pinned report is
[`R2_NATIVE_COVERAGE_RESULTS_20261016.md`](R2_NATIVE_COVERAGE_RESULTS_20261016.md),
with machine-readable result
[`R2_NATIVE_COVERAGE_RESULTS_20261016.json`](R2_NATIVE_COVERAGE_RESULTS_20261016.json)
(SHA-256 `113392d2841c5927be4d640370c1eb61d68d17356b4cf35c6e01e041d2062485`).
Long-run repeat and fresh receipts were independently checked under
`C:\CodexArtifacts\pretrained-reuse-r2`.

| Matched condition | Unique questions | Macro Accuracy / NLL | Per-modality Accuracy (Text / Image / Audio / Video) |
|---|---:|---:|---|
| 2,048-step repeat | 6,656 | 0.3451 / 1.6206 | 0.2113 / 0.2905 / 0.5449 / 0.3750 |
| 2,048-step fresh non-video coverage | 12,800 | 0.3439 / 1.6057 | 0.2107 / 0.3154 / 0.5630 / 0.3275 |
| 32,768-step repeat, selected step 8,192 | 6,656 | 0.3742 / 1.6302 | 0.2160 / 0.3540 / 0.6246 / 0.3375 |
| 32,768-step fresh non-video coverage, selected step 8,192 | 12,800 | 0.3638 / 1.6591 | 0.2191 / 0.3608 / 0.5665 / 0.3475 |

The 2,048-step fresh pool added 2,048 unique Text, Image, and Audio questions
each, and **zero** Video questions. Macro NLL improved by 0.0148, but macro
Accuracy declined by 0.12 percentage points and Video Accuracy declined by
4.75 points. At the longer selected checkpoint, fresh coverage had lower macro
Accuracy and worse macro NLL than repeat, with Audio down 5.80 points. The
long-run terminal checkpoints showed rising Accuracy alongside severe NLL and
calibration deterioration, so terminal Accuracy is not a data-quality win.
These are matched, single-seed, exposed-development comparisons, not blind
evidence. They show that adding unique non-video examples is insufficient for
the video weakness and can shift the modality trade-off.

A separate CLEVRER video-only experiment already expanded train coverage from
256 to 768 scenes. Its selected pooled Accuracy rose 7.03 points and NLL fell
0.0508 on the same 256-scene/512-question development set, driven mainly by
static descriptive questions; the temporal Accuracy interval included zero.
That validation had been used for selection and normalized templates overlap
across scenes. See
[`CLEVRER_UNIQUE_COVERAGE_V2_RESULTS.md`](CLEVRER_UNIQUE_COVERAGE_V2_RESULTS.md).
The official-train inventory found 7,163/10,000 scene IDs across scanned
artifacts, but the remaining 2,837 are only an upper bound: historical exposure
is incomplete and prior unseen candidate scenes have already been used. It
explicitly does not authorize another CLEVRER fit or establish a fresh
evaluation pool; see
[`R2_CLEVRER_TRAIN_SCENE_EXPOSURE_INVENTORY_20261104.md`](R2_CLEVRER_TRAIN_SCENE_EXPOSURE_INVENTORY_20261104.md).

## What the data interventions did and did not show

Two already completed, 32,768-update runs used the same exposed validation and
are reconciled here from their exact run receipts and previously published
comparison JSON. They are historical development evidence, not blind results.

| Intervention | Selected checkpoint | Candidate macro Accuracy / NLL | Matched control macro Accuracy / NLL | Data lesson |
|---|---:|---:|---:|---|
| Positive support: 292 unique positive examples substituted for unsupported/negative train rows | 4,096 | 0.3184 / 1.6787 | 0.3742 / 1.6302 at step 8,192 | Some rare non-speech balanced accuracy improved, but macro quality declined. Missing bell train positives and zero water-tap validation positives remained; unsupported class coverage cannot be repaired by repeating examples. Not retained. |
| Full-field-of-view image preprocessing | 12,288 | 0.3876 / 1.6735 | 0.3742 / 1.6302 at step 8,192 | Mean visual Accuracy improved, but Audio Accuracy fell 3.10 percentage points and macro NLL worsened. Not retained. |

These results argue for measuring source/task coverage, positive and negative
support, and modality-specific trade-offs together. They do not establish that
the data is the sole bottleneck, nor justify adding a branch, loss, or fusion
layer yet. In particular, existing modality-specific examples do not provide
a source-held-out task in which audio and video jointly determine the same
answer. Modality-specific output losses or cross-attention cannot be validated
as complementary without such paired examples and input-swap/ablation checks.

## Corrected remaining gates

The following are still real gates; completed Path A work should not be listed
as missing again:

1. Admit a rights-cleared, source-held-out task with truly paired audio/video
observations and labels that require testing both inputs.
2. Verify independent grouped validation and adequate positive/negative support
for every chosen target. Do not treat repetition as added support.
3. Do not repeat the completed non-video fresh-pool intervention. Any further
   coverage fit needs newly proven, unexposed video scenes (or another admitted
   task), plus independent group-held-out validation; log unique
   examples/assets and bucket exhaustion, not just optimizer updates.
4. Resolve pretraining overlap and keep a final untouched audit sealed.
5. Only after these pass, compare the fixed Path A baseline with a small
multi-output or gated-fusion candidate on identical groups, and report per-task
and per-modality metrics plus input-replacement controls.

Snapshot Serengeti remains a separate image-only data-quality effort. Its
fit-only expert joins are sparse/selected and do not establish broad label
quality; human image adjudication and source overlap remain open. The current
work does not change that admission status or its frozen cohorts.

## Execution and integrity

- Source commit: `2a0664a3` (`fix: pin native long-budget receipt hash`).
- Command: `python -m scripts.native_training_readiness --output D:\CodexArtifacts\pretrained-reuse-r2\native-training-readiness-20261206-attempt-09`.
- Result: `PASS_READINESS_AUDIT_TRAINING_NOT_ADMITTED`; CPU-only audit took
  20.668 seconds. No GPU, training, cloud, model weights, calibration payload,
  validation predictions, or sealed audit were loaded.
- An earlier audit attempt exposed a mistyped pinned SHA-256 for the long-run
  receipt. It failed closed before writing a result. The actual local receipt
  was hashed read-only, the pin was corrected and committed, and attempt-09
  passed. Failed empty output directories were preserved.
- Historical reports, datasets, artifacts, worktrees, PRs, and checkpoints
  were not modified. No product promotion or shared-Lens experiment occurred.
