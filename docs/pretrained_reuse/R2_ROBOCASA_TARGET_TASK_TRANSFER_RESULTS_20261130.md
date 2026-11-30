# RoboCasa target-task transfer one-shot — 2026-11-30

## Result and scope

Two previously unused RoboCasa target-human archives were evaluated once with
the already-selected, frozen Path A readouts:

- `PrepareCoffee`: same-task transfer to target kitchens.
- `LoadDishwasher`: task transfer; source training contained related
  `PrepareDishwasher` but no `LoadDishwasher` instruction.

This is human action imitation, not supplied-option selection, calibrated
decision probabilities, robot success, or general Omni quality. Target data
were not used for fitting, normalization, calibration, or checkpoint choice.
The public target archives are now exposed and must not be reused for tuning.
No train/validation/audit labels or features were pooled across these tasks.

## Data quality and admission

The protocol and task roster were fixed before archive acquisition in
[`R2_ROBOCASA_TASK_TRANSFER_ONESHOT_PROTOCOL_20261130.md`](R2_ROBOCASA_TASK_TRANSFER_ONESHOT_PROTOCOL_20261130.md)
and the matching manifest. The pinned source is
`robocasa/robocasa@e1e5355827e76b937255d252d053017e9a225bbd`; its README states
CC BY 4.0 for RoboCasa assets and datasets. Attribution is required. The
publisher's pinned download code supplies share IDs and byte counts but no
per-archive cryptographic digest, so recorded local hashes identify the exact
acquired payload but are not publisher-authenticated checksums.

| Target task | Publisher overview | Retained episodes | 20 Hz rows | Left-camera streams | Target scene groups | Sampled windows |
|---|---:|---:|---:|---:|---:|---:|
| PrepareCoffee | 500 | 514 (+14) | 279,534 | 514 | 10 | 12,166 |
| LoadDishwasher | 500 | 501 (+1) | 369,430 | 501 | 6 | 16,713 |

All 1,015 episodes were retained; no rows were trimmed. Across all episodes,
the audit verified contiguous 20 Hz timestamps, exact equality between each
episode task string and the frame-level instruction passed to the model, finite
12-D action and 16-D state values, unique contiguous episode IDs, and presence
of every required left-agentview stream. All 31,924 sampled unique frames
decoded and produced finite frozen features. The 28,879 sample IDs are unique.

The target scene keys are disjoint from the 285 source pretraining scene groups.
Exact SHA-256 matches of compressed left-camera video streams against all 315
source streams: zero. Exact target-video matches between the two new tasks:
zero. This byte-level check does not rule out re-encoded or near-duplicate
content. The new target scene keys do overlap the already-opened PickPlace
target: all 10 PrepareCoffee groups and all 6 LoadDishwasher groups. Therefore
these are not blind audits or novel target-kitchen groups relative to that
earlier evaluation. The tasks were kept separate; no cross-task cluster
independence is claimed.

The sampled PrepareCoffee instruction matches one source-training instruction.
LoadDishwasher has no exact or normalized instruction overlap with source
training. Instructions are task labels and are not independent question
examples.

### Action-label limitations

Both targets are demonstrator actions, not independently adjudicated “correct”
actions or measured task-completion outcomes. The action target is structurally
degenerate in places: PrepareCoffee has five constant action channels (four
always zero and one always −1); LoadDishwasher has one always-zero channel,
three channels that are zero in at least 95.5% of frames, and two channels
whose values are always at the ±1 boundary. This makes raw aggregate action MAE
easy to distort and means the task is not a clean general-purpose Decision
benchmark. All dimensions were retained and channel-wise metrics are present in
the external prediction/evaluation artifact; no target rows were removed.

### Post-hoc label-distribution diagnostic

After the fixed evaluation was complete, a CPU-only script read the saved
prediction JSONL once and checked its SHA-256 against the immutable evaluation
receipt. It did not load a model, run inference, fit, select, or change an
experiment. These already-exposed target labels are used here only to describe
data quality, never for tuning. The aggregate output is
[`R2_ROBOCASA_TARGET_LABEL_QUALITY_20261130.json`](R2_ROBOCASA_TARGET_LABEL_QUALITY_20261130.json)
(SHA-256 `fb7112df51ee125c1e07db3941dd08060655428673cedd727936e03d2af5d9bb`);
the source prediction hash remains
`8969588ee65a6bcb79986ea4584f8cd85af7d874574753024b37b2db346d53d3`.

| Task | Windows / episodes / scenes | Constant action dimensions | Dimensions with >=97% near-zero labels | Dimensions always at abs(action) >=0.999 | Adjacent sampled pairs within episodes; all-12-dim identical |
|---|---:|---:|---:|---:|---:|
| PrepareCoffee | 12,166 / 514 / 10 | 5 of 12 | 4 of 12 | 2 of 12 | 11,652; 99 (0.85%) |
| LoadDishwasher | 16,713 / 501 / 6 | 1 of 12 | 4 of 12 | 2 of 12 | 16,212; 1 (0.006%) |

Equal-weighting the 12 channels changes the apparent difficulty relative to
the pooled raw MAE. Against the same source-train global-mean action baseline,
the selected action-only model improves per-channel MAE on 6/12 PrepareCoffee
channels and 5/12 LoadDishwasher channels (one channel is effectively tied in
each task). Large per-channel errors are concentrated in a few dimensions;
the two always-boundary LoadDishwasher channels are not constant channels.
Consecutive sampled windows are separated by 20 frames, but remain within the
same 514/501 episodes and 10/6 scenes; they are not independent observations.
This reinforces reporting per-channel and scene-level data diagnostics
alongside window-level scores. It does not supply independent task-success or
adjudicated Decision labels.

## Frozen evaluation

- Source run: seed 17, scene-split hash
  `439eede7bc72f36dd08bdb81da30a50284f18cc535f152dafc82602127797228`.
- Readouts: source-selected `cross_attention_action_only` (epoch 22) and
  `cross_attention_multitask` (epoch 25). Their checkpoint SHA-256 values are
  `123b8ebdea101c5a2223c7758433342866bdfd38fe6b30a76dec829d4f96967f` and
  `790184eaf6191541f0630ac9bb3cf08bff71b82c10fea36c37d82f9f9ffeae24`.
  Exact strict load passed; both readouts had zero trainable parameters.
- Frozen encoders: DINOv2-small (22,056,576 parameters) and MiniLM-L3
  (17,389,824 parameters), for 39,446,400 frozen encoder parameters. The
  multi-task readout has 736,320 parameters. This is a video/state/text
  research baseline, not a four-modality product package.
- Context and target: left-agentview at `query-60, query-40, query-20, query`
  (1 Hz history from the 20 Hz stream), action at query, future state at
  `query+20` frames.
- Statistics: exact source-training-only means and standard deviations; target
  values did not update normalization.
- Controls: multi-task full, zero-video, zero-state, zero-text; action-only
  full; plus a fixed source-training global-mean action baseline. No stage
  labels or target-derived options were used.
- Primary metric: per-task action MAE, with RMSE and source-normalized MAE.
  Future-state metrics are reported only for the readout trained for that
  output. Paired scene bootstrap used 10,000 resamples, seed 17, percentile
  95% intervals. Intervals are descriptive, especially with only six
  LoadDishwasher scene groups.

### Action prediction

Raw MAE (lower is better):

| Task | Source-train mean | Action-only full | Multi-task full | Multi-task zero-video | Multi-task zero-state | Multi-task zero-text |
|---|---:|---:|---:|---:|---:|---:|
| PrepareCoffee (12,166 windows / 10 scenes) | 0.12930 | 0.05459 | **0.05337** | 0.05447 | 0.12838 | 0.05956 |
| LoadDishwasher (16,713 windows / 6 scenes) | 0.17840 | 0.12906 | 0.13102 | **0.12424** | 0.20170 | 0.13276 |

Source-normalized MAE:

| Task | Source-train mean | Action-only full | Multi-task full | Multi-task zero-video | Multi-task zero-state | Multi-task zero-text |
|---|---:|---:|---:|---:|---:|---:|
| PrepareCoffee | 0.27357 | **0.18529** | 0.19007 | 0.19112 | 0.28532 | 0.20597 |
| LoadDishwasher | 0.55700 | 0.53171 | 0.52675 | **0.50922** | 0.66319 | 0.52243 |

The two readouts trade places slightly: multi-task is lower on PrepareCoffee;
action-only is lower on LoadDishwasher. Both beat the source-global-mean
baseline in raw MAE. This does not establish that the auxiliary losses improve
general Decision quality.

### Future-state prediction and modality controls

Only the multi-task readout has a trained future-state output:

| Task | Full MAE | Zero-video MAE | Zero-state MAE | Zero-text MAE |
|---|---:|---:|---:|---:|
| PrepareCoffee | **0.08751** | 0.09917 | 0.34867 | 0.09371 |
| LoadDishwasher | **0.11983** | 0.12688 | 0.34595 | 0.13020 |

For action MAE, the scene-paired contrast is `control − full`; positive values
favor full input:

| Task | Control | Mean scene difference | Descriptive 95% interval | Scene groups |
|---|---|---:|---:|---:|
| PrepareCoffee | Zero video | +0.00108 | [+0.00070, +0.00141] | 10 |
| PrepareCoffee | Zero state | +0.07497 | [+0.07385, +0.07607] | 10 |
| PrepareCoffee | Zero text | +0.00622 | [+0.00560, +0.00684] | 10 |
| LoadDishwasher | Zero video | −0.00665 | [−0.00727, −0.00585] | 6 |
| LoadDishwasher | Zero state | +0.07060 | [+0.06511, +0.07595] | 6 |
| LoadDishwasher | Zero text | +0.00161 | [+0.00065, +0.00248] | 6 |

State removal strongly raises action and future-state error on both tasks. Video
removal slightly raises action error on PrepareCoffee but lowers action error
on the unseen LoadDishwasher task. In contrast, video removal raises
future-state error on both tasks. This is evidence that the frozen features
contain information useful for forecasting, but that the tested readout does
not reliably use video to improve the immediate action target. Text ablations
have small task-dependent effects. Since target scene keys overlap prior target
evaluation and these are behavior labels, the bootstrap does not turn this
into an independent population guarantee.

## Execution and artifacts

- Protocol was pushed before data acquisition in commit `f3811120` on
  `codex/r2-data-quality-priority-20261130`.
- Evaluation used that checkout plus the audited runner whose SHA-256 is
  `519d245f841496037502ac0191fb728fbc1af9137f9a22b243f0e7d6758e5671`;
  source changes are committed with this report. The audit and sample-builder
  runner hashes are `a97788a995cc10260a87a3091752d8d383932a9364e22323ff7738e83d783f90`
  and `cb001c27537696db2e86e010e209c4b807b932b46f2e082a60f9fa3f94fce26f`.
- Archive SHA-256: PrepareCoffee
  `9f20689281eb1737f12c086d08d751a23098b57043b60fcd6d7e367f3d574680`;
  LoadDishwasher
  `762c710b340d3e3e6011e8b699b6f7a5b598da692c315cea6f6f5218a23f6b22`.
  SHA-1 values and all receipt hashes are in the external preflight artifact.
- Target sample manifest SHA-256
  `c3d30200707c89987ab8213a6da2dcf86e096598fd9208d242525cd8d02ab42f`;
  sample config `edef4ad7ae2e3343218a49b305b5324b87c8a55fd4cc8e8ec15befbb6160dc50`;
  records `4aa66b4cef81fcfdc2778c3b2cfee957b4f035a5db6707f58e3819914ce47997`;
  sample-order hash `70b85e4efe1aa547e48c7eca13522b155e1d7cc250e93673f311d76060a4dfb8`.
- Preflight audit SHA-256 `bb4963d6add12f7116b878189ce79d42a289f016bf792f17f37b36d1b8dea032`;
  frozen feature cache
  `de65e10aea5bc8a10b21d6d4c4a37a09db7c0f11d3cfa19616fb10c37834c1`;
  feature-extraction receipt `a39bc1a8869154ab7d34041a5df2e794fe0df890b5ce6341f35739ae84b4d4ae`.
- Evaluation took 15.09 s on the RTX 3080 Laptop GPU; peak allocated VRAM
  137,682,944 bytes. Full frozen-feature extraction took 431.07 s and peaked
  at 362,429,952 bytes. Python 3.11.9, PyTorch 2.6.0+cu124, Transformers 5.6.2,
  NumPy 2.4.6, Pillow 10.4.0, PyAV 18.1.0. No model training, cloud compute,
  or paid compute was used.
- All target archives, sample arrays, features, predictions, and full metrics
  remain outside Git under
  `C:\CodexArtifacts\pretrained-reuse-r2\robocasa-target-task-transfer-20261130-attempt-01`.
  The complete evaluation result SHA-256 is
  `96d19586fc33cedb092833403130b8808aa451e9d5265e69aa4f6234cb284952`; the
  28,879-row prediction JSONL SHA-256 is
  `8969588ee65a6bcb79986ea4584f8cd85af7d874574753024b37b2db346d53d3`.
  A post-run pass verified all prediction rows and IDs, finite outputs, both
  checkpoint hashes, zero trainable parameters, and prediction-file hash.
- Final repository checks: `ruff check .` passed; the full CPU suite passed
  (`2,988 passed, 11 skipped`); CI-equivalent model/dataset manifest and
  catalog validation passed.
- The post-hoc label-distribution analyzer was tested on synthetic fixtures
  and run once over the saved immutable predictions; it performed no model
  evaluation or target-guided selection.
- An initial preflight attempt stopped because the implementation incorrectly
  required exactly 500 episodes. The frozen protocol says retain and report
  publisher-count discrepancies, so the gate was corrected; no rows were
  removed. A sampler attempt then exposed task-local stage-ID collisions across
  archives. The sampler now has an opt-in stage-label disable flag; its legacy
  default is unchanged, and this action-only target evaluation explicitly
  disabled unused stage labels. The 8-sample feature smoke passed before the
  single full extraction and one model evaluation.

## Decision

This data improves transfer evidence, but it is not the task needed to certify
the product goal. It confirms strong reliance on proprioceptive state and shows
that video is more helpful for future-state prediction than for the immediate
action target in these tests. The low number of independent LoadDishwasher
scene groups, overlapping target kitchens, degenerate action dimensions, and
absence of independent task-success labels keep the result narrow. Do not add
another fusion branch or change a checkpoint from this target result. Next,
prioritize a rights-cleared, group-independent dataset with observable
supplied-option labels or measured task outcomes before another model-capacity
experiment. The BERT-family path is not implicated by these robot-action
results.
