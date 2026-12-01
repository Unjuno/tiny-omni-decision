# RoboCasa multi-output and ensemble follow-up — 2026-12-02

## Scope

This follow-up tests two concrete parts of the shared-representation proposal
using the existing RoboCasa development run: distinct auxiliary objectives
feeding a shared representation, and a fixed equal-weight ensemble of
independently trained readouts. It uses only saved validation predictions;
there was no fitting, checkpoint selection, model reload, GPU use, or access to
publisher test / sealed-audit data.

The earlier cross-attention multi-task run already implements video and
proprioceptive temporal encoders, text conditioning, shared cross-attention
latents, and separate action, future-state, future-video, and simulator-stage
heads. The multi-task action readout and action-only control used the same
frozen features and scene split. This follow-up does not implement output
feedback into future inputs; the current data and fixed run do not establish a
safe closed-loop target protocol.

## Fixed 50:50 ensemble

The predeclared ensemble averages normalized and raw action predictions,
future-state predictions, and stage probabilities from the existing
cross-attention multi-task and late-fusion multi-task checkpoints. It uses the
same 3,001 validation rows across 137 scene groups. Checkpoint-selection
validation was already exposed, so this is exploratory development evidence,
not a blind estimate.

| Readout | Macro task normalized action MAE ↓ | Macro task future-state normalized MAE ↓ | Stage accuracy ↑ | Stage NLL ↓ | Stage Brier ↓ | Stage ECE-15 ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Cross-attention multi-task | 0.3249 | 0.1932 | 0.8810 | 0.7873 | 0.2155 | 0.1019 |
| Late-fusion multi-task | 0.3478 | 0.2428 | 0.8787 | 0.7659 | 0.2216 | 0.1006 |
| Fixed 50:50 ensemble | **0.3210** | 0.1964 | **0.8865** | **0.5946** | **0.1924** | **0.0724** |

The scene-group paired bootstrap for macro action MAE used 10,000 resamples
(seed 17). Ensemble minus cross-attention was −0.00385 (95% percentile interval
−0.00639 to −0.00138); ensemble minus late fusion was −0.02675 (−0.02941 to
−0.02412). These intervals quantify this exposed validation set only. The
future-state MAE was slightly worse than cross-attention alone; no bootstrap
was run for it.

The same run's action-only cross-attention checkpoint had macro normalized
action MAE 0.3189, slightly better than the multi-task cross-attention model's
0.3249. Thus, the auxiliary heads have not shown a Decision-action gain over
the matched action-only control. The ensemble result instead suggests that
averaging two differently fused, multi-output predictors can improve this
narrow simulator task's action MAE and stage calibration. It does not establish
that adding output losses caused the gain.

## Interpretation

- **Supported narrowly:** a shared cross-attention latent can carry separate
  action and predictive/stage heads in an executable, frozen-feature model;
  averaging its action/stage outputs with a late-fusion multi-task model gave
  the best point metrics in this exposed development comparison.
- **Not supported:** speech, drawing, audio, general video, human-verified
  action correctness, or a broadly useful Omni Decision model. RoboCasa has no
  audio/drawing targets and its stage labels are simulator-derived.
- **Not demonstrated:** feeding generated outputs back as new observations,
  recurrent closed-loop world updates, stable generalization, or product
  benefit. The next such test needs higher-quality independent groups and
  ground-truth targets for the proposed outputs.
- **Cost:** the two readouts contain 918,852 + 835,908 = 1,754,760 learned
  parameters. A deployed ensemble must execute both readouts; frozen DINOv2 and
  MiniLM input features can be shared, but the ensemble has higher compute and
  storage than either one alone. This does not include a full package/runtime
  measurement.

## Reproduction and artifacts

- Training evidence: source commit `1d6319dbf0313703ecb9a04d5c9c8b583ffc4139`,
  artifact root `C:\\CodexArtifacts\\pretrained-reuse-r2-local\\robocasa-expanded-multitask-fit-20261201-attempt-01`.
- Frozen validation records SHA-256:
  `ab2f026862794c229b83d2d9459e20be27a1fdfaa0cb801db13838b80d67330a`.
- Cross-attention prediction SHA-256:
  `0b622d7f8d12e6beda0fc3694e51b42c9675063d6e9338074d77a4a27e943bf4`.
- Late-fusion prediction SHA-256:
  `fd0fcff8624ab69ec651e5145de0fd2186802fa122a589a8794d7a7573923aec`.
- Runner: `scripts/pretrained_reuse/ensemble_robocasa_saved_predictions.py`.
  It previously restricted stage aggregation to a legacy task name and failed
  on the expanded task cohort. It now aggregates every supervised stage row
  and reports per-task metrics; a regression test covers task names outside
  that legacy cohort.
- Tests: `tests/test_ensemble_robocasa_saved_predictions.py` (4 passed); Ruff
  passed for the runner and test file.
- Post-hoc output is outside Git at
  `D:\\CodexArtifacts\\pretrained-reuse-r2-local\\robocasa-expanded-multitask-ensemble-20261202-attempt-01`.
  Result JSON SHA-256:
  `7c37b0541d37f741b074199ab3b2d42e63384e3594817658039935d921dc8133`;
  ensemble prediction SHA-256:
  `af2af3035a404a29a66101251595d9137613140bdd3a9f6a0ebe73e83066c7aa`.
- Evaluation ran on CPU and used no GPU, cloud compute, or new model training.

## Decision

Retain the single cross-attention model as the current compact experiment
baseline and the fixed ensemble as a research comparison. Do not promote either
as a product model. The multi-output architecture is now concretely tested,
but the evidence does not justify adding output-feedback or more loss branches
without a new, independently grouped source with verified temporal targets.
Data and task-label quality remain the limiting gates.
