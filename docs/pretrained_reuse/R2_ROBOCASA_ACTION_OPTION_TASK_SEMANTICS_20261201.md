# RoboCasa fixed action-option task-semantics audit — 2026-12-01

## Question

Can the existing three-option label `negative Y / neutral Y / positive Y` be
pooled across all four RoboCasa human-pretraining tasks? This label was defined
for a single OpenDrawer action task. Before any cross-task Decision fit, this
audit checks whether the selected action component has comparable support in
the frozen TRAIN samples.

## Inputs and method

- Source: `robocasa/robocasa@e1e5355827e76b937255d252d053017e9a225bbd`.
- Existing layout/style scene split hash:
  `49335e3cd50a7a4fb24e525099e702f9e9e91934ce66bf1933ce5698ea27302d`.
- Sample config SHA-256:
  `7439580ea9f2d8d5f5eb00775538fcb936138f6160bfb7bfb81c12175c5854af`.
- Sample records SHA-256:
  `ab2f026862794c229b83d2d9459e20be27a1fdfaa0cb801db13838b80d67330a`.
- Target array SHA-256:
  `8d9398d73c170869096b82cc56e3ac9b170fe8f58f76a4e6d23bcf9082334f9f`.
- Action channel 6 is `end_effector_position` in the pinned task metadata; the
  source action-label audit receipt has SHA-256
  `684391070e952839b4aa23f26f37c8803ce66badc98a8fe0a381bf78cc0ab064`.
- Labels use the existing fixed ±0.05 deadband on channel 6. Only TRAIN rows
  were parsed and summarized. The NPZ container also includes validation
  values, and loading the compressed array materializes them; those indices
  were not summarized or used to select anything. No sealed audit was opened.

## Train-only result

| Task | TRAIN rows | Scene groups | Negative Y | Neutral Y | Positive Y | Majority-option baseline | Channel-6 exact zero |
|---|---:|---:|---:|---:|---:|---:|---:|
| CloseBlenderLid | 1,142 | 82 | 246 | 574 | 322 | 50.26% | 40.02% |
| LoadDishwasher | 3,022 | 78 | 1,102 | 1,232 | 688 | 40.77% | 32.59% |
| NavigateKitchen | 1,698 | 354 | 0 | 1,698 | 0 | 100.00% | 100.00% |
| StirVegetables | 3,984 | 76 | 936 | 2,047 | 1,001 | 51.38% | 42.55% |
| Pooled | 9,846 | 548 | 2,284 | 5,551 | 2,011 | 56.38% | — |

NavigateKitchen's first three `base_motion` channels are active in 87.10%,
80.33%, and 86.87% of samples, while its end-effector position channels are
zero in every sample. The fixed Y-direction target therefore becomes a
constant neutral label for 1,698 navigation samples. A model can score 100%
on that task by predicting `neutral_y` without using visual or state evidence.

## Decision and limits

**Do not use this fixed Y-direction label as one pooled four-task Decision
target.** It mixes different action semantics and makes the pooled result
partly reward task identity. The 4-second future-video support audit remains
relevant to a future-latent prediction question, but it does not repair this
Decision-label mismatch.

Before another cross-task Decision fit, define an auditable, task-appropriate
option contract with source-grounded action semantics and a scene-held-out
evaluation. Keep task identity and strongest action-channel / label-frequency
baselines. If one consistent option meaning cannot be established, report the
tasks separately instead of pooling their Accuracy. This audit is not a model
quality result and does not imply that more training would fix the label.

## Reproduction

```powershell
python -m pytest -q tests/test_robocasa_action_option_task_semantics.py
ruff check scripts/pretrained_reuse/audit_robocasa_action_option_task_semantics.py tests/test_robocasa_action_option_task_semantics.py
python -m scripts.pretrained_reuse.audit_robocasa_action_option_task_semantics `
  --samples C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-expanded-stage-samples-20261201-attempt-01 `
  --output C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-action-option-task-semantics-audit-20261201-attempt-01\action-option-task-semantics.json
```

Two CPU tests pass; Ruff passes. No model was loaded or trained, and no GPU or
cloud compute was used. Output SHA-256:
`a51d18dd0ea58ad055125fb75b8d541bb518d5442535fec3d461ab8a8d649069`.
