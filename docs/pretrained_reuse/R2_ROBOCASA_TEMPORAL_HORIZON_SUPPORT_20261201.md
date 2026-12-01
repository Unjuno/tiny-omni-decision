# RoboCasa train-only temporal horizon support audit — 2026-12-01

## Question and disposition

The prior multi-output readout predicted the next 1-second DINO feature worse
than a same-scene persistence baseline on three of four tasks. Before adding
model capacity or changing the architecture, this CPU-only audit asks whether
the frozen RoboCasa TRAIN cohort contains more dynamic, usable targets at
longer horizons.

This is a **target-support audit, not model evaluation**. It found materially
more motion/stage/visual-feature change at 4–8 seconds, but does not establish
that a model can predict it or that such prediction improves the action
Decision. Stage labels are simulator-derived and appear in only two tasks. No
model was loaded or fitted, no validation metric was computed or used for
selection, no media was decoded, no sealed audit or target archive was opened,
and no GPU was used.

## Frozen inputs and procedure

- Source: RoboCasa human-pretraining archives at
  `robocasa/robocasa@e1e5355827e76b937255d252d053017e9a225bbd`, four task
  archives already used by the 2026-12-01 expanded multi-output study.
- Existing frozen scene split: 9,846 TRAIN queries / 548 TRAIN scene groups;
  split hash `49335e3cd50a7a4fb24e525099e702f9e9e91934ce66bf1933ce5698ea27302d`.
- Existing features: frozen DINOv2-small frame features, feature cache SHA-256
  `b6f1bbf6176bda0e8c0b9b7bc77f7eb4c3cc62cf27521d654f4c1259089445fd`.
- Sample config SHA-256:
  `7439580ea9f2d8d5f5eb00775538fcb936138f6160bfb7bfb81c12175c5854af`.
- Sample records SHA-256:
  `ab2f026862794c229b83d2d9459e20be27a1fdfaa0cb801db13838b80d67330a`.
- `targets-and-inputs.npz` SHA-256:
  `8d9398d73c170869096b82cc56e3ac9b170fe8f58f76a4e6d23bcf9082334f9f`.

The script pairs only rows whose task, episode, layout/style scene group and
split match exactly. Horizons were fixed at 20/40/80/160 source frames (1/2/4/8
seconds at 20 Hz). For each pair it measures state/action persistence, simulator
stage transition rate where labels exist, and cosine similarity between the
current and future frozen DINO features. The persistence-video MSE is computed
as the squared difference between current and future features; it is a data
change statistic, not a learned-prediction score.

The source feature/target NPZ files contain both the already exposed TRAIN and
development-validation rows. Loading the compressed arrays materializes their
contents, but only TRAIN indices were used in pair construction and summaries.
The validation rows were not summarized, scored, or used to select a model or
configuration. No separate blind cohort was inferred from this audit.

## Aggregate support

| Future horizon | Paired queries | Unique scene groups | Stage pairs | Stage transition fraction | Mean current/future DINO cosine | State exact persistence | Action exact persistence |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 s | 9,212 | 530 | 6,848 | 11.24% | 0.9294 | 0.00% | 0.20% |
| 2 s | 8,603 | 473 | 6,690 | 22.96% | 0.9039 | 0.00% | 0.12% |
| 4 s | 7,600 | 364 | 6,374 | 47.36% | 0.8825 | 0.00% | 0.07% |
| 8 s | 6,267 | 239 | 5,742 | 73.11% | 0.8720 | 0.00% | 0.06% |

The stage denominator is limited to `LoadDishwasher` and `StirVegetables`; the
other tasks have no stage labels. Stage changes are simulator annotations, not
independent human outcome labels. Exact-state persistence is zero because at
least one state dimension changes in every paired row; that does not mean all
state changes are task-relevant. Action exact persistence is a full-vector
comparison and likewise should not be interpreted as action quality.

## Per-task coverage

| Task | 1 s pairs / groups | 4 s pairs / groups | 8 s pairs / groups | Stage transition at 1 / 4 / 8 s |
|---|---:|---:|---:|---:|
| CloseBlenderLid | 1,060 / 82 | 814 / 82 | 486 / 81 | unavailable |
| LoadDishwasher | 2,943 / 78 | 2,706 / 78 | 2,390 / 78 | 10.81% / 46.60% / 75.56% |
| NavigateKitchen | 1,304 / 333 | 412 / 154 | 39 / 18 | unavailable |
| StirVegetables | 3,905 / 76 | 3,668 / 76 | 3,352 / 76 | 11.57% / 47.96% / 71.36% |

At 8 seconds, pooled support is still 239 scene groups, but NavigateKitchen
falls to 18 groups. The two stage-labelled tasks together contribute fewer than
200 groups. Therefore pooled counts do not justify a task-general temporal
quality claim or stage-head claim.

## Interpretation and next experiment gate

Longer horizons do address the **data-side persistence concern**: the frozen
visual feature becomes less similar to its current value, and stage transitions
are more common. Four seconds retains 364 pooled groups while having a 47.36%
stage transition fraction; eight seconds has a stronger transition rate but
only 239 pooled groups and very weak NavigateKitchen support. This makes 4
seconds a reasonable next *candidate* for a focused train-group cross-validation
experiment, not a selected model setting.

Before any next multi-output fit, use scene-grouped folds over TRAIN only (the
old development validation has already been used), compare the same action-only
cross-attention readout against one 4-second auxiliary-target variant, and
retain persistence and instruction/task metadata baselines. Report task-level
support and the two stage-supervised tasks separately. If a reliable per-task
estimate is required, acquire additional independent scene groups first. Do not
claim the 4-second target fixes the earlier performance gap until the held-out
group predictions show it.

## Reproduction

Source code commit before this audit: `41cb111c2f8c816c446813fd2c0010d3e91d11da`.
The audit was run from the working tree before its code was committed. Audit
script SHA-256:
`ea2d5db9bedd8800e80a4f444b1ef4062da75f46ad5a623bc9f3879abb28095f`.

```powershell
python -m pytest -q tests/test_robocasa_temporal_horizon_support.py
ruff check scripts/pretrained_reuse/audit_robocasa_temporal_horizon_support.py tests/test_robocasa_temporal_horizon_support.py
python scripts/pretrained_reuse/audit_robocasa_temporal_horizon_support.py `
  --samples C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-expanded-stage-samples-20261201-attempt-01 `
  --features C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-expanded-stage-frozen-features-20261201-attempt-01 `
  --output C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-temporal-horizon-support-audit-20261201-attempt-02\support.json
```

The final targeted test run passed **4 tests** and Ruff passed. Python 3.11.9,
NumPy 2.4.6, PyTorch 2.6.0+cu124, Intel Core i7-12700H; the script uses NumPy
and CPU only. Exact isolated script wall time was not recorded. Output is
outside Git at
`C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-temporal-horizon-support-audit-20261201-attempt-02\support.json`
(SHA-256 in the machine receipt). Cloud cost: $0.
