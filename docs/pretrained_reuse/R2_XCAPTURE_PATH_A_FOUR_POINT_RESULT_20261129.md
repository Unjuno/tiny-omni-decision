# X-Capture Path A four-point data coverage follow-up — 2026-11-29

## Finding

Using four capture points per object improved probability quality a little on
the matched validation queries, but did not make the 100-way cross-sensory
identity task useful. The validation macro Accuracy difference was small and
uncertain. Both runs selected step 20 and both overfit later. This result
supports the user's point that data matters: increasing unique capture coverage
slowed memorization and improved NLL/Brier, but quantity alone did not resolve
the transfer problem. The task labels, representation, and visual shortcut
controls still need work.

This is a fixed development-validation comparison, not a blind test or product
quality claim. The evaluation partition was not opened.

## Data and feature provenance

- Dataset revision: `b4468bf999aac250f34ef1b02459d902492a068f` (X-Capture;
  source screen records MIT license and ALLOW status for this narrow retrieval
  use).
- Frozen seed-17 split: 400 train objects and 100 validation objects. Each
  object contributes four distinct capture points; train/validation object
  overlap is zero. Evaluation objects and media were not accessed.
- Coverage plan SHA-256:
  `3d8b8719c8f728bd535a8c1291b67505be85ecc8539f3c20f14242da6ce3721d`.
- Acquired corpus receipt SHA-256:
  `9b94323670969a5b6f7ecf93f99c8dac3e7b1735811e18bc964d49ec21658057`.
  It records 8,000 files for 1,600 train and 400 validation capture points;
  all files were independently rehashed after acquisition.
- Crop manifest SHA-256:
  `55fbfd65916e028588abe63c66e7ab76316eb5383580e631ac4fcdc2e4a2e1de`.
  All 2,000 masks were checked as binary and nonempty. Coverage ranged from
  0.346% to 98.631% (median 16.745%); the reviewed extrema were plausible, so
  no samples were removed. Some crops can still show package/brand text, a
  remaining shortcut risk.
- Frozen-feature receipt SHA-256:
  `9efa3b8b86dcf4d11fd0a614ae525c1b831591e10fe5cd8086352793cf11e2fd`.
  It records 2,000 points (1,600 train / 400 validation), 500 objects, four
  points per object, finite 512-D TinyCLIP image, 384-D EfficientAT audio, and
  512-D TinyCLIP tactile features. CPU extraction took 428.44 seconds. The
  vision and audio encoders remained frozen.

## Fit and matched evaluation protocol

The four-point fit changed only capture-point coverage versus the prior
two-point Path A run. Both used seed 17, the same 180,225-parameter lens,
AdamW (`lr=1e-3`, `weight_decay=1e-4`), 1,000 CPU updates, validation every 20
updates, and earliest minimum-validation-macro-NLL selection. Both selected
step 20. The final step was preserved separately. Four-point fitting took
985.53 seconds on CPU; cloud cost was $0. No GPU process was touched.

For the matched comparison, both selected checkpoints were reloaded and
evaluated on the exact same four-point validation features, same 100 object
IDs, and same 100-option gallery. Each of the six directed cross-modal arms
used all 12 ordered distinct capture-point pairs per object (1,200 queries per
arm, grouped into 100 independent object clusters). Macro metrics weight the
six directions equally.

| Selected checkpoint | Macro Accuracy | Macro NLL | Macro Brier | Macro ECE |
|---|---:|---:|---:|---:|
| Two-point fit | 2.14% | 4.6462 | 0.99210 | 0.03313 |
| Four-point fit | 2.40% | 4.4945 | 0.98779 | 0.01080 |
| Difference (four minus two) | +0.26 pp | −0.1518 | −0.00430 | −0.02233 |

The uniform 100-option chance rate is 1%. The object-cluster paired bootstrap
(10,000 replicates, seed 17, percentile 95% intervals; all 12 queries per
object retained together) gave:

| Metric difference (four minus two) | Mean | 95% interval |
|---|---:|---:|
| Accuracy | +0.261 pp | −0.278 to +0.806 pp |
| NLL | −0.1519 | −0.1877 to −0.1166 |
| Brier | −0.00430 | −0.00531 to −0.00326 |

Accuracy improvement is not established by this interval. NLL and Brier
improved on this validation comparison, but checkpoint selection used the same
development validation data, so these intervals do not remove selection bias.
The result is not evidence of generalization to new tasks or a blind audit.

Per-direction metrics on the same matched validation set:

| Direction | Two-point Accuracy | Two-point NLL | Four-point Accuracy | Four-point NLL |
|---|---:|---:|---:|---:|
| Image → audio | 3.25% | 4.5120 | 2.92% | 4.4634 |
| Image → tactile | 2.33% | 4.6715 | 2.75% | 4.4623 |
| Audio → image | 2.67% | 4.5849 | 2.75% | 4.4872 |
| Audio → tactile | 1.25% | 4.6939 | 1.58% | 4.5450 |
| Tactile → image | 2.50% | 4.7361 | 2.25% | 4.4794 |
| Tactile → audio | 0.83% | 4.6790 | 2.17% | 4.5295 |

## Learning curve

| Step | Two-point train Accuracy | Two-point val Accuracy | Two-point val NLL | Four-point train Accuracy | Four-point val Accuracy | Four-point val NLL |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.21% | 0.92% | 4.7074 | 0.24% | 0.86% | 4.7026 |
| 20 (selected) | 4.56% | 2.33% | 4.6149 | 1.27% | 2.40% | 4.4945 |
| 100 | 56.60% | 2.00% | 5.0714 | 14.39% | 3.08% | 4.7329 |
| 200 | 81.06% | 2.17% | 5.2666 | 29.95% | 2.94% | 4.9457 |
| 400 | 91.44% | 2.17% | 5.6129 | 48.39% | 2.81% | 5.2473 |
| 600 | 97.15% | 1.92% | 5.7659 | 56.75% | 2.51% | 5.5072 |
| 800 | 98.15% | 1.50% | 6.0219 | 62.61% | 2.29% | 5.8252 |
| 1,000 | 98.83% | 2.00% | 6.2753 | 68.43% | 2.42% | 6.0550 |

Four capture points reduced the training fit rate versus the two-point run,
which is consistent with more unique within-object variation making
memorization harder. Still, its validation NLL bottomed out at step 20 and
then worsened; this is not a reason to add steps. The dominant limitation is
not established as insufficient raw sample count. Likely contributors still
include identity-only supervision with unseen validation identities, weak
pretrained cross-sensory correspondence, and residual visual/text shortcuts.

## Reproducibility and artifacts

- Source commit: `96592aa80737c7a178202ca846175014b57730d9`.
- Four-point training command:

  ```powershell
  $env:PYTHONPATH='src;.'
  python scripts/fit_xcapture_path_a.py `
    --features-dir C:\CodexArtifacts\pretrained-reuse-r2-local\xcapture-cross-point-features-points4-seed17-20261129-attempt-01 `
    --output-dir C:\CodexArtifacts\pretrained-reuse-r2-local\xcapture-path-a-four-point-seed17-20261129-attempt-01
  ```

- Four-point best checkpoint SHA-256:
  `6d3e7874088d29281a58f477b432006ba32546d6630624a1bf199298615b1509`.
- Two-point best checkpoint SHA-256:
  `9f4fbf5fcfd7130b44e6d4dec88e4fc3f9a7698b03c9a8ce74ea390b9d5645c0`.
- Matched comparison JSON:
  `C:\CodexArtifacts\pretrained-reuse-r2-local\xcapture-path-a-matched-coverage-comparison-20261129-attempt-02\comparison.json`
  (SHA-256 `9c03fdb2103ae3b3f23d8a52c9c921702584b22605f7ff5fca49883b39c7a8ef`).
- Comparison evaluator script:
  `C:\CodexArtifacts\_xcapture_compare_attempt02.py`; it evaluates both
  checkpoints using `evaluate_suite`, computes the six matched arms and runs
  the object-cluster bootstrap. Model, crop, and feature artifacts are external
  to Git and were not overwritten.

The original 2-point report remains unchanged:
[`R2_XCAPTURE_PATH_A_RESULT_20261128.md`](R2_XCAPTURE_PATH_A_RESULT_20261128.md).

## BERT-family decision

BERT should be investigated as a **separate text-only track**, not as a fix
for X-Capture. The local evidence is mixed and task-specific: Japanese
publisher-test results favored BERT-base over a compact encoder on a synthetic
teacher-distribution task, while JCoLA tests did not pass useful recall and
Social IQa publisher-dev performance was below internal validation. These
exposed datasets must not be retuned.

If the next track is text, first select a real user-facing option/probability
task with source-disjoint train/validation data and a new unopened evaluation
set. Then compare one pinned BERT-family encoder with a compact alternative
under the same split, decision head, optimization budget, and calibration
metrics. Do not run a broad model sweep on the already exposed JCoLA,
Social IQa, or Japanese publisher test sets. This would build independent
text evidence, but would not close the multimodal quality gates.

## Decision and next work

- Data coverage increased materially, and the validation probability metrics
  improved, but 100-way accuracy remains near chance.
- Do not promote or merge this lens, and do not claim X-Capture proves a
  universal representation ceiling.
- Before another X-Capture fit, audit label/task suitability and object
  identity/split semantics, remove or control readable package text, and define
  an observable target that represents a useful decision rather than arbitrary
  unseen-instance identification.
- A BERT track is justified only as a separate task with clean source-disjoint
  data. Keep its conclusions separate from image/audio/video/tactile claims.
- No ternary conversion, paid compute, GPU run, evaluation access, or product
  promotion occurred.
