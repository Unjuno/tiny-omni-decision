# VizWiz crowd-soft-target Path A comparison — 2026-12-07

## Question and fixed protocol

The train-only vote audits showed that the binary `unanswerable` class has
substantially weaker crowd agreement than the `answerable` class. This
single-candidate experiment tested whether retaining the ten crowd votes as a
soft target improves probability estimates, while leaving the baseline,
features, data rows, split, readout, optimizer, seed, and sampling unchanged.

For each train row the objective target is
`[unanswerable_vote_count / 10, 1 - unanswerable_vote_count / 10]`. The baseline
continues to use the publisher's hard binary label. Both runs use the same
paired frozen-feature readout, seed 17, row-uniform sampling, batch 128, AdamW
at `1e-3` with `1e-4` weight decay, and all eight epochs. The candidate's
checkpoint selector remains minimum NLL against the publisher binary labels
on the same internal development validation used by the baseline. It selected
epoch 3; the baseline selected epoch 2. No publisher validation/test or sealed
audit source was loaded in this experiment.

The internal validation was previously used for checkpoint selection, so this
is an exposed development comparison. Its uncertainty intervals are descriptive
and are not independent confirmation. Crowd votes are noisy annotator
consensus, not expert truth. This task predicts image-conditioned binary
answerability, not the correctness of a free-form answer.

## Data and execution

- Frozen feature metadata SHA-256:
  `ec953b65ff8f62b07bc81a6aabfb5bbdf11f2a991bddc418ed72935fd02c299d`.
- Frozen train split SHA-256:
  `7526cfeec4dd6c35ffec18816a421ea1ecb1fb12a6ca364c5b97834fc6230738`.
- Split manifest SHA-256:
  `86d065c347e0d1db4f6c093f118d90205c41a05806b192e1a7ff5fc6b8a7964f`.
- Training consumed 15,392 unique examples once per epoch (123,136 total
  example presentations); 15,081 unique image assets and 8,843 question groups
  were represented. No row repeats within an epoch; rows recur across epochs.
- Frozen components: 22,056,576 DINOv2-S image parameters and 70,682,112
  DeBERTa-v3-xsmall question parameters. Readout: 563,588 trainable parameters.
  Pre-quantized total: 93,302,276 parameters.
- Local CPU only: Intel Core i7-12700H, Python 3.11.9, PyTorch 2.6.0+cu124,
  NumPy 2.4.6. No GPU, cloud, or paid compute; measured run time 56.78 seconds.
- Start/end UTC: `2026-12-07T07:45:26.958509+00:00` /
  `2026-12-07T07:46:23.735338+00:00`.
- The new external attempt-directory suffix says `20261208`; that suffix was a
  naming mistake. The timestamped run actually occurred on `2026-12-07` UTC.
  Preserve the original artifact path and use the timestamps above as the
  authoritative execution date.
- Source commit before changes: `609582791ffe0f6ede207b4ec4f9969eb74054d7`.
  The executed script was working-tree version SHA-256
  `5cb130a1177870bcb53850c633f6f3b76c0dee03e1eb21c823c7f9062b1645ea`.
- Command:

```powershell
$env:CUDA_VISIBLE_DEVICES='-1'
$env:PYTHONPATH='src'
python scripts/train_vizwiz_path_a.py `
  --features D:\CodexArtifacts\pretrained-reuse-r2-local\vizwiz-path-a-features-20261129-attempt-01 `
  --output D:\CodexArtifacts\pretrained-reuse-r2-local\vizwiz-path-a-crowd-soft-target-20261208-attempt-01 `
  --modes paired --target-policy crowd_vote_soft
```

The baseline is the immutable
`vizwiz-path-a-readout-20261129-attempt-03` output. The new run and comparison
are in distinct attempt directories on D:. Existing baseline, data, and
checkpoint files were not changed.

## Results

| Validation metric | Hard-label baseline | Crowd-soft candidate | Candidate minus baseline |
|---|---:|---:|---:|
| Accuracy | 79.85% | 79.83% | −0.02 pp |
| NLL (publisher binary) | 0.43466 | 0.43417 | −0.00049 |
| Brier (publisher binary) | 0.28111 | 0.28099 | −0.00012 |
| ECE-15 (publisher binary correctness) | 0.00786 | 0.01846 | +0.01060 |
| Answerable Accuracy | 92.48% | 91.62% | −0.85 pp |
| Unanswerable Accuracy | 45.63% | 47.87% | +2.24 pp |
| Cross-entropy vs ten-vote answerable fraction | 0.48736 | 0.47730 | −0.01007 |
| Brier vs ten-vote answerable fraction | 0.06759 | 0.06548 | −0.00211 |
| ECE-15 vs ten-vote answerable fraction | 0.02746 | 0.02333 | −0.00414 |

Paired bootstrap resampled 1,169 normalized-question groups with replacement
for 2,000 replicates (seed 17). Candidate-minus-baseline 95% percentile intervals
were: accuracy `[−0.80, +0.73]` pp; publisher NLL `[−0.00848, +0.00669]`;
publisher Brier `[−0.00617, +0.00532]`; crowd-vote cross-entropy
`[−0.01586, −0.00459]`; crowd-vote Brier `[−0.00421, −0.00014]`. The last two
intervals favor the candidate for matching this validation set's crowd-vote
proportions. They do not establish human truth or blind generalization.

The candidate's binary validation NLL reached its minimum at epoch 3, then
rose from `0.43417` to `0.46021` by epoch 8 while in-sample soft-target loss
continued falling from `0.45519` to `0.34621`. This is consistent with
overfitting after the selected epoch. Selection was still based on the original
hard-label NLL, not the crowd-vote score.

## Decision

Soft supervision did **not** materially improve the fixed publisher-label
Accuracy/NLL/Brier. It modestly improved unanswerable Accuracy and better
matched crowd vote proportions, but binary ECE worsened. Keep this as a
data-aware research candidate, not a promoted model. Do not claim the crowd
distribution is ground truth or that the task now meets the 95–98% aspiration.
The unresolved bottleneck remains label/visual-observability ambiguity in
unanswerable examples, compounded by the lack of independent human review.

The next high-value data step is an independent adjudication set or a new
source with clearer, group-disjoint labels. Do not answer this result with a
broader encoder sweep or more epochs. Keep the official publisher validation
and sealed audit closed to further selection/tuning; this run only reuses the
already exposed internal development validation.

## Reproducibility and tests

- Candidate result SHA-256:
  `a4dc3f66672b8c23ccfa2684d20f3097ef5ee1746e5c2c3f41024a84c1f795c4`.
- Candidate best readout SHA-256:
  `9776980f0494104330db6aa512d56f57a6888bd4ac0fdecf88d5dc984e1e255e`.
- Candidate final readout SHA-256:
  `b794f07da4b8ee83524b967abe4838eab86aeecf27cca4a9fe1366b297d1150f`.
- Candidate predictions SHA-256:
  `7c7e90f8ec0866b3f44560a5ffef9f1c93b8e053f2f762adf997a967d337b560`.
- Comparison receipt (attempt 02, NumPy-only reaggregation) SHA-256:
  `4d1245f67bd394814969b2f65ca8ec57130d0308916ea737a0655412d7ce396c`.
- Executable comparison script SHA-256:
  `6acc2e61470cdae332eabf0fdf2f68868fce6cf246e95edbc1bf5a77d55898e9`.
- NumPy-only crowd-target helper SHA-256:
  `10948936ea159300667381edbe809326509c67381429588f05651399c7d82bd7`.
- The originally executed trainer SHA-256 above includes the same target/metric
  logic inline. For CPU-only CI, that logic was subsequently moved without
  behavioral change to the NumPy-only helper; the committed trainer entrypoint
  SHA-256 is `54e8ccbc777f85ff82ec00fd991cfbadc0ff5714f1235a81b94fcac5ebd1e587`.
- The first CI attempt failed at test collection because the new tests imported
  the optional PyTorch package. The target/metric helpers were moved to the
  NumPy-only module, after which the full local suite passed: 3,075 passed,
  11 skipped; `ruff check .` passed. Corrective commit
  `46a1d9032ea330731e9e327ba419c48896380702` passed GitHub Actions CI run #6246.
