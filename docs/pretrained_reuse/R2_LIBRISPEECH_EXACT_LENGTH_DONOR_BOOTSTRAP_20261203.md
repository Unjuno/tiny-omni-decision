# LibriSpeech exact-length donor-component bootstrap — 2026-12-03

## Result

The saved predictions from the selected 344,321-parameter frozen-feature
Path A scorer were summarized with a cluster bootstrap over the
48 donor-connected components in the fixed exact-length validation set. This
reused predictions only: no model inference, training, calibration, checkpoint
selection, audio access, or sealed-audit access occurred.

| Metric | Point estimate | 95% component-bootstrap percentile interval |
|---|---:|---:|
| Accuracy | 87.54% | 86.55–88.63% |
| NLL | 0.3797 | 0.3449–0.4215 |
| Brier | 0.1952 | 0.1808–0.2095 |
| ECE-15 | 0.0477 | 0.0395–0.0585 |

The bootstrap used 2,000 resamples of 48 components with seed 1701; the
largest component contains 156 validation rows. Components are formed by
linking each question's target source ID to its three exact-word-count
distractor source IDs.

## Interpretation limits

This is a descriptive sensitivity interval for shared-donor clustering. The
validation set already selected the checkpoint, so the interval does **not**
correct for checkpoint-selection bias and is not a blind estimate of future
performance. The donor graph is a dependence proxy, not proof of independent
clusters. It does not test semantic or acoustic near-duplicates and does not
establish general speech or multimodal Decision quality.

The same fixed validation has zero exact normalized text/source overlap across
train and validation, as documented in
[`R2_LIBRISPEECH_EXACT_LENGTH_SPLIT_OVERLAP_20261203.md`](R2_LIBRISPEECH_EXACT_LENGTH_SPLIT_OVERLAP_20261203.md).
The high within-split reuse still means row-wise intervals would be too
optimistic. A new untouched source-grouped audit remains necessary for a clean
quality claim.

## Reproduction and pins

Run `scripts/pretrained_reuse/bootstrap_librispeech_donor_metrics.py` with the
fixed validation JSONL, selected predictions, and checkpoint. The command
verifies all three hashes before resampling. Machine output is outside Git at
`D:\\CodexArtifacts\\pretrained-reuse-r2-local\\librispeech-exact-length-donor-bootstrap-20261203-attempt-02\\report.json`
(SHA-256 `96a0d504a076125c1d2b9ba8d830e00508d789efc5bf7dacfd28eb90d62a92ff`).

