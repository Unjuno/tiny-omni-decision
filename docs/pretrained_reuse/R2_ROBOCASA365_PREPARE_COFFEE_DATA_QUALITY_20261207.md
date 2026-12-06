# RoboCasa365 PrepareCoffee Data-Quality Gate (2026-12-07)

## Decision

Do not use this source to train or compare multi-output branches yet. It is a
small, single-instruction, fixed-order simulator task, and a temporal-only
baseline already predicts most frame-level stage labels. This is useful as a
shortcut diagnostic, not evidence that a visual or multimodal Decision model
understands coffee preparation.

## Pinned source and local audit

- Upstream registry entry: `pretrain/composite/PrepareCoffee/20250716/lerobot.tar`
- Public Box item: `2142266262549`, ETag `3`, two versions, 232,806,400 bytes.
- Local archive SHA-256:
  `d140b24618542291a2662269eb05ec2fc2919959ba3ea73fce51d1c867cdfd93`
- Archive audit SHA-256:
  `0c98e015307c3e381c03e1051bdfd0a589290f5e2e343ce7cef1e97e7e7791b7`
- Corrected frozen split/metrics output SHA-256:
  `8ae58f239de50173fece658e5aa984f1d3072f0808277b4be95b761e1672ac19`
- Exact video-hash comparison: 306 candidate MP4s, no internal duplicate, and
  no exact file-hash match against 6,198 media hashes in 13 prior local
  archives. This only excludes byte-identical media, not semantic duplicates.
- 102 episodes, 81,835 frame rows, 98 observed `(layout_id, style_id)` groups;
  after excluding groups found in prior local archives, 60 fresh groups remain.
  Seed 17 assigns 48 groups / 49 episodes to train and 12 groups / 13 episodes
  to validation, with zero group overlap. The validation count is far below the
  provisional 200 independent-group gate.
- The same task instruction appears throughout. Stage labels are derived from
  simulator state; the publisher describes this source of labels as privileged
  simulator state. Every episode follows the same pick → place → execute → done
  sequence. The label does not encode independent human judgment.

## Frozen split and shortcut results

The split is by `(layout_id, style_id)`, seed 17. Evaluation samples every 20th
frame plus the final frame, producing 2,096 train samples and 505 validation
samples. All four stage classes occur in both splits. Temporal baselines are fit
on train only. No image/video feature model, learned head, or GPU was used.

| Validation baseline | Accuracy | Macro accuracy | NLL | Brier | ECE-15 |
|---|---:|---:|---:|---:|---:|
| Uniform random choice (expected) | 0.2500 | 0.2500 | 1.3863 | 0.7500 | N/A |
| Train majority prior | 0.3366 | 0.2500 | 1.2795 | 0.7079 | 0.0050 |
| Elapsed seconds since episode start | 0.8099 | 0.6604 | 0.4914 | 0.2949 | 0.0593 |
| Normalized full-episode progress | 0.9030 | 0.9228 | 0.2263 | 0.1360 | 0.0433 |

The uniform Accuracy is expected random-choice accuracy, not an argmax tie-break
by class order; ECE is not meaningful for that tied prediction. The normalized
progress baseline uses each validation episode's full duration and is an
offline oracle, not a causal runtime feature. The elapsed-time result is causal
after episode start but remains vulnerable to the fixed task timing and is not
evidence of visual necessity. With only 12 validation groups, all estimates are
descriptive and underpowered.

## Reproduction

The frozen archive, source audit, overlap report, and outputs are external to
Git under:

`C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa365-prepare-coffee-data-quality-20261207-attempt-01\`

The repository script `scripts/audit_robocasa365_stage_progress.py` verifies
the archive hash, reconstructs the deterministic scene split, calculates the
train-only temporal controls, preserves per-example validation probabilities,
and refuses to overwrite an output. Reproduction command:

```powershell
python scripts/audit_robocasa365_stage_progress.py `
  --archive C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa365-prepare-coffee-data-quality-20261207-attempt-01\lerobot.tar `
  --source-audit C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa365-prepare-coffee-data-quality-20261207-attempt-01\audit.json `
  --expected-sha256 d140b24618542291a2662269eb05ec2fc2919959ba3ea73fce51d1c867cdfd93 `
  --seed 17 --validation-groups 12 --sample-stride-frames 20 `
  --output C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa365-prepare-coffee-data-quality-20261207-attempt-01\reproduced.json
```

Run it with an unused output path because existing evidence is immutable. The
source tar, annotation payload, and sampled videos are not committed to Git.
The first exploratory JSON incorrectly computed uniform-random Accuracy from
class-order argmax on tied probabilities. It remains preserved unchanged; the
corrected output above reports expected Accuracy (0.25) and leaves ECE N/A.

## Consequence for architecture experiments

This source cannot support a fair claim about separate speech, drawing, motion,
future-prediction, or cross-modal losses: it contains no speech/drawing targets,
one repeated instruction, one fixed stage sequence, and simulator-derived
labels. A multi-branch model could fit the sequence without learning distinct
functions. Do not add cross-attention, output feedback, or an LSTM/Transformer
comparison on this source. First admit data with independently verified
targets, meaningful group-disjoint coverage, and evidence that each requested
output depends on the intended input. Then compare a frozen-feature baseline
against a narrowly controlled shared-latent or gated-fusion candidate.

No model training, checkpoint selection, GPU use, or sealed-audit access was
performed. Four CPU unit tests cover deterministic group splits, timestamp
validation, normalized Gaussian probabilities, and expected uniform-random
metrics. Existing experiments and artifacts remain unchanged.
