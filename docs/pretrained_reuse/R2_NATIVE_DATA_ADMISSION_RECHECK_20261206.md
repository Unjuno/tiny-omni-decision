# Native feature and data admission recheck — 2026-12-06

This is a read-only readiness reassessment. It does not admit a source for
training, evaluate model quality, select a checkpoint, or open sealed audit
data. Data provenance, target quality, identity grouping, and train/validation
separation remain prerequisites to architecture experiments.

## Verified completed work

The previously completed DeBERTa feature work is now checked directly by the
readiness audit instead of being mislabeled as missing:

| Artifact | SHA-256 | Verified coverage |
|---|---|---|
| `native-language-cache-02/result.json` | `21d427849547541ff3824843b3c2e5e855a6a958fbc88e21ae9e037ffe405278` | 4,382 unique states, 22,328 unique question/candidate pairs, 38 long states, replay max-absolute error 0 |
| `native-language-replay-01/result.json` | `6ff0d20d0776e53a17730509c49e3bf7b187245ec97e4361fcf19833e8b590da` | Same coverage; replay max-absolute error 0 |

The audit verifies both receipt hashes, each receipt's status and read-only
scope, coverage counts, and every persisted artifact hash. Long text is not a
current missing gate. The feature bank still covers its original text
question/candidate inventory; mapping it to all multimodal task question sets
is still open.

## Data gates that remain open

- **Audio profile consistency:** the existing speech cache differs from one
  eager native training-path sample by max absolute `4.9591064453125e-5`.
  The cause and acceptable numerical tolerance are not established. Speech and
  environmental audio are separate feature paths; complementary coverage and a
  common, validated input contract are missing.
- **Task/data binding:** multimodal query and option sets are not yet all bound
  to verified text features, and a shared source-held-out task, sampling,
  budget, selection, and retention contract has not been frozen.
- **Temporal/joint evidence:** the 456-scene, eight-frame video token cache is
  complete and hash-verified, but this does not establish paired audiovisual
  label quality or that a task requires both inputs.
- **Label coverage:** STARSS23 train has no `bell` positives and validation has
  no `water tap` positives. More training repeats cannot repair this coverage
  gap.
- **Quality interpretation:** prior temporal condition-pair accuracy was 0/127;
  existing development cohorts have been observed and are not blind evidence.

Snapshot Serengeti is image-only and its target cross-file checks are metadata
consistency, not expert-label validation or model accuracy. It cannot validate
audio/video fusion, action feedback, or future-state prediction. Its species
agreement and privacy/path gates are reported separately in the label-quality
audit; it remains unadmitted pending object availability, privacy, and encoder
overlap checks.

## Decision

**Do not start the shared multimodal fit yet.** First resolve or explicitly
bound the audio parity/profile issue and finish the data-to-task contract with
grouped, source-held-out splits and modality ablations. Keep the completed text,
image, and video artifacts unchanged. Any subsequent architecture comparison
must use the same admitted examples and labels, so a branch/head/loss result is
not confounded with a data change.

No model was loaded and no optimizer update, quality evaluation, sealed-audit
read, corpus modification, GPU training, or paid compute occurred in this
recheck.
