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

The canonical native audio path is complete: its frozen speech and event
features cover all 7,410 audited train/validation examples, with zero exact
decoded-PCM overlap across splits and zero maximum difference in a full
independent replay. Both feature families are present for the speech and
environmental-audio cohorts. The older Lombard speech-only bank differs from a
same-asset native smoke by `4.9591064453125e-5`, below the historical `1e-4`
cross-runtime tolerance. The old runner's library versions are unavailable, so
the exact numerical cause is unknown; this does not invalidate the versioned
canonical cache, whose independent replay is exact.

Snapshot Serengeti is image-only and its target cross-file checks are metadata
consistency, not expert-label validation or model accuracy. It cannot validate
audio/video fusion, action feedback, or future-state prediction. Its species
agreement and privacy/path gates are reported separately in the label-quality
audit; it remains unadmitted pending object availability, privacy, and encoder
overlap checks.

## Decision

**Do not start the shared multimodal fit yet.** Audio feature extraction and
replay are complete; the remaining gate is to finish the data-to-task contract
with grouped, source-held-out splits, resolve missing class coverage, and bind
the text and video inputs to fixed joint tasks with modality ablations. Keep
the completed text, image, audio, and video artifacts unchanged. Any subsequent
architecture comparison must use the same admitted examples and labels, so a
branch/head/loss result is not confounded with a data change.

No model was loaded and no optimizer update, quality evaluation, sealed-audit
read, corpus modification, GPU training, or paid compute occurred in this
recheck.

## Recheck execution receipt

- Source commit: `f01deafc9bfe69fda5b4d8f10e6b101b5a45d262`.
- Command: `python -m scripts.native_training_readiness --output D:\CodexArtifacts\pretrained-reuse-r2\native-training-readiness-20261206-attempt-06`.
- Result: `PASS_READINESS_AUDIT_TRAINING_NOT_ADMITTED`, 20.361 seconds;
  result SHA-256 `8495e81d212d9ffeac6641828c0bed2b7be242833c0072d97a1b3933a1a9c968`.
- Runtime: CPython 3.11.9, NumPy 2.4.6, Transformers 5.6.2, CPU tokenizer only.
- The audit confirmed 317 shared text/image attribute signatures; that is not
  media-identity leakage evidence. Image media SHA overlap was zero. The
  eight-frame video cache has 256 train and 200 validation scenes (456 total,
  2,868,962,304 token-file bytes).
- The canonical native audio corpus/cache/replay receipts and persisted feature
  hashes were verified: 7,410 examples, zero decoded-PCM overlap across
  splits, exact full replay, and both speech/event features across both audio
  cohorts.
- The legacy speech-only comparison used the same audio asset SHA
  `8408220551860f06b8ea61187802066a0b784578f88e130bfe9fdbec97cedd87` and
  differed by `4.9591064453125e-5`, below the historical `1e-4` tolerance.
  The legacy runner's library versions remain unknown; the canonical cache's
  independent replay is exact.
- Attempt-02 stopped before input processing because the new uv-created
  environment lacked NumPy. Attempts 04 and 05 exposed audit-code errors after
  read-only checks; none wrote a result or modified inputs. Attempt-06 passed
  with the already-installed machine Python. Attempt directories remain
  separate and no results were overwritten.

The machine Python version differs from the historical readiness run; this is
an integrity/readiness audit, not a model result. The receipt records the exact
runtime and source pins. No dependency was installed or upgraded for the run.
