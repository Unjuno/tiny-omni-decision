# Greatest Hits blind label-observability packet — 2026-12-03

## Result

Created two independent, offline review packages for the fixed 21-event
TRAIN-only cohort. Each reviewer receives the same 21 events in audio-only,
video-only, and synchronized audio+video form (63 items), in a different
randomized order. The public artifacts contain no released labels, source IDs,
dates, event-row numbers, or answer key. The separate restricted key binds each
opaque review ID to its source row and published labels.

This is a convenience sample for checking human label observability and
inter-reviewer agreement. It is not representative of the corpus and cannot
estimate full-dataset label accuracy, modality necessity, model quality, or
product performance. The source release links a CC BY 4.0 license; reviewers
must retain attribution. No external reviewer was contacted by this run.

## Media integrity and package checks

- Source extraction receipt SHA-256:
  `7f68821211c364cb84eaa24d82e41ca3a5a25d9cafb6a30e9e365dcbdfcee2be`.
- Frozen source-plan SHA-256:
  `951d1078d3fae228256bb398bd636fea2393fd7aa4b05969ef04655c7f475ae5`.
- Source manifest SHA-256: `553daf8dc87d78957daf0ddc6bcb28b850b20e770fa03149c86f05e9b35a948a`.
- Public package manifest SHA-256:
  `bef82a3bb3fcea139783e6b1a8c5537a38d77ea8bf93d2ffd099c2351b43d7c3`.
- Restricted answer-key SHA-256:
  `c693a1975db06c7731167b1cf1b0089ac6741f512a8df9860221d9d8967b1762`.
- Both reviewer ZIPs contain exactly 63 media files plus one HTML form; neither
  contains an answer key or source mapping. The public HTML has no label fields
  or answer-key reference. All 126 reviewer media files are hash-recorded.
- A standalone roundtrip smoke passed on one event: 15/15 decoded RGB frames
  matched exactly; 48,000/48,000 96 kHz float32 audio samples matched exactly;
  audio/video frame timestamps stayed within 2 ms of the frozen source timing.
- The complete 21-event media build repeated the exact WAV and video roundtrip
  checks before hashing every output. No model loaded, no optimizer update,
  validation/test or sealed audit access, and no GPU use.

## Implementation corrections and failed attempts

The initial execution path exposed three packaging issues before producing the
final attempt: (1) Matroska rebased video-only timestamps, so those clips are
checked for frame intervals while AV clips are checked against the audio
origin; (2) packets were muxed before all streams were declared, which lost
audio packets; and (3) decoding audio after video required seeking explicitly
on the audio stream or the first audio packet was skipped. Smoke attempts 01–04
remain preserved as failed outputs. Their failures are not treated as data or
model failures.

The environment also lacks SciPy, and SciPy is not a declared project
dependency. The package writer now emits and validates the mono IEEE-float32
WAV header/payload with the Python standard library, avoiding an unnecessary
dependency change. CPU regression tests pass for exact float32 roundtrip and
payload tamper detection.

## Local artifacts

Successful public package:
`D:\\CodexArtifacts\\pretrained-reuse-r2-local\\greatest-hits-label-observability-20261203-attempt-01\\`

Reviewer files:

- `reviewer-a.zip`
- `reviewer-b.zip`

Restricted key (do not share with reviewers):
`D:\\CodexArtifacts\\pretrained-reuse-r2-local\\greatest-hits-label-observability-20261203-attempt-01-restricted\\answer-key.json`

The output directory contains both unpacked reviewer folders and ZIP archives;
its combined on-disk size is 190,182,610 bytes. The failed smoke outputs are
retained under `D:\\CodexArtifacts\\pretrained-reuse-r2-local\\`.

## Human action and interpretation

Two independent reviewers should classify material, action, and reaction for
each modality condition, mark observability, confidence, and brief evidence
notes, then return their unedited answer JSON files separately. They should
not inspect the restricted key or discuss judgments before submission. Scoring
will report inter-reviewer agreement and agreement with the released labels
separately. Agreement with the released labels is not proof of truth. No
Decision training or source admission follows automatically from this review.

## Reproduction and tests

Command:

```powershell
python scripts/package_greatest_hits_blind_review.py `
  --source-root C:\CodexArtifacts\pretrained-reuse-r2\greatest-hits-source-review-01 `
  --source-manifest manifests\pretrained_reuse\greatest-hits-source-review-20261017.json `
  --output D:\CodexArtifacts\pretrained-reuse-r2-local\greatest-hits-label-observability-20261203-attempt-01 `
  --restricted-output D:\CodexArtifacts\pretrained-reuse-r2-local\greatest-hits-label-observability-20261203-attempt-01-restricted
```

Verification: `python -m pytest -q tests/test_greatest_hits_blind_review_package.py`
passed (4 tests); Ruff passed for the script and test. The full source corpus,
all existing labels/checkpoints/runs, and the live BSD35k-CS acquisition were
left untouched. The full CPU suite completed with 2,781 passed, 4 failed, 522
errors, and 2 skipped. The environment had 0 bytes free on C:; isolating a
failure reproduced `OSError: [Errno 28] No space left on device` when an
existing BSD35k-CS test tried to write its temporary WAV. Do not interpret the
full-suite result as a clean pass; rerun it after safe C: temporary space is
available. `ruff check .` and `git diff --check` passed.

**Follow-up (2026-12-03):** The full suite was rerun with `TEMP`, `TMP`, and
pytest's `--basetemp` directed to a new D: directory while C: remained full.
The result was **3,298 passed, 11 skipped**, exit code 0, in 380.08 seconds.
Thus the earlier failures were temporary-storage failures and the full suite
now passes without clearing C: or touching existing artifacts.

## Follow-up: counterbalanced review design

Before any reviewer was contacted, I noticed the first packet gave each person
all three conditions for every event. Recognizing one event in a later
audio-only/video-only clip could leak context across conditions. The first
packet and its artifacts remain preserved, but it is superseded for
modality-specific review and must not be distributed.

Built a second packet with
`scripts/package_greatest_hits_counterbalanced_review.py`. Six independent
reviewers each receive all 21 events but see only one condition per event.
Assignments rotate so each reviewer sees seven audio, seven video, and seven
AV items; every event/condition has two different reviewers. The 126 media
files are hash-bound. The six public ZIPs and restricted key are in separate,
new D: directories; no earlier packet, source corpus, label file, model, or run
was overwritten. The build used the frozen TRAIN-only source cohort, loaded no
model, used no GPU, and did not inspect validation/test or sealed-audit data.

The new `scripts/pretrained_reuse/score_greatest_hits_counterbalanced_review.py`
is pinned to the package, six offline forms, answer key, and every media hash.
It fails closed on incomplete or mismatched responses, computes per-condition
label agreement/confusion/abstention/observability/confidence and paired inter-reviewer agreement
(Fleiss' nominal κ for the rotating reviewer pairs),
and writes restricted results only outside the public package without
overwriting. Released-label agreement is descriptive and not ground truth.

No reviewer has returned judgments and none was contacted by this work, so the
label-quality gate is still open. Prepare six files separately, then run:

```powershell
$reviewdir = 'D:\CodexArtifacts\pretrained-reuse-r2-local\greatest-hits-label-observability-counterbalanced-20261203-responses'
python scripts/pretrained_reuse/score_greatest_hits_counterbalanced_review.py `
  --key D:\CodexArtifacts\pretrained-reuse-r2-local\greatest-hits-label-observability-counterbalanced-20261203-attempt-01-restricted\answer-key.json `
  --package D:\CodexArtifacts\pretrained-reuse-r2-local\greatest-hits-label-observability-counterbalanced-20261203-attempt-01 `
  --response "reviewer-a=$reviewdir\reviewer-a-answers.json" `
  --response "reviewer-b=$reviewdir\reviewer-b-answers.json" `
  --response "reviewer-c=$reviewdir\reviewer-c-answers.json" `
  --response "reviewer-d=$reviewdir\reviewer-d-answers.json" `
  --response "reviewer-e=$reviewdir\reviewer-e-answers.json" `
  --response "reviewer-f=$reviewdir\reviewer-f-answers.json" `
  --output "$reviewdir\greatest-hits-counterbalanced-review-score.json"
```

The 21-event convenience sample is still too small and nonrepresentative to
establish population label quality or product-level AV necessity. Scoring it
will be a source-quality diagnostic only; the items remain excluded from model
fitting and no model-performance claim follows.
