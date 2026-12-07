# VizWiz train-only blinded visual-observability packet — 2026-11-29

## Status

A reviewer-ready offline packet has been generated from the frozen VizWiz
**train split only**. The response template is blank. No human observations have
been collected or analyzed, so visual observability remains unknown. Do not
open the private label key until all responses are completed and the response
CSV is frozen and hashed.

This review is intended to check whether the question can be answered from the
image and whether image quality or framing obscures the required evidence. It
does not change the frozen labels, discard difficult rows, or reuse the
model-selected validation set.

## Design and safeguards

- 60 image/question cards, sampled deterministically with seed 17.
- 8 items each from five train-only crowd strata: label 0 with crowd majority,
  label 0 tied, label 0 conflicting, label 1 with crowd majority, and label 1
  tied.
- 10 additional pairs from distinct normalized-question groups where the same
  question has one label-0 and one label-1 example. Each pair uses different
  exact image hashes.
- Singleton items use distinct normalized-question groups. All 60 selected
  images have distinct exact media hashes.
- The public HTML shows only an opaque review ID, the image, and its question.
  The response CSV has no labels or crowd answers. Reviewer fields are visual
  answerability (`answerable`, `unanswerable`, `unclear`), question/image
  relevance, image quality, confidence, and an optional note that must not
  contain personal details.
- The answer key and source image references are stored in a separate local
  directory. The generator refuses output paths inside the Git repository or
  existing output directories, verifies the frozen train and split hashes,
  checks the image identity map and download receipt, and hashes each selected
  ZIP member before making a thumbnail.
- Only selected annotated train ZIP members are read; no extra unannotated
  members, validation/test annotations, publisher test set, or sealed audit
  are accessed. Images and questions remain outside Git.

The sample is deliberately stratified, not a representative prevalence
sample. It can reveal label/observability failure modes but cannot estimate
dataset-wide error rates or prove independent human agreement from one
reviewer.

## Local artifacts and integrity

Packet directory:
`D:\CodexArtifacts\pretrained-reuse-r2-local\vizwiz-train-observability-packet-20261129-attempt-02\`

Open `review.html` offline. Enter judgments in `responses.csv`, then preserve
and hash the completed CSV before consulting the private key at:
`D:\CodexArtifacts\pretrained-reuse-r2-local\vizwiz-train-observability-key-20261129-attempt-02\answer-key.json`.

| Receipt | Value |
|---|---|
| Train JSONL SHA-256 | `7526cfeec4dd6c35ffec18816a421ea1ecb1fb12a6ca364c5b97834fc6230738` |
| Split manifest SHA-256 | `86d065c347e0d1db4f6c093f118d90205c41a05806b192e1a7ff5fc6b8a7964f` |
| Image identity manifest SHA-256 | `feda6851aae8fd061803ec1f32476d3a5c58bb9cc96b6e2a295061208b993dba` |
| Publisher image archive SHA-256 (previously fully verified receipt) | `f31d712fe0bd6b136b100b7d5677b0006dcda64704f0b5f7af2f5f1373215d74` |
| Public packet manifest SHA-256 | `bd09b583a617576b67ef58ee6562b95080520adab6a1e3fa373e16545aa4e758` |
| Review HTML SHA-256 | `ff3e3692f996c9dd983ae1be09d109938047d24ae9905524d32bcbe231e66db7` |
| Blank response CSV SHA-256 | `8ef4d6638073e003759ca94a996671413b4de88cadfcf460d907d1486d24cb45` |
| Private answer-key SHA-256 | `6ee1c899213991371fd2581aeee57fb188aa6cedd0c034c2027ee4e313b58a38` |
| Generator source commit | `f635df790b9c9bd598524c2e023a63ac33781684` |
| Generator SHA-256 | `6d915ad7b67e9a381ca5b62cad4cd04a109638ef1a38a096b31f18e1ed3cf3aa` |

The packet contains 60 resized JPEG thumbnails (3,710,163 bytes total); all 60
response rows are blank. The manifest certifies that publisher validation/test
annotations and sealed-audit labels were not loaded. The identity of each
selected image was verified against the prior full-archive audit while reading
only that member from the archive.

## Reproduction and tests

The builder is `scripts/build_vizwiz_train_blinded_review.py`; its CPU tests
are in `tests/test_build_vizwiz_train_blinded_review.py`. The tests verify
label separation, blank response rows, train-only filename and hash guards,
deterministic sampling, and refusal to overwrite existing output. Ruff passed;
the full CPU suite passed with 3,110 passed and 11 skipped. Both packet
generation runs used the committed builder source at `f635df790b9c9bd598524c2e023a63ac33781684`.

This packet is not an independent evaluation or a model result. The visual
observability gate remains open until a reviewer completes the blind form; if
no independent reviewer is available, record the gate as `UNKNOWN` and do not
use the packet's sampling strata as model-selection data.

## Supplementary AI-only blind screen — 2026-12-07

One AI assistant completed a single-pass visual review of the same 60
train-only image/question cards, using only the displayed question and image.
The reviewer did not see per-item publisher labels or crowd votes before the
response file was frozen and hashed. The response file is kept outside Git at
`D:\CodexArtifacts\pretrained-reuse-r2-local\vizwiz-train-observability-review-20261207-attempt-01\responses.csv`
with SHA-256
`f2f643b46ba7abbf10e3e7884e9004bda3887a81af6bbee33c7078b426466a8a`.
Only after that hash was fixed was it compared with the separately held key;
the key's SHA-256 matched the recorded
`6ee1c899213991371fd2581aeee57fb188aa6cedd0c034c2027ee4e313b58a38`.

| Measure | Count |
|---|---:|
| Visual answerability: answerable / unanswerable / unclear | 19 / 21 / 20 |
| Question-image relation: relevant / not relevant / unclear | 41 / 13 / 6 |
| Image quality: clear / blurred / misframed / occluded / privacy-redacted / other | 16 / 25 / 10 / 1 / 1 / 7 |
| Definite AI judgment matching publisher binary label | 28 / 40 (70%) |

The comparison is descriptive only: the 60 items were deliberately stratified,
not sampled to estimate population rates, and a single model-assisted reviewer
is not an independent human adjudication. Eighteen items had a 5–5 crowd vote
tie in the key; among the 16 with an unanswerable crowd majority, the reviewer
called 10 unanswerable and 6 unclear. This supports preserving uncertainty and
reviewing visual observability, not relabeling or dropping examples. No
publisher validation/test or sealed-audit labels were used. The independent
human-review gate remains `UNKNOWN`, and the AI judgments were not used for
training, checkpoint selection, or benchmark claims. Aggregate receipt:
[`vizwiz-blinded-observability-review-20261207.json`](../../manifests/pretrained_reuse/vizwiz-blinded-observability-review-20261207.json).

A subsequent audit found at least one clear reviewer miss: card
`review-411857c8ee7a` asks for a page number and the page number is visibly
present, but the frozen AI response says `unanswerable`. The response was not
edited after unblinding. This is direct evidence that the 70% agreement figure
must not be treated as a reviewer accuracy estimate or as evidence that a
publisher label is wrong.
