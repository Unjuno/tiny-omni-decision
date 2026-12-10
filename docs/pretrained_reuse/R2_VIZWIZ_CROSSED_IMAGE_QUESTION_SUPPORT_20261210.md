# VizWiz TRAIN crossed image/question support — 2026-12-10

## Finding

The frozen VizWiz internal TRAIN split can show that a repeated question's
answerability changes across images. It does not contain an observed,
counterbalanced 2-image × 2-question XOR checkerboard that would let this
experiment establish that a decision requires the interaction of both inputs.
This is a task-support limitation, not evidence that the model architecture
cannot fuse image and text.

Using the publisher's binary target and the exact JPEG-byte identities:

| Minimum crowd votes supporting the publisher target | Eligible rows | Stable image/question cells | Question groups with both labels across images | Exact images with both labels across questions | Fully observed crossed checkerboards |
|---:|---:|---:|---:|---:|---:|
| 0/10 | 15,392 | 15,322 | 360 | 54 | **0** |
| 6/10 | 14,595 | 14,540 | 315 | 45 | **0** |
| 8/10 | 11,395 | 11,356 | 172 | 15 | **0** |

At threshold 0, six exact normalized-question/JPEG cells contain conflicting
publisher labels. At threshold 6, one such cell remains; at threshold 8, none
remain. A checkerboard requires two distinct normalized questions and two
distinct exact images, all four observed cells to have one unambiguous target,
and both the row and column labels to reverse. No such combination exists at
any of the three prespecified crowd-support thresholds.

The 8/10 subset still has 172 question groups with both labels across images,
so the target is image-conditioned on repeated questions. The scarcity of
same-image, different-question evidence and absence of a complete crossed
grid mean this split cannot cleanly measure image/text interaction benefit
under a balanced counterfactual design. Do not invent labels for unobserved
image/question pairs or treat one-input ablations as a complete proof of
multimodal necessity.

## Method and scope

The audit read exactly 15,392 rows from the frozen internal `train.jsonl`
split. Questions were grouped using the repository's existing NFKC, casefold,
whitespace-collapse and trim normalization. Each image reference was mapped
to its exact JPEG-byte SHA-256 using the previously frozen identity map.
Crowd support is the number of the ten recorded votes agreeing with the
publisher's binary answerability label. Cells with conflicting publisher
labels were excluded from checkerboard construction. Threshold 0 retains all
rows but still excludes internally contradictory cells.

No image pixels, publisher validation/test labels, sealed-audit data, model,
predictions, or GPU were accessed. No rows or labels were changed; no training,
checkpoint selection, or model evaluation occurred. Results are limited to
this existing development TRAIN split and do not estimate quality on new
people, images, tasks, or modalities.

## Reproduction and artifacts

The script verifies the exact TRAIN JSONL and identity-map hashes and fails
closed if any TRAIN image lacks exact media identity. It emits aggregate
counts only and creates the result file exclusively:

```powershell
python -m scripts.pretrained_reuse.audit_vizwiz_crossed_image_question_support `
  --train-jsonl D:\CodexArtifacts\pretrained-reuse-r2-local\vizwiz-splits-20261129-attempt-01\train.jsonl `
  --identity-map D:\CodexArtifacts\pretrained-reuse-r2-local\vizwiz-train-image-audit-20261129-attempt-01\image-identities.json `
  --output C:\CodexArtifacts\pretrained-reuse-r2-local\vizwiz-crossed-image-question-support-20261210-attempt-01\result.json
```

- Internal TRAIN JSONL SHA-256: `7526cfeec4dd6c35ffec18816a421ea1ecb1fb12a6ca364c5b97834fc6230738`.
- Exact-image identity map SHA-256: `feda6851aae8fd061803ec1f32476d3a5c58bb9cc96b6e2a295061208b993dba`.
- Publisher TRAIN annotation SHA-256: `f0725d0dfa790c48ee27fc3884a2a5d39dd79594da7b40a3a02e0612614ab351`.
- Result: `C:\CodexArtifacts\pretrained-reuse-r2-local\vizwiz-crossed-image-question-support-20261210-attempt-01\result.json`.
- Result SHA-256: `1b8279199fda2971e5320a5160ad451dae88c41d7ec3bf2779431783def4cf53`.
- Analysis script SHA-256: `0d16590cf8f3596c2214ddefc78d67d42bb41fab09c19586e7d23bf06a44b5b5`.
- Machine-readable receipt: [`vizwiz-crossed-image-question-support-20261210.json`](../../manifests/pretrained_reuse/vizwiz-crossed-image-question-support-20261210.json).

Next, use a naturally observed, group-disjoint task with adequate crossed
support if the claim to test is both-input necessity. Until then, retain the
existing VizWiz result only as task-specific image-conditioned answerability;
do not expand the model architecture based on this dataset's missing
counterfactual combinations.
