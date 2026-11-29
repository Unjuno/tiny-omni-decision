# Wake Egocentric 100h metadata-only task-data screen (2026-11-30)

## Decision

Do not use this release for the next supervised multimodal Decision or
multi-output training run. It is a promising video-plus-IMU representation
source, but its current task annotations do not provide adequately supported,
balanced independent outcome labels for the proposed evaluation. No media was
downloaded and no model was fitted.

The screen is intentionally data-first: the existence of 100 hours and 10.8M
frames does not establish that the dataset can teach or measure the desired
decision behavior. The metadata has task titles, instructions and three task
categories, but no success/failure outcome, no measured robot action, no hand
tracking, and no audio. The schema's `action` and `observation.state` values
are zero-filled in this release. It therefore cannot supervise speech,
drawing, manipulation/action quality or task success as distinct output
branches. It could support exploratory video/IMU representation work, but that
alone would not validate those output heads.

## Pinned source and local metadata

- Source: [`wake-inc/egocentric-100h`](https://huggingface.co/datasets/wake-inc/egocentric-100h)
- Revision: `215e5c207b94b82bb023a3715c659b62b5652168`
- Declared license: Apache-2.0.
- The source's acceptable-use terms prohibit identifying, tracking or
  profiling people, surveillance, and inference of identity, location or
  personal attributes. Any future use must stay on the task/activity side of
  that boundary.
- Metadata was fetched to
  `C:\CodexArtifacts\pretrained-reuse-r2-local\wake-egocentric-100h-metadata-screen-20261130-attempt-01`.
  `README.md`, `SHA256SUMS` and four small metadata files were acquired; no
  videos or frame-level parquet were downloaded.

| File | Bytes | SHA-256 |
|---|---:|---|
| pinned `README.md` (dataset card/license) | 27,165 | `b2c2407b39a7bbc0c2e44b573ce27fd1c08bace4793c8330214e9a1e9dbdc6ce` |
| `SHA256SUMS` | 201,458 | `0f22afbc6efaeccf31a4557bbecc1c5f2d53b9c79d1b7b54bd1361e31958f157` |
| `meta/info.json` | 2,352 | `929ae0d47f66de3a90477d353efcc7864b47a2863a40453bae2bfc33bbc6da8e` |
| `meta/stats.json` | 2,390 | `37558e7db5c080df1a82393231b856caf3ba907b23e9f70cb29594a10055e335` |
| `meta/tasks.parquet` | 7,086 | `1b4fd67cd7bf70e4d0a4bad6f88b525d0fe15bbbd14486f31f38accb21c15ad0` |
| `meta/episodes/chunk-000/file-000.parquet` | 1,347,502 | `332d7ebae087dcb1df2fd99b9418f119fe79dcfe0325f89f1ea9b9cdab08baee` |

The four downloaded metadata files matched their entries in pinned
`SHA256SUMS`. The card itself is pinned to the same repository revision and
its raw-file SHA-256 is recorded above (`README.md` is excluded from that
checksum list).
The pinned metadata reports 926 episodes, 10,832,086 frames, 160 task IDs,
448 contributor IDs, and a single publisher `train` split. It describes
video with time-aligned accelerometer, gyroscope and orientation signals; it
does not include audio. The full media release is about 492 GiB, so no media
acquisition is justified for the current disk budget or task-label evidence.

## Group-split feasibility only

The following is a deterministic *feasibility estimate*, not a released split,
corpus or sealed audit. Contributor IDs were sorted, shuffled with Python
`random.Random(17)`, and assigned 70/15/15 by contributor. All episodes for a
contributor were kept together. It establishes only approximate support under
that simple grouping rule; it is not stratified or suitable for checkpoint
selection.

| Illustrative partition | Contributors | Episodes | Household | Micro tasks | Commercial |
|---|---:|---:|---:|---:|---:|
| train | 314 | 648 | 307 | 313 | 28 |
| validation | 67 | 146 | 65 | 74 | 7 |
| held-out feasibility slice | 67 | 132 | 58 | 71 | 3 |

The complete metadata has 430 Household, 458 Micro task and only 38 Commercial
episodes; the random grouped partition leaves three Commercial examples in
the held-out slice. This cannot support a stable three-class quality claim.
There are 160 task IDs across 926 episodes (5.8 episodes per task on average),
so task-identity generalization would be sparse as well. A task-name/category
input would also expose the category label directly; any future category task
must include a text-only shortcut baseline and a sensory-only comparison.

## Implication for the multi-output proposal

Different branch losses only create useful specialization when each branch has
valid, sufficiently varied, correctly aligned supervision. This release's
metadata does not justify adding speech, drawing, action-quality or outcome
heads. Its IMU stream could eventually support a separate self-supervised
temporal-prediction objective, but first a small metadata/media pilot must
verify synchronization, sensor coverage and contributor-grouped task support.
Do not interpret that auxiliary prediction as evidence of decision accuracy.

Keep the existing Perception Path A findings as exploratory: on that corpus,
the multi-output runner has video/text Decision labels, sparse action
annotations and a latent-prediction target, but the completed Decision runs
overfit and minority reasoning types are weak. The new idea does not repair
those labels or split limitations by architecture alone. The next R2 gate is
to admit a rights-cleared source with task-level labels that match the proposed
outputs, enough contributor/scene groups per class, and explicit sensory-only,
text-only and modality-perturbation controls before fitting another model.

## Scope and reproducibility

- Read-only source screen; metadata only.
- No contributor identifiers or task texts are reproduced in this report.
- No media, frame-level data, model weights or checkpoints were changed.
- No GPU, training, validation selection, sealed audit, or paid compute was
  used.
- No license acceptance or personal-information submission was needed.
- Split counts above are reproducible from the pinned episode metadata using
  the stated contributor grouping and seed, but must not be reused as an
  official benchmark split.
