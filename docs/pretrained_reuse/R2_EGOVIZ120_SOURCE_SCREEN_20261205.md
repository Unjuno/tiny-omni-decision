# EgoViz-120 metadata-only source screen — 2026-12-05

## Decision

NOT_ADMITTED_FOR_FIT.

EgoViz-120 is potentially relevant for a narrow real-world video + sensor
action task, not an audio/video/text Decision task. Its scale looks large at the
clip level, but the public index contains only **180 capture-session groups**.
That is below the repository's provisional 200-group screening floor before
considering per-class support. The publisher states that labels are model-generated and not human-verified;
field-specific provenance for category versus action-phase labels is not
separately reported. More model capacity or extra losses cannot correct these
data limitations.

## What was inspected

Metadata only:

- Pinned dataset-card revision:
  https://huggingface.co/datasets/humaidtech/EgoViz-120/commit/7a84ecd3411b9f219b02f273c438f1ea12d74f52
- The public bucket's index.parquet only: 870,961 bytes, Xet hash
  b62d08cdfb4932063cbeec6ec56a959b790903661e5ea7c267cae6592aeae088,
  local SHA-256
  c83126637cc24a7ac2b3600724b50cf9c53966b9b098acc57d5534e14ade1074.
- The card declares CC BY 4.0, 5,392 clips, 12 activity categories, and 120.4
  hours. It describes synchronized ego/wrist video, depth, IMU, hand pose,
  odometry and action-phase channels. The listed channels contain no audio.
- The card says group_id denotes a capture session sharing a worker, site and
  lighting condition. It does not report person-level support or an official
  train/validation manifest.
- The publisher says camera wearers consented to recording and public release,
  with face blurring, and explicitly lists model-generated,
  non-human-verified labels as a limitation.

The raw action-phase payload, videos, depth, IMUs, and per-clip JSON files were
not fetched or opened. No public test labels, model, GPU or sealed evaluation
were accessed. The index includes category-aligned title/description fields;
exclude them from visual/sensor category prediction to avoid shortcut leakage.

## Group and class support from the index

| Activity category | Clips | Capture sessions |
|---|---:|---:|
| Cleaning kitchen | 136 | 25 |
| Cleaning restroom | 332 | 54 |
| Cleaning windows | 172 | 37 |
| Cooking food | 193 | 10 |
| Managing laundry | 210 | 13 |
| Managing trash | 208 | 69 |
| Mopping floor | 1,595 | 140 |
| Organizing items | 279 | 102 |
| Preparing cleaning supplies | 790 | 132 |
| Preparing food | 541 | 25 |
| Sweeping floor | 159 | 58 |
| Wiping surfaces | 777 | 115 |

There are 180 capture-session IDs across 5,392 clip rows and 369 sequence
IDs, with no missing clip/category/session/sequence identifiers. The card
does not provide person IDs or cross-session worker mapping, so 180 is an
upper bound on independent people, not a confirmed count. The clip-count
imbalance ratio is 11.73:1 (mopping floor vs cleaning kitchen). Capture-session
support ranges from 10 (cooking food) to 140 (mopping floor); these per-class
counts overlap because a session can contain multiple categories. These are
source-support counts, not independent people, performance metrics, or a
frozen split.

## Data-quality implications

1. The primary gate is label reliability. The publisher says labels are
   model-generated and not human-verified, without field-specific provenance.
   Any future use needs a blinded, stratified human audit of action phases
   and category labels.
2. The number of capture sessions is below the current screen. The 5,392 clips
   are repeated windows from 180 sessions, not 5,392 independent samples.
3. Per-category support is weak for several tasks. Cooking and laundry have
   only 10 and 13 capture sessions. A random clip split would leak workers,
   sites and lighting.
4. Do not pass activity title/description or skill/object fields to a
   visual/sensor readout for the same activity label.
5. This source cannot evaluate audio. Its 7.25-TB media payload is not
   justified before labels and independent support improve.
6. The publisher declares CC BY 4.0 and participant consent. This is a positive
   source-screen signal, not a substitute for checking exact rights,
   attribution requirements and consent scope before any media acquisition or
   model use.

## Reproduction

The CPU-only summarizer requires pyarrow and reads only chunk_id, category,
group_id and sequence_id from the Parquet index. It emits aggregate counts and
does not download files. The raw index remains outside Git at
D:\CodexArtifacts\pretrained-reuse-r2-local\egoviz120-source-screen-20261205-attempt-01.
The machine-readable receipt pins the dataset-card revision, Xet hash, index
SHA-256, summary, runtime and access scope.

Re-run command:

    python scripts/pretrained_reuse/audit_egoviz120_index.py --index D:\CodexArtifacts\pretrained-reuse-r2-local\egoviz120-source-screen-20261205-attempt-01\index.parquet --output manifests/pretrained_reuse/egoviz120-source-screen-20261205.json --source-card-revision 7a84ecd3411b9f219b02f273c438f1ea12d74f52 --index-xet-hash b62d08cdfb4932063cbeec6ec56a959b790903661e5ea7c267cae6592aeae088 --expected-sha256 c83126637cc24a7ac2b3600724b50cf9c53966b9b098acc57d5534e14ade1074 --repository-commit 57d4544478c434228cb8effad8efc14ce350a524

Primary source: the official EgoViz-120 dataset card and public bucket index.
https://huggingface.co/datasets/humaidtech/EgoViz-120
https://huggingface.co/buckets/humaidtech/EgoViz-120

No media, user worktree, prior run or checkpoint was modified. Keep this source
out of fitting unless labels are independently verified and a future data gate
accepts the limited 180-session support.
