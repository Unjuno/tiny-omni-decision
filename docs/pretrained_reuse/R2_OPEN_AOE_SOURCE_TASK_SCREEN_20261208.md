# Open-AoE source/task screen — 2026-12-08

## Disposition

`PROMISING_CANDIDATE_NOT_ADMITTED_FOR_ACCESS`.

Open-AoE is a promising data source for a narrow egocentric video-to-action
decision task. It offers temporally localized natural-language action
annotations and a broad collection of real smartphone video. This is a better
fit for testing a real-world video action branch than the simulated RoboCasa
demonstrations, but the published card does not document an audio target and
it is not a general multimodal Decision benchmark. HoloAssist is a stronger
data-first candidate for synchronized video/audio/sensor evaluation because
its public schema includes eight streams and human-labeled mistakes and
interventions.
Its custom license makes access an explicit agreement step. No agreement has
been accepted; this screen did not fetch any dataset file or annotation
payload.

## Pinned source and license

- Hugging Face dataset: `inclusionAI/OpenAoE-2000h`.
- Pinned revision: `82dfe37fec2931901a6e4cd1ad2624a9a0b16182`.
- Hub `lastModified`: `2026-10-29T04:00:27Z`.
- `cardData.license`: `other`; `license_name`: `open-aoe-dataset-license`.
- License file at the pinned dataset revision: 3,381 bytes, SHA-256
  `407ae4f9ef446ac5f398c0559bbd69a4f14bbe50c5ac019e43e1a996bcb901ac`.
- The custom license says access/download constitutes agreement, grants use
  including commercial model training and product development with attribution,
  and requires privacy-rights compliance. Its attribution and no-endorsement
  conditions must be retained.
- The license separately subjects `hands.npz`, `camera_traj.npz`, and related
  MANO-derived files to the MANO license. This screen excludes those files.
- Official code repository revision observed: `ant-research/Open-AoE@a99354633af12c1ef152d12289d36493db6c04e7`; the code license does not replace the dataset license.

Accessing a data file would bind the person doing so to the dataset agreement.
The user must personally accept the terms before any dataset payload or
annotation content is accessed. The project must not accept it on the user's
behalf.

## Publicly documented data and label properties

The publisher reports approximately 2,000 hours from 500+ contributors and
400+ smartphone models, with 400+ scenes and 8,000+ tasks. These are source
claims, not independent counts for the pinned subset. The paper's random
100-hour sample reports 32,407 natural-language action descriptions, 175 verbs,
8,030 object strings, 135 scene labels, and 99.99% temporal annotation
coverage. Annotation is produced automatically; the pipeline describes
human-in-the-loop correction and human inspection of a sampled subset. It does
not report an independent annotator agreement score in the reviewed source.
The data card's action schema includes segment timing, verb, object, acting
hand, description, bounding box, and confidence, but no action annotation was
opened in this screen.

The Hub page reports a 23 TB dataset and exposes only a `train` viewer split.
The dataset viewer currently fails when combining `video_info.json` files with
different schemas. This indicates real schema heterogeneity to audit, not
evidence that labels or videos are invalid. One pinned example directory was
queried for file-list metadata only: `raw_video.mp4` is 90,053,164 bytes,
`video_info.json` is 511 bytes, and its action-annotation JSON is 4,663 bytes.
These sizes do not estimate a representative subset or establish group
independence.

## Fit to the project and missing evidence

The source could support a video-plus-text action-selection diagnostic by
turning temporally localized action descriptions into supplied choices. Before
that conversion is valid, a new task contract must define candidate generation
and preserve hard, semantically close negatives. It must compare video-plus-
text with text-only, video-only, option-only, and shuffled-video controls; raw
action recognition is not enough to show video grounding.

The following gates remain open:

1. User personally accepts the dataset license and approves a bounded data
   use. No payload access is allowed before that step.
2. A metadata audit identifies anonymized contributor, parent recording,
   source-video lineage, and segment IDs. Split by contributor and parent
   recording; prove zero overlap across train, validation, and sealed audit.
3. Audit temporal annotation consistency, confidence distribution, missingness,
   task/verb/object balance, and human-review provenance on an approved subset.
   Preserve all samples; do not filter difficult examples based on model
   outcomes.
4. Establish exact file sizes and an affordable, source-group-diverse subset.
   The full 23 TB release is not a local acquisition target. Current machine
   free space is about 3.08 GB on C: and 37.06 GB on D:; actual data bytes have
   not been downloaded.
5. Freeze a supplied-option Decision task, group split, and matched baseline
   controls before fitting. The reviewed card and task schema do not document
   audio input or targets, and multi-output motion losses are not available
   from action text alone. HoloAssist has a separate source screen and is the
   better next candidate for synchronized multimodal task evaluation. Do not use
   MANO-derived targets unless their separate license is resolved.

## Access and compute record

- Source metadata and public documentation only.
- No dataset videos, action annotation files, participant records, model
  checkpoints, validation/test labels, or sealed audit were read.
- No dataset payload was downloaded; no feature extraction, fitting, or GPU
  operation was performed.
- No paid compute, account information, or access request was used.

## Primary sources

- [Pinned Hugging Face dataset card](https://huggingface.co/datasets/inclusionAI/OpenAoE-2000h/tree/82dfe37fec2931901a6e4cd1ad2624a9a0b16182)
- [Pinned dataset license](https://huggingface.co/datasets/inclusionAI/OpenAoE-2000h/blob/82dfe37fec2931901a6e4cd1ad2624a9a0b16182/LICENSE)
- [Open-AoE technical report, arXiv:2607.14183v2](https://arxiv.org/html/2607.14183)
- [Official Open-AoE code repository](https://github.com/ant-research/Open-AoE/tree/a99354633af12c1ef152d12289d36493db6c04e7)
