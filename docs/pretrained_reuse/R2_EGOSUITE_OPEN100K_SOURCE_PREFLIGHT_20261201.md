# R2 EgoSuite-Open100K source preflight — 2026-12-01

## Disposition

`CANDIDATE_REVIEW_NOT_ADMITTED`. EgoSuite is the first new candidate in this
pass with an official commercial-training claim and a data shape that can
support distinct video-to-pose and video-to-event outputs. It is not yet an
approved corpus or a quality result. Do not fetch the gated sample or accept
its access conditions until the owner approves submitting the requested
identity and use information. No media, manifest rows, event annotations,
features, or model outputs were accessed.

## Pinned public source metadata

The Hugging Face dataset API was queried read-only on 2026-12-01. The dataset
card repository snapshots and pinned README hashes are:

| Dataset | Repo revision | Updated | Pinned README SHA-256 |
|---|---|---|---|
| `LightwheelAI/EgoDemo` | `407b960db2fe1c91b75854848d49c5cf920f68b9` | 2026-10-10T01:18:07Z | `80573007861e7ca92be70fd304264ed0f512a4b0a8e59a884342012a8ca6177d` |
| `LightwheelAI/EgoStandard` | `c7ab4df6a4e8d9fa595cf0657a1d11f3751cff12` | 2026-10-14T12:02:41Z | `fa7f3be33f0b37c70b135a11248cacb4feeebf4b2ff04674b303bc5d6815cd0b` |
| `LightwheelAI/EgoPro` | `3f71c7e2df7dd40a7bccd59e8ab37d22d442d141` | 2026-10-10T01:15:03Z | `eae42a63090b2983e7a08ac4a9c3eea3430e51a454dafea7a1c74fe49685d606` |

All three public cards declare `commercial-training-no-resale-v1.0` and
`license: other`; the exact terms are not fully visible without accepting the
access gate. The EgoDemo card asks for full name, work email, affiliation,
planned use, and research/product area. This screen did not submit those
fields or accept terms. Its privacy section says participants consented to
collection, annotation, controlled release, and license-permitted uses, and
that recordings were de-identified with human verification. That is a useful
publisher statement, not an independent privacy or downstream-weight-rights
audit.

Official sources:

- [EgoDemo dataset card](https://huggingface.co/datasets/LightwheelAI/EgoDemo/tree/407b960db2fe1c91b75854848d49c5cf920f68b9)
- [EgoStandard dataset card](https://huggingface.co/datasets/LightwheelAI/EgoStandard/tree/c7ab4df6a4e8d9fa595cf0657a1d11f3751cff12)
- [EgoPro dataset card](https://huggingface.co/datasets/LightwheelAI/EgoPro/tree/3f71c7e2df7dd40a7bccd59e8ab37d22d442d141)
- [Publisher release announcement](https://huggingface.co/blog/LightwheelAI/egosuite-open100k)

## Why this candidate is worth a data audit

The publisher describes EgoDemo as a 50-hour sample spanning four annotated
subsets plus two raw-video variants. The full release page distinguishes 10,000
hours currently available from 100,000 hours planned. EgoStandard pairs
head-view video with synchronized 3D hand pose; its body subset adds full-body
pose. EgoPro adds synchronized wrist video. Temporal event-level semantic
annotations are only present on selected subsets. The card says LeRobot and
MCAP are alternate encodings of the same episodes and provides a shared
`source_episode_uuid`; these must be deduplicated before counting examples.

This is a potential fit for separate but related outputs from a shared video
representation:

1. temporally aligned hand/body pose prediction (continuous loss), and
2. event/subtask identification or next-event choice (classification loss),

but only if the actual annotation files establish target provenance, temporal
alignment, missingness, and adequate quality. Pose may be estimated rather
than directly measured; event annotation provenance is not fully stated in the
public summary. The source has no audio stream, and the public card does not
establish a human-authored supplied-option Decision label. It would support a
narrow video-plus-pose task, not full Omni Decision quality.

## Data-quality gates still open

- Exact source-group counts for the 50-hour sample and each annotated subset;
  do not transfer full-release task/scene claims to the sample.
- Whether stable scene, collector/person, episode, and task identifiers support
  independent train/validation groups. `source_episode_uuid` alone does not
  establish scene/person independence.
- Cross-format and raw/annotated duplicate mapping using source IDs and media
  hashes; never count alternate encodings as new episodes.
- Actual schema, temporal alignment, pose quality flags, event-label authorship,
  annotation coverage, missingness, and target support.
- Whether a fixed task can meet the provisional 1,000-example / 200-independent-
  group gate. Current public pages do not prove it.
- The full custom terms, especially weight/artifact distribution, derivative
  database, attribution, and no-resale requirements.
- Storage and local runtime budget after a small metadata-only file inventory;
  no bulk download should be inferred from the claimed corpus size.

## Decision and next action

EgoSuite is a promising **video + pose/sensor data lead**, not an admitted AV
source. If access is approved, the first operation should be a bounded
metadata/manifest-only audit in a new external artifact directory: pin the
resolved data snapshot, inventory actual subsets and group IDs, hash source
manifests, quantify missing labels and duplicate identities, and freeze one
train-only task contract. No model fit should occur until that audit passes.
Then compare persistence/task-prior, pose-only, video-only, and joint controls
on source-grouped splits. The shared-latent multi-output hypothesis is tested
only if both targets are valid and joint input adds value over the controls.

The existing RoboCasa, CREMA-D, Ego4D, HubEgo, and other screened records were
left unchanged. No GPU, cloud, or paid compute was used.
