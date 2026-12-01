# R2 audio-video source admission screen — 2026-12-01

## Decision

Do not admit AVQA or the Audio-Visually Indicated Actions dataset (AV-Actions)
for product-directed fitting. AVQA is the closest screened candidate to a
human-authored, supplied-option audio-video Decision task, but its stated
terms are limited to personal/classroom, noncommercial use and require
permission for redistribution; its media are VGGSound YouTube clips. AV-Actions
has synchronized audio/video and 14 sound-producing actions, but the official
access terms restrict use to noncommercial research/education and require an
institutional request. Neither source clears the project's product-directed
rights gate. No questions, labels, media, or feature payloads were downloaded
or inspected.

This is a metadata-only source screen. It does not alter prior AV experiments,
their splits, or their conclusions.

## AVQA

The official [AVQA project page](https://mn.cs.tsinghua.edu.cn/avqa/) describes
human-authored four-choice question-answer pairs and a `question_relation`
field with `View`, `Sound`, and `Both` categories. It explicitly sources raw
clips from VGGSound and supplies YouTube IDs, timestamps, and train/test
metadata. Its own license section grants personal or classroom use without
commercial advantage and says copying, republication, or redistribution
requires specific permission and/or a fee. This is not a grant for this
product-directed development path, and the page does not clear the underlying
YouTube media. We did not open its annotation download or raw-video index.

The task design is potentially valuable for a future rights-cleared AV study:
the `Both` subset makes a modality-necessity test possible in principle. It
would still need a pinned annotation revision, group/near-duplicate audit,
option-only and single-modality controls, label review, and explicit clearance
for both annotation and media before use.

## AV-Actions

The official [AV-Actions page](https://pavis.iit.it/audio-visually-indicated-actions-dataset)
describes 378 synchronized audio-video sequences, 9 participants, 14 actions,
and three noise conditions. Access is offered only to researchers and
educators for noncommercial research/education through an institutional
request. Its classes are designed so the sounds are indicative of the actions;
the page does not establish a task that requires both modalities, so
missing/shuffled-input controls would be required even if compatible terms
became available. No request was submitted and no payload was accessed.

## RoboCasa data-scale check

To check a rights-compatible temporal source, the official RoboCasa revision
`e1e5355827e76b937255d252d053017e9a225bbd` was re-audited at the registry
metadata level. The 317 registered names include 300 pretraining-human tasks,
50 target-human tasks, and 34 with both human splits (18 atomic, 16 composite).
The official [dataset overview](https://robocasa.ai/docs/build/html/datasets/datasets_overview.html)
reports 482 hours of human pretraining demonstrations over 300 tasks and 2,500
pretraining kitchens, and 193 hours over 50 target tasks and 10 held-out target
kitchens. This is useful scale for video/state/action research, but it has no
audio and is not a paired-AV source.

The pinned registry and Box-link index were saved outside Git under
`C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-task-catalog-preflight-20261201-attempt-01\`:

| Receipt | SHA-256 |
| --- | --- |
| `dataset_registry.py` | `23e8e31bb56bae80de86c34eafadfe32dd1e1eba6608376152ba9fdda5532a4b` |
| `box_links_ds.json` | `f6544237349efdf2961657200e817f68c3d34139350c90559611ddd926451c8f` |
| `task_catalog_summary.json` | `531440a2ba57f0e98f7816936245b965ae94cf90db69f5f9b58e3e897e0f6232` |

One-byte HTTP Range probes (206) confirmed these archive sizes without
downloading media:

| Task | Pretrain human | Target human |
| --- | ---: | ---: |
| CloseBlenderLid | 129,208,320 B | 691,466,240 B |
| NavigateKitchen | 503,367,680 B | 474,685,440 B |
| LoadDishwasher | 319,201,280 B | 1,658,961,920 B |
| StirVegetables | 427,714,560 B | 1,757,286,400 B |

The selected-range receipt is `selected_archive_range_probes.json`, SHA-256
`7a95af327b8fd5f44e675d5175174ae554fb4f12cef743eb8170824c4656bcde`. Exactly
one response byte was read per archive. No archive was downloaded. The target
data has only ten held-out kitchens, so acquiring more target bytes would not
by itself create many independent evaluation groups. RoboCasa remains a
narrow temporal-action candidate; adding its tasks does not close the
audio-video gate or justify another fusion architecture.

## Next data gate

Continue searching for a product-compatible, rights-cleared synchronized
audio-video (or audio-video-sensor) source with human-labeled supplied-option
decisions and enough independent source groups. Before media or labels are
opened, pin the source revision and terms, define the decision contract, and
freeze group/identity exclusions. Do not substitute a large corpus with
uncleared media, or use accuracy on an exposed split as a clean quality claim.

## SONIC-O1 follow-up screen (2026-12-01)

SONIC-O1 is a promising task-shape lead, but it is **not admitted** for this
product-directed path. Its official project and dataset pages describe 231
videos, 1,335 evidence-grounded multiple-choice questions (four answers plus
"Not enough evidence"), 3,392 temporal-localization questions, and 4,958
human-verified annotations across 13 conversational topics. This is closer to
the desired audiovisual Decision contract than robotics action imitation.

The dataset card, however, limits access and use to academic entities for
non-commercial academic research or Vector Institute sponsors/partners. It
also requires attribution and product notices. The public card does not
establish that this project qualifies for either access category, nor does it
clear rights for the underlying source videos. Therefore do not download or
open its data under the current product-directed objective. The reported 231
videos do not establish 231 independent source groups; group identity, grouped
split integrity, and whether each MCQ truly requires both audio and video
would still need auditing if a suitable license were obtained.

This was a metadata-only review of the official [project page](https://vectorinstitute.github.io/sonic-o1/),
[dataset card](https://huggingface.co/datasets/vector-institute/sonic-o1), and
[source repository](https://github.com/VectorInstitute/sonic-o1). No
annotations, media, model, or evaluation split were downloaded or opened. No
license was accepted and no access request was made. The candidate is retained
as a rights-gated lead, not as a usable training or evaluation set.
