# Charades video source gate — 2026-12-01

## Decision

Charades is **not admitted for product-directed fitting**. It is a plausible
video-only temporal activity source: the official Charades Challenge describes
9,848 videos, 157 activity categories, and multi-label activity recognition
and localization. The pinned dataset card reports 267 recording subjects,
subject and scene fields, descriptions, and action timings. These are useful
data properties, but the source is deliberately acted indoor activity and
does not provide an audio/video joint target.

The licensing information reproduced by the pinned card is explicitly
“License for Non-Commercial Use.” It limits use to academic, nonprofit, or
government-sponsored researchers and says commercial use requires contacting
AI2. The official license URL currently redirects to the AI2 landing page,
so the text could not be independently fetched from the publisher host during
this screen. Given the explicit noncommercial terms, Charades must not be used
for this product-directed goal unless AI2 provides written permission covering
the intended model development. No contact was sent.

## Pinned source and task shape

- Official challenge page: <https://vuchallenge.org/charades.html>.
- Dataset paper: Sigurdsson et al., *Hollywood in Homes*:
  <https://arxiv.org/abs/1604.01753>.
- Pinned dataset-card copy: `HuggingFaceM4/charades` revision
  `a9a9e7a8a2dc35bdb905b3df9d7a44cd60dfa2de`.
- The card identifies 7,985 train and 1,863 test records, while the official
  challenge page describes train/validation data and a separate 2,000-video
  challenge test. Exact split correspondence and subject-disjointness were not
  verified from annotation payloads; do not assume either.
- The official challenge page lists 480p video at approximately 13 GB; other
  mirrors list different archive sizes. No archive size is used as a storage
  commitment because the official files were not inspected.

## Access boundary

This was a metadata and license screen only. No dataset archive, annotation
payload, video, evaluation label, or model was downloaded or read. No GPU or
training was used. The source is rejected on the existing product-use gate;
it is not a request to obtain an exception or a reason to weaken license
requirements.

## Next action

Prioritize a video source with explicit product/model-development permission,
machine-verifiable subject/source groups, a feasible subset or shard download,
and targets that support a defined Decision task. Revisit Charades only if
written permission is provided by AI2 and the exact split/group contract can
be audited before any payload access.

Machine-readable record: [`charades-video-source-gate-20261201.json`](../../manifests/pretrained_reuse/charades-video-source-gate-20261201.json).
