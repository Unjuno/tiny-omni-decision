# Language-Table source gate — 2026-12-04

## Disposition

`NOT_ADMITTED_PENDING_DATA_RIGHTS_AND_GROUPED_EVALUATION`. Language-Table is
an unusually relevant candidate for one narrow visuolinguomotor experiment:
the official release metadata describes real robot trajectories with RGB,
language instructions, end-effector state, and actions. It does not provide
audio and does not directly define the project's supplied-option probability
Decision target. No dataset payload, example, action label, or model output was
opened. No data were downloaded and no fit was attempted.

The release is **not admitted** because the pinned dataset repository's
Apache-2.0 `LICENSE` is the source-code license, while the README points to an
external Google Cloud Storage dataset without stating a dataset-specific
license or terms. The listed bucket objects have no custom metadata carrying a
data license. This audit cannot infer a commercial training grant from the
repository software license or from public download access.

## Pinned source and metadata audit

- Official repository: `google-research/language-table`, revision
  `42b319d46ec408cfe382cdbf45e71b6cf4be2900` (observed `HEAD` on
  2026-12-04).
- Pinned `README.md`: 7,868 bytes, SHA-256
  `23bfad53af8ab1cdd14216e9358db0a28aedf713c089cfd6cb69711114b4ff9b`.
- Pinned repository `LICENSE`: 11,358 bytes, SHA-256
  `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30`;
  Apache-2.0 text. The README's data section identifies the external dataset
  path but does not state that this code license covers the external data.
- Dataset release path in the README:
  `gs://gresearch/robotics/language_table/0.0.1/`.
- The official README reports 442,226 real-robot relabeled episodes and says
  the real data are controlled by humans and language-labeled by humans. This
  is a source description, not an independent label-agreement audit.
- A metadata-only Cloud Storage inventory returned 502 objects, no next page,
  and no object custom metadata: 500 TFRecord shards plus `dataset_info.json`
  and `features.json`. Total object size was 428,672,158,922 bytes
  (about 399.23 GiB); TFRecord shard bytes were 428,672,143,422. Canonical
  sorted object metadata inventory SHA-256 (records sorted by `name`, fields
  `name,size,generation,crc32c,md5Hash,updated,metadata`, compact UTF-8 JSON):
  `d9852a2879d72f5fbdcdeaa3556a60f5499a83d69cae31fe6887332b49a43554`.
- `dataset_info.json`: 7,773 bytes, SHA-256
  `148131bfb0c9f4b1a9e87d2dcf033a7c0ab9261f65d30e1900674a32228cee38`.
  It declares one `train` split, 500 shards, and 442,226 examples. Its
  `numBytes` is 428,665,067,806, which differs from the listed shard-object
  byte total by 7,075,616 bytes; this discrepancy is unresolved.
- `features.json`: 7,727 bytes, SHA-256
  `3b74772cdeb961c8888e39a07451e5b933713302c84dc2cb3a83cb0488c083b0`.
  Declared episode fields are `episode_id` and `steps`; each step contains
  `action`, `observation`, reward/terminal markers. Observation fields include
  `rgb`, `instruction`, `effector_translation`, and
  `effector_target_translation`. The published schema does not declare
  participant, operator, session, or source-recording IDs.

## Data-quality and experiment implications

The source could support a *narrow* movement/action or state-prediction head
over visual, instruction, and proprioceptive input. It cannot by itself
validate an audio branch, audio/video fusion, or broad Omni Decision quality.
Its source-controlled action labels are imitation targets, not independently
verified future outcomes or human preference labels. The source metadata does
not establish annotator agreement, a held-out validation/test split, or
independent recording/session groups. `episode_id` alone is not evidence of
independent participants or sessions.

The 399.23 GiB listed payload also exceeds the current D: free space observed
during this screen (161,436,565,504 bytes). A smaller streamed/subset path and
its identity/group closure have not been verified. Do not download the full
release or create a convenience random split.

Before reconsideration, require:

1. A publisher statement or dataset-specific license that clearly grants the
   intended model-development use for the external data.
2. Metadata proving the independent grouping unit and enough held-out groups
   for a frozen evaluation; do not substitute episode count for group count.
3. A predeclared, source-disjoint task and evaluation target. If using action
   imitation as an auxiliary head, compare it against a matched action-only
   baseline and a task-prior baseline; do not call imitation accuracy a
   general Decision score.
4. A bounded acquisition plan whose bytes fit available storage and whose
   sample/group hashes can be checked before any feature fitting.

No separate dataset clearance or alternate dataset use is inferred from the
Apache-2.0 software license. No GCS payload or labels were read; no GPU,
checkpoint, inference, training, paid compute, or sealed evaluation was used.

## Primary references

- [Pinned official README](https://github.com/google-research/language-table/blob/42b319d46ec408cfe382cdbf45e71b6cf4be2900/README.md)
- [Pinned repository LICENSE](https://github.com/google-research/language-table/blob/42b319d46ec408cfe382cdbf45e71b6cf4be2900/LICENSE)
- [Dataset metadata object](https://storage.googleapis.com/gresearch/robotics/language_table/0.0.1/dataset_info.json)
- [Feature-schema object](https://storage.googleapis.com/gresearch/robotics/language_table/0.0.1/features.json)
- [Publisher's bucket listing](https://console.cloud.google.com/storage/browser/gresearch/robotics/language_table/0.0.1/)
