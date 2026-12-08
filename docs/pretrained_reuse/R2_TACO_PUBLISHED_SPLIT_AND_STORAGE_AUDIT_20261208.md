# TACO published split and storage metadata audit

## Result

The pinned TACO source is **not admitted for fitting**. This follow-up narrows
the earlier dataset-scale estimate: the official split index contains 2,317
sequence IDs, of which 953 are TRAIN and 1,364 are in four publisher test
partitions. The exact 35-file Hugging Face inventory totals
`1,047,289,886,556` bytes (`975.36 GiB`). A compact subset is not yet
established because the archive-to-sequence/person/object crosswalk is unknown.
Rights and participant-use scope remain unresolved as recorded in the [source
screen](R2_TACO_EGOSTEER_DATA_CANDIDATE_SCREEN_20261208.md).

## Scope and source pins

- Hugging Face dataset revision: `fa8ed8b4cf5d46949b90ef852128811a2854066a`.
- Official repository commit: `fd3b5a6b39565ca6935a91d35d5e91dde03c5142`.
- Public split file: `data_lists/v1_overall_data_train_test_split.txt`,
  Git blob `e250f71a7037af48a2380de5fc328cdb9a5bda04`, 45,387 bytes,
  SHA-256 `1d108dbe170a75afaf41e3743e8e23625eca106edd8401acb479fa6c6e5aeca3`.
- Hugging Face recursive tree metadata: 35 files, pinned to the dataset
  revision above; no file content was fetched from the tree listing.

The published split file was read only to validate unique sequence IDs and
aggregate split counts. Publisher test IDs are now treated as exposed source
metadata; **no test targets, annotations, media, predictions, or metrics were
read or used**. The four test partitions are not this project's sealed audit
and were not used for model development or selection.

Method: query the Hugging Face dataset tree API recursively at the pinned
revision, retain each file's path and byte size, and sum by path prefix. Fetch
the pinned GitHub split-index text, parse `sequence_id,split` rows, and report
only split counts and duplicate-ID count. A format check printed the first 12
index rows, including a few publisher-test sequence IDs; these are exposed
metadata, were not checked against model artifacts, and were not used for
training, selection, or quality claims. No test targets or labels were read.

| Published partition | Sequence IDs |
|---|---:|
| TRAIN | 953 |
| test_1 | 225 |
| test_2 | 234 |
| test_3 | 354 |
| test_4 | 551 |
| Total | 2,317 |

The split index assigns each sequence ID to exactly one partition. It does
not expose a person ID or prove participant/scene independence. The paper
reports only 14 participants. No stronger identity grouping was inferred from
sequence IDs.

## Storage accounting

| Pinned inventory subset | Files | Bytes |
|---|---:|---:|
| `Allocentric_RGB_Videos/` ZIPs | 12 | 483,830,091,670 |
| `Marker_Removed_Allocentric_RGB_Videos/` ZIPs | 12 | 429,088,884,443 |
| All other files | 11 | 134,370,910,443 |
| **Total** | **35** | **1,047,289,886,556** |

The largest single file is `Egocentric_Depth_Videos.zip` at 91,396,872,846
bytes. `Egocentric_RGB_Videos.zip` is 24,666,017,548 bytes and
`Hand_Poses.zip` is 15,231,790,511 bytes. At the local snapshot taken during
the audit, D: had about 35.0 GiB free; 19 of the 24 allocentric RGB ZIP files
are individually smaller than that, but their mapping to TRAIN sequence IDs,
participants, objects, and action groups is unknown. This is not evidence
that any one ZIP provides a group-safe cohort, so no partial archive was
downloaded.

The 35-file tree metadata was fetched from the pinned Hub API. No ZIP or other
payload was downloaded, no range request was made, and no extraction or media
inspection occurred. No model, GPU, or fitting was used.

## Decision

This improves the source-size and split-count evidence but does **not** clear
TACO for Path A: only 953 TRAIN sequences are listed, independent person
groups are 14, the group identity mapping is absent from the split file, the
media/annotation rights scope remains under review, and a useful compact
subset cannot be sized without a group-to-archive crosswalk. The appropriate
next step is rights clarification and a metadata-only TRAIN crosswalk; if that
cannot establish a legal, group-safe subset, stop pursuing TACO for this
product path. Do not substitute the four published test partitions for fresh
held-out product evidence.
