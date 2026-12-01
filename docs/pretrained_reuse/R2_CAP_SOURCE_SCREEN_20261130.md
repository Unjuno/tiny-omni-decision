# CAP fine-grained activity source screen — 2026-11-30

## Disposition

**Strong video-data lead; not admitted for acquisition or fitting in the current local setup.** The dataset is explicitly CC BY 4.0 and says subjects consented to public sharing for computer-vision research. Its classification task has visually grounded fine-grained action labels and a large number of collectors. The actual training archive is 288 GB, far beyond the current C: free space, and the public classification metadata inspected here does not establish collector-disjoint train/validation groups. Do not acquire the archive or treat its existing validation split as independent evidence until those two practical/data-integrity gates are resolved.

## Pinned source and metadata inspected

- Official repository: [`visym/cap`](https://github.com/visym/cap/tree/8a04fd865667cd80c661e552e260ea0de8ab41d5), pinned at `8a04fd865667cd80c661e552e260ea0de8ab41d5` (`main` observed 2026-11-30).
- Official dataset site: [CAP overview](https://visym.github.io/cap/).
- Official paper: [WACV 2023 paper](https://openaccess.thecvf.com/content/WACV2023/papers/Byrne_Fine-Grained_Activities_of_People_Worldwide_WACV_2023_paper.pdf).
- The source states CC BY 4.0, 1,454,540 clips, 512 fine-grained and 144 coarse-grained activity labels, and 780 collectors in 33 countries. It describes the activities as visually grounded, independently performed, and collected from consented subjects. These are source claims; this screen did not independently audit annotation correctness or consent records.
- Official README lists `cap_classification_clip.tar.gz` at 288 GB and the padded alternative at 386 GB. The 0.9 GB archive is a separate challenge validation set, not training data; it cannot replace the training archive for a new fitted Decision readout.
- The pinned Git tree exposes classification metadata and split/label files. Their Git blob IDs are recorded here for exact provenance:

| File | Bytes | Git blob ID |
|---|---:|---|
| `classification/trainvalset_split.json` | 48,077,762 | `3347a605e8ee585c6749a2743be917ae0e0a5d61` |
| `classification/trainvalset_truth.csv` | 69,786,832 | `ac4d90b734dce747513402f647977821e5bc8191` |
| `classification/cap_activity_classification_valset_index.csv` | 7,135,818 | `89f40b2ab7086352d05977c8d25960fbb8ddc034` |
| `classification/cap_activity_classification_valset_ref.csv` | 10,328,878 | `1b94c216d99b295d898289fb0cbf99c764a58bb3` |
| `classification/cap_labels.csv` | 12,175 | `8a0da5b24e4a30e4580a2b29d0b5e2731ef818e0` |

Only public source documentation and bounded HTTP range reads of metadata were used to confirm file schemas and example rows. No video or image was downloaded, no model was loaded, and no training, publisher-test, or sealed-audit data was accessed.

## Data-quality assessment

The source is more promising than another small action dataset for a **video-only temporal Decision probe**: it offers close action contrasts, short clips, explicit labels, large source diversity, and a declared consent/attribution basis. It cannot validate the user's full Omni objective by itself: there is no paired audio, text instruction, or sensor stream in this classification task, and a 512-way action classifier would be one narrow task rather than a general Decision battery.

The existing official train/validation archive is not enough to establish a fresh group-safe project split. The classification IDs are UUID-like clip identifiers with per-clip suffixes; the inspected index exposes video ID and frame rate, and the reference file exposes activity labels. The inspected files do not expose a collector/person ID. Therefore, whether a collector or collection session crosses the official split is **UNKNOWN**. A video-ID split alone would not prove person-level independence.

The current C: drive has 19,643,277,312 bytes free, versus 288 GB for the smallest listed classification archive. This source cannot be safely acquired in full under the local-storage constraint. The dataset's 0.9 GB challenge validation archive is not a substitute for train data, and this audit does not authorize evaluating it.

### Selective-access check — 2026-11-30

A read-only anonymous S3 `ListObjectsV2` request to the official bucket host,
limited to the first 100 object names, returned HTTP 403. No credentials were
used, no alternate route was tried, and no object body or media bytes were
requested. The repository publishes only the 288/386 GB archive links and no
individual clip URLs, so a small subset cannot currently be selected through
the public metadata path. This is an access/listing limitation; it does not
change the declared CC BY 4.0 license.

## Decision and next gate

Keep CAP as `REVIEW_NOT_ADMITTED` for this worktree. Reconsider only if an official small train subset or selective per-object access is available, the CC BY attribution/provenance requirements are recorded, and collector/session identities or a defensible group key support frozen train/validation/sealed splits. Before fitting, audit the selected labels, class/group support, exact and near-duplicate clips, and whether VideoPrism's pretraining may overlap CAP. Use only training records to derive option sets; keep every selected example and freeze the candidate options and selector before validation.

This result reinforces the current data-first decision: the compact BERT audit has no task-quality result, and adding a text encoder does not repair weak or missing video labels. Do not begin a BERT-family comparison or architecture expansion until an admitted Decision task and its independent groups are established.
