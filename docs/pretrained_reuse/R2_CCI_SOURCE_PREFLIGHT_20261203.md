# R2 source preflight: Communication Context Identification

Date: 2026-12-03. Status: candidate only; not admitted for training or a broad multimodal quality claim.

## Source and rights

The source is the DTU Figshare [Dataset for Communication Context Identification](https://data.dtu.dk/articles/dataset/Dataset_for_Communication_Context_Identification/31545667), DOI `10.11583/DTU.31545667.v1`, item `31545667`, version 1 (published 2026-03-13). The official Figshare API reports CC BY 4.0 and one archive, `cci-dataset.zip`, 3,617,780,520 bytes. No MD5 is supplied. The official [CVPR 2026 paper](https://openaccess.thecvf.com/content/CVPR2026/papers/Dorszewski_Seeing_Conversations_Communication_Context_Identification_in_Egocentric_Video_CVPR_2026_paper.pdf) reports written consent and ethics review. This source contains face-derived features; inspect identity/linkage fields and re-identification risks before any use. Attribution and license notices are required.

The official [code repository](https://github.com/dorszewski/cci) was pinned at `a67c66c6f367880ce3541f78ea97bb3c3632736d`; its code license is Apache-2.0, separate from the dataset license.

## Task fit and limits

The paper describes 68.9 hours and 877 trimmed clips from 48 participants across six recording sessions. Its task is per-face binary conversation-partner identification using 68 visual features (face box, detection/recognition confidence, and 3D landmarks). Labels derive from preassigned conversation subgroups with manual adherence checks. This can probe a narrow video-feature task, but is not raw-video inference, contains no audio, and cannot establish AV complementarity.

The paper reports public-test 95% matched and 97% unseen balanced accuracy. These results are exposed; any local result is development/reproduction evidence, not a blind audit. The unseen test has eight participants from one session. Six sessions do not meet the project's provisional 200-independent-group screen or justify population claims. Any future split must group participants and sessions and keep a conversation together. Actual archive IDs and splits have not been inspected.

## Transfer probe and disposition

Archive size is 3,617,780,520 bytes. `HEAD` to the official Figshare file endpoint returned HTTP 403. Three 256 KiB HTTP Range GETs at the beginning, midpoint, and end returned HTTP 206 and 262,144 bytes each. Durations were 10.96 s, 4.19 s, and 3.37 s: 786,432 bytes / 18.52 s = 0.042 MB/s, or a highly uncertain linear estimate of about 24 hours for the archive. Sampled bytes were held in memory and discarded; no archive content was opened or written. No mirror or alternate route was used.

The active BSD35k-CS acquisition was left untouched; full CCI transfer was not started. D: had about 190.89 GB free, so the constraint is transfer time and avoiding interference with the live acquisition, not disk space. CCI remains a candidate pending archive-level identity/privacy/split/label inspection, SHA-256, and a task-specific evaluation plan. No model evaluation or training was performed.

## Next gates

1. Wait until the live BSD35k-CS acquisition is no longer active before a large transfer.
2. If justified, fetch only from the official Figshare endpoint, record revision and SHA-256, and inspect archive inventory before extraction.
3. Audit labels, participant/session IDs, split membership, missingness, duplicates, and leakage. Do not treat the exposed public test as sealed.
4. Admit only a narrow face-feature task if privacy and grouped-split checks pass, clearly labeling its public-test status and group limitations.
