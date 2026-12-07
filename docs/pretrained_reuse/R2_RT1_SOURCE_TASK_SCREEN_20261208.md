# RT-1 source/task metadata screen — 2026-12-08

## Decision

`NOT_ADMITTED_FOR_PATH_A_FIT_OR_MULTI_OUTPUT_QUALITY_CLAIMS`. RT-1 is a plausible narrow video+instruction-to-action task and its trajectories could support action plus future-state objectives. The current pinned metadata is not enough to create an independent, group-held-out Decision evaluation: it exposes one TRAIN split and no episode-source, operator, session, or scene-group identity. It also does not provide supplied action alternatives, so an option-probability task would require a separately validated candidate-generation rule. No robot payload or model was downloaded or opened.

## Pinned metadata and source facts

- RT-1 project page: <https://robotics-transformer1.github.io/>. It describes real robot demonstrations, over 130,000 episodes, 700+ tasks, and inputs comprising a short image sequence plus natural-language task instruction with robot actions as outputs.
- Open X-Embodiment repository was pinned by read-only `git ls-remote` at `4189cffa9e837eb183fb0f6ab08d94d8430ec3fe` on 2026-12-08. Its README says all non-software materials are CC BY 4.0 and points to a dataset spreadsheet. This is a repository-level grant; source-specific rights and any included upstream restrictions still need reconciliation before product use.
- The official OXE spreadsheet export was fetched in memory only. SHA-256 `4ce8a8d63d6845552426abd047cb78fb7b1bf14234ee1aadb8a109763c2bb7f5` (79,343 bytes). It lists dataset `fractal20220817_data`, release `v1.0`, 73,499 episodes and a size of `111.06` in a column labeled `GB`; the sheet does not specify whether this is decimal GB or GiB.
- The official Google Cloud Storage TFDS metadata for `robotics/fractal20220817_data/0.1.0` was read in memory only. `dataset_info.json` SHA-256 is `1c6770c91636a1f765e474f0b9cd3d44f93b031473a0356903ff32a6675c7bd3` (15,367 bytes); `features.json` SHA-256 is `7e02025e596cabd8d4e4afd6f2486b2110f22c0e42a9aa259d441cf5d538a684` (27,596 bytes). The metadata reports 87,212 episodes in one `train` split, 1,024 shards, and 119,258,547,932 bytes (about 111.08 GiB). The 13,713-episode difference from the spreadsheet remains unresolved.
- The pinned schema includes episode attributes such as task family, location, environment and object family; per-step RGB image, task instruction, robot state/action, reward and terminal flags; and episode aspects including feasibility, success and undesirability. It exposes no stable source/operator/session/scene key in the inspected schema. No payload distribution or label reliability was measured.

## Fit to the proposed shared-latent heads

An action head and a future-state prediction head would be distinct, temporally aligned objectives for a small sensorimotor study. They would not establish general-purpose Omni Decision quality: this release is video+instruction to robot action, with no audio stream, and the exact group structure is missing. The RT-1 action is continuous/multidimensional, unlike this project's supplied-option probability contract. Discretizing action candidates without a predeclared negative-generation and human/task validity rule could make the benchmark measure candidate construction rather than decision quality. The reported training size is also too large for the current local D: free capacity (about 38.1 GiB), while C: remains below its 2 GiB reserve; no media acquisition should be attempted until a compact, independently grouped cohort is proven from metadata.

## Gate

Keep RT-1 outside fitting and quality claims until (1) the OXE spreadsheet/TFDS count discrepancy is reconciled, (2) dataset-specific rights and source scope are verified, (3) independent group IDs and an unused group-held-out validation pool are established, and (4) a Decision-compatible action-candidate contract is validated. If those gates pass, use a bounded TRAIN-only metadata audit first; do not fetch the 111 GiB release. A multi-output experiment would compare action-only versus action+future-state heads with fixed losses and group-held-out metrics, and report each target separately plus shared-gradient conflict. No new output head is justified by this screen alone.

No media, robot action records, checkpoint, feature cache, evaluation labels, GPU or sealed audit was accessed. The active Orbitune GPU process and all legacy worktrees/artifacts were left untouched. Only public README/sheet/schema metadata were read; no data files were downloaded.

## Primary sources

- RT-1 project: <https://robotics-transformer1.github.io/>
- Pinned Open X-Embodiment repository: <https://github.com/google-deepmind/open_x_embodiment/tree/4189cffa9e837eb183fb0f6ab08d94d8430ec3fe>
- Open X-Embodiment dataset spreadsheet: <https://docs.google.com/spreadsheets/d/1rPBD77tk60AEIGZrGSODwyyzs5FgCU9Uz3h-3_t2A9g/edit>
- Pinned RT-1 TFDS dataset metadata: <https://storage.googleapis.com/gresearch/robotics/fractal20220817_data/0.1.0/dataset_info.json>
- Pinned RT-1 TFDS feature schema: <https://storage.googleapis.com/gresearch/robotics/fractal20220817_data/0.1.0/features.json>
