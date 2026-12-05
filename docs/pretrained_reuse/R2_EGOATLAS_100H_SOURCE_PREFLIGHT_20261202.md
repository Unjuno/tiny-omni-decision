# EgoAtlas-100h source preflight — 2026-12-02

## Decision

`CANDIDATE_NOT_ADMITTED_ACCESS_AND_TASK_PENDING`. EgoAtlas-100h is a strong
metadata-level lead for temporal video-plus-IMU world representation work, but
it is not currently an admitted Decision dataset. The pinned public card says
the source has 100 hours of consented workplace demonstrations, synchronized
stereo video, IMU and visual-inertial head pose, with 5,439 episodes across 422
workers and 109 sites. It declares CC BY 4.0 for research and commercial use
with attribution. Access is manually gated and requires personal/work contact
details. No access request was submitted; no gated parquet, MCAP, video, sensor
stream or label row was fetched or opened.

The dataset card describes task-boundary/description labels as VLM proposals
corrected by annotators. The published material inspected here does not state
the annotation audit protocol or inter-annotator agreement, nor does it
establish action-success labels or a supplied-option decision contract. The
card explicitly says audio has been removed. Therefore the source cannot test
audio or audio-video fusion, and it does not yet prove that video and IMU are
both required for any target. It is only a possible video+sensor task lead,
not evidence of a general Omni Decision model.

## Pinned source evidence

- Hugging Face dataset: [`fpvlabs/ego-atlas-100`](https://huggingface.co/datasets/fpvlabs/ego-atlas-100)
- Repository revision from the Hugging Face dataset API: `024aebf5a32d9c05462ef114a511e71b57cc9296`.
- Pinned `README.md`: 13,508 raw bytes; SHA-256 `406802162CF8DA7235D38FADCC7E7EEF1BFAF007B74180E950DB511AA9441884`.
- Pinned metadata file pointer from the API: `metadata.parquet`, 1,269,079 bytes, SHA-256 `da16c322253808e771e87b62caa049ff80ce685ef2958c34bf3395bb7f91106e`. This pointer was read from repository metadata only; the parquet payload was not requested.
- The API reports `gated: manual` and `private: false`; the pinned README lists full name, work email, affiliation, intended use and product area as access-request fields.
- The API file listing reports 5,439 `.mcap` files and 5,439 `.mcap.metadata.json` sidecars. File payload sizes/hashes for these media files were not collected. The card reports a total dataset size of about 1.41 TB.
- The card reports 109 sites, 55 scenarios, 275 scene types, 330 canonical tasks, 18 skill groups, 422 workers, 106 job titles and five countries. These are publisher claims pending row-level verification after authorized access.
- The card states that workers consented to recording, IDs are anonymous, calibration and stream synchronization are checked, and annotation proposals are corrected by annotators. These claims were not independently verified.
- The declared license is CC BY 4.0, including commercial model training with attribution, according to the pinned card. This screen is not a legal opinion or independent verification of every third-party right.

## Task and data-quality gates still open

1. Obtain user authorization before submitting any access form containing personal or organizational information. This report does not submit one.
2. After authorized access, verify the Parquet schema and source-identity fields. Partition by site/scenario/country (and worker where available); never randomly split episodes. Preserve any publisher-recommended holdouts.
3. Measure task and skill label coverage, label provenance, correction/adjudication procedure, class balance, duration distribution and worker/site concentration. A task description is not a verified success/failure or action-choice target.
4. Define one bounded video+IMU decision target with supplied options and a programmatically checkable or independently reviewed answer. Before fitting, measure task/metadata-only and each unimodal baseline; require both-input benefit and fixed missing/shuffled/stale/time-offset controls.
5. Estimate a rights-compliant, group-disjoint subset's exact bytes and local storage needs. The full 1.41-TB release is beyond the currently recorded 231.6-GB free local capacity, so full acquisition is not feasible under current storage.
6. Keep this source video+sensor only. It has no audio track and cannot support an audio or audiovisual claim.

## Access and compute record

Only the public pinned dataset card, raw README at the pinned revision, and
Hugging Face repository API metadata were accessed. The listing included file
names and a metadata-parquet pointer; no parquet or media payload was fetched.
No model, features, training, evaluation, GPU, cloud compute or paid service
was used. No existing artifact, worktree, PR, dataset or run was changed.

Machine-readable receipt: [egoatlas-100h-source-preflight-20261202.json](../../manifests/pretrained_reuse/egoatlas-100h-source-preflight-20261202.json).
