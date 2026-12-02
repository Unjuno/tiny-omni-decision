# R2 candidate data comparison — 2026-12-02

## Decision

`NO_NEW_SOURCE_ADMITTED; DROID_IS_A_NARROW_TASK_LEAD_ONLY`.

This addendum compares four recent source leads against the data gates in
[`R2_DATA_QUALITY_PRIORITY_20261202.md`](R2_DATA_QUALITY_PRIORITY_20261202.md).
It does not replace prior source screens and does not authorize fitting. The
comparison is based on pinned repository receipts and official publisher
materials; no new media, labels, or model outputs were opened in this review.

| Source | What the data can support | Evidence that matters | Blocking data issue | Decision |
|---|---|---|---|---|
| DROID | A narrow RGB + robot-state temporal task: predict demonstrated action, or predict collector-marked success from observations. | Authors report 76k successful episodes plus about 16k unsuccessful collected trajectories; 50 collectors, 52 buildings, 564 scenes. The v2 paper reports 84 tasks while the current project site reports 86, an unresolved release/count discrepancy. Episodes pair camera observations, proprioception, instructions, and actions. The paper states CC BY 4.0. | Success is marked by the collector, not independently adjudicated. The released `droid_100` is explicitly a debug sample, not a representative cohort. A complete metadata-only RLDS inventory found 2,048 shards totaling 1.835 TB but no episode-level group/outcome index; local D: has 204.70 GiB free. No audio and no supplied-option Decision labels. | Strongest of these leads for a *narrow action/temporal research task*, still not admitted for fitting or quality selection. Next verify whether raw sidecar metadata can form a complete, storage-feasible group split without fetching the large shards; do not use `droid_100` as a benchmark. |
| EgoAtlas-100h | Potential video + IMU task-description or action-context study. | Pinned card receipt reports 5,439 episodes, 422 workers, 109 sites, 330 canonical tasks, and a declared CC BY 4.0 grant. | Manual gated access has not been approved; no actual metadata payload or task labels were inspected. Publisher claims VLM-proposed task boundaries/descriptions corrected by annotators, not verified action outcomes. 1.41 TB; no audio. | Do not access or fit until user approval and independent access, task-label, group, and subset-size gates pass. |
| SpeakingFaces | Potential audio + RGB + thermal speech/face task. | Publisher materials claim 142 participants and CC BY 4.0. | Published size claims conflict (7.5 / 3.8 / 2.15 TB); two expected train audio/video archives are absent; validation alignment metadata is malformed; inspected files do not supply answer labels. Joint-input necessity is unverified. | Not admitted; too many unresolved source and task-contract issues for the next experiment. |
| PASTIS-R | Optical + radar temporal earth-observation tasks. | Official Zenodo record states CC BY 4.0; paired Sentinel-2/Sentinel-1 time series and crop/parcel labels are described by authors. | Official archive is 53.7 GB, target arrays and metadata member were not inspected, the five official folds mix all four geographic tiles, and the third-party mirror has incompatible ownership terms. Not ordinary AV or a supplied-option task. | Keep as a separate remote-sensing lead; no mirror substitution or full archive download. It cannot serve as evidence for the current Omni quality target. |

## Why DROID is a lead, not yet a data-quality pass

DROID is the only one of these four with a documented task where the observation
and target are collected together at each step and with a plausible distinction
between primary and auxiliary outputs. A future narrow test could compare
frozen video/state features with (a) action prediction and (b) future-state
prediction, against action-only and persistence baselines. A success-prediction
head would need to preserve the collector's original label semantics and be
reported as such. This is a robotics demonstration task, not general-purpose
multimodal Decision accuracy.

The apparent scale does not remove the group and target problems. The full
source reports 50 collectors and 52 buildings, not tens of thousands of
independent decisions. Repeated time windows from one trajectory are not
independent examples. The 100-episode debug sample cannot establish the full
distribution, per-task support, class balance, split leakage, or transfer to
held-out buildings. A result on it would be a smoke test only.

Before acquiring any additional DROID payload, the next admissible operation
is a metadata-only audit that establishes whether the official source permits
enumerating episode metadata without downloading image/action shards, and then
counts episodes by collector, building, scene, task, and outcome. If that
cannot be done from official metadata alone, stop the DROID route. A subset is
usable only if it can be selected before model fitting, stored within the
current local budget, and split by the intended generalization unit. Do not
silently relax the 200-independent-group screening floor; if the task only has
50 useful groups, call it a low-power task-specific diagnostic.

## Data-first action order

1. Preserve the current narrow, task-specific Path A results; do not refit
   their already-used validation IDs.
2. Audit complete source/group/label metadata before acquiring new media. DROID
   is the next metadata-only feasibility question; it is not yet an admitted
   training source.
3. Define one decision target and its authoritative label source before
   choosing a head or a set of auxiliary losses.
4. Freeze a group-disjoint train/validation split and run metadata-only
   shortcut, label-support, missingness, and overlap checks.
5. Only after these pass, compare action/decision-only against distinct
   auxiliary objectives on the same examples and frozen features. Retain each
   modality/task loss and its per-task data coverage separately; branch count
   itself is not evidence of useful specialization.

## Primary evidence

- [DROID pinned source receipt and debug-sample screen](../../manifests/pretrained_reuse/droid-debug-sample-source-screen-20261202.json)
- [DROID full RLDS object inventory](R2_DROID_FULL_RLDS_OBJECT_INVENTORY_20261202.md)
- [DROID official dataset documentation pinned in that receipt](https://github.com/droid-dataset/droid/blob/33ae6a67274f36d2e29525b86f23a56616ef43a7/docs/the-droid-dataset.md)
- [DROID authors' paper: dataset groups, collection, success labels, and CC BY 4.0](https://arxiv.org/abs/2403.12945)
- [EgoAtlas-100h pinned source preflight](R2_EGOATLAS_100H_SOURCE_PREFLIGHT_20261202.md)
- [SpeakingFaces pinned source preflight](R2_SPEAKINGFACES_SOURCE_PREFLIGHT_20261202.md)
- [PASTIS-R pinned source gate](R2_PASTIS_R_SOURCE_GATE_20261202.md)

No model, GPU, cloud, or paid compute was used. No existing run, checkpoint,
dataset, user worktree, or sealed evaluation was modified or opened.
