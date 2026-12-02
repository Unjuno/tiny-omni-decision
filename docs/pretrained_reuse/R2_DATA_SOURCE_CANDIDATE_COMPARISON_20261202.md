# R2 candidate data comparison — 2026-12-02

## Decision

`NO_NEW_SOURCE_ADMITTED; DROID_LIBERO_AND_AVCC_ARE_NARROW_TASK_LEADS_ONLY`.

This addendum compares six recent source leads against the data gates in
[`R2_DATA_QUALITY_PRIORITY_20261202.md`](R2_DATA_QUALITY_PRIORITY_20261202.md).
It does not replace prior source screens and does not authorize fitting. The
comparison is based on pinned repository receipts and official publisher
materials; no new media, labels, or model outputs were opened in this review.

| Source | What the data can support | Evidence that matters | Blocking data issue | Decision |
|---|---|---|---|---|
| DROID | A narrow RGB + robot-state temporal task: predict demonstrated action, or predict collector-marked success from observations. | Authors report 76k successful episodes plus about 16k unsuccessful collected trajectories; 50 collectors, 52 buildings, 564 scenes. The v2 paper reports 84 tasks while the current project site reports 86, an unresolved release/count discrepancy. Episodes pair camera observations, proprioception, instructions, and actions. The paper states CC BY 4.0. | Success is marked by the collector, not independently adjudicated. The released `droid_100` is explicitly a debug sample, not a representative cohort. A complete metadata-only RLDS inventory found 2,048 shards totaling 1.835 TB but no episode-level group/outcome index; a complete JSON-glob listing of the current raw release found only `svo_names.json`, despite docs promising per-episode sidecars. No audio and no supplied-option Decision labels. | Strongest of these leads for a *narrow action/temporal research task*, but not admitted. Reopen only if the publisher provides a compact current-release group/outcome index; do not use `droid_100` as a benchmark. |
| EgoAtlas-100h | Potential video + IMU task-description or action-context study. | Pinned card receipt reports 5,439 episodes, 422 workers, 109 sites, 330 canonical tasks, and a declared CC BY 4.0 grant. | Manual gated access has not been approved; no actual metadata payload or task labels were inspected. Publisher claims VLM-proposed task boundaries/descriptions corrected by annotators, not verified action outcomes. 1.41 TB; no audio. | Do not access or fit until user approval and independent access, task-label, group, and subset-size gates pass. |
| SpeakingFaces | Potential audio + RGB + thermal speech/face task. | Publisher materials claim 142 participants and CC BY 4.0. | Published size claims conflict (7.5 / 3.8 / 2.15 TB); two expected train audio/video archives are absent; validation alignment metadata is malformed; inspected files do not supply answer labels. Joint-input necessity is unverified. | Not admitted; too many unresolved source and task-contract issues for the next experiment. |
| PASTIS-R | Optical + radar temporal earth-observation tasks. | Official Zenodo record states CC BY 4.0; paired Sentinel-2/Sentinel-1 time series and crop/parcel labels are described by authors. | Official archive is 53.7 GB, target arrays and metadata member were not inspected, the five official folds mix all four geographic tiles, and the third-party mirror has incompatible ownership terms. Not ordinary AV or a supplied-option task. | Keep as a separate remote-sensing lead; no mirror substitution or full archive download. It cannot serve as evidence for the current Omni quality target. |
| LIBERO-90 (pinned HF mirror) | Language-conditioned simulated manipulation: two RGB views and robot state to demonstrated action; sparse task-completion signal; future-state prediction is possible. | Pinned single task file has 50 demos / 10,662 aligned timesteps, finite actions and states, consistent 128x128 RGB views, and reward/done only at the final step. | Only one of 90 task files was inspected. Random demo splitting would leak the same task instruction across splits. Task-level independent group count is at most 90 for LIBERO-90, below the provisional 200-group screen. The official repo says dataset CC BY 4.0 while its linked HF mirror card says Apache-2.0; provenance/terms need reconciliation. No audio, speech, drawing, or supplied-option Decision labels. | `NOT_ADMITTED`; retain as a narrow action + future-state data lead only. No fit, validation, or quality claim. Require a pinned full task manifest, task-disjoint split plan, and resolved license/attribution before a task-specific study. |
| AVCC | Audio/video + speaker-turn state for next-speaker / hold-shift decisions; author card describes speaker-attributed transcripts and a human reference study. | Pinned HF metadata revision `2406cae40c0e158914d63419e2765f665e53e1a7`; card reports 29 conversations / 408 segments, split by whole video (17 train, 5 validation, 7 test), and 154 human raters. No payload or annotation was opened. | Dataset is gated and marked non-commercial only; source recordings come from YouTube/Twitch, so original-media rights remain separate. Five validation and seven test video groups are below the provisional 200-group screen. It is a conversational turn-taking task, not broad Omni Decision quality evidence. | `NOT_ADMITTED_FOR_PRODUCT_DIRECTED_PATH`; no access request or personal/use information submission. Retain as a metadata-only task lead unless rights scope and the low-power evaluation use are explicitly resolved. |

## LIBERO single-file data audit

The pinned mirror object was downloaded to a separate local audit directory and
verified against its expected SHA-256. Only HDF5 metadata and numeric action,
state, reward, and done arrays were inspected; RGB payloads were not decoded or
shown. The receipt records exact bytes, hash, source revision, and measurements.

The file itself is a useful example of why data checks must precede an
architecture experiment: it contains two synchronized camera streams,
proprioceptive/state vectors, 7D action targets, and a sparse terminal success
signal, but every demo belongs to the same natural-language task. The 50 demos
are repeated trajectories, not 50 independent task groups. Splitting those
demos across train and validation would answer only same-task trajectory
generalization and would leak task identity. A group-safe split must hold out
whole task files; the nominal LIBERO-90 suite has only 90 such groups.

This data is relevant to a *robot action plus future-state* multi-objective
pilot, not to the user's four-modality Decision objective. It supplies no audio,
speech, drawing, or supplied-option Decision target, so it cannot validate the
proposed branches or prove that multiple heads improve general multimodal
decision quality. No fitting, evaluation, GPU, or sealed-audit access occurred.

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

The metadata-only audit found no per-episode sidecars in the complete current
public raw JSON listing, despite the pinned schema documenting them. Do not
acquire DROID payloads unless the publisher supplies a compact current-release
group/outcome index or a new release that resolves this discrepancy. If that
does not appear, stop the DROID route. Do not silently relax the
200-independent-group screening floor; if a future task only has 50 useful
groups, call it a low-power task-specific diagnostic.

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
- [DROID raw metadata sidecar listing audit](R2_DROID_RAW_METADATA_SIDECAR_AUDIT_20261202.md)
- [DROID official dataset documentation pinned in that receipt](https://github.com/droid-dataset/droid/blob/33ae6a67274f36d2e29525b86f23a56616ef43a7/docs/the-droid-dataset.md)
- [DROID authors' paper: dataset groups, collection, success labels, and CC BY 4.0](https://arxiv.org/abs/2403.12945)
- [EgoAtlas-100h pinned source preflight](R2_EGOATLAS_100H_SOURCE_PREFLIGHT_20261202.md)
- [SpeakingFaces pinned source preflight](R2_SPEAKINGFACES_SOURCE_PREFLIGHT_20261202.md)
- [PASTIS-R pinned source gate](R2_PASTIS_R_SOURCE_GATE_20261202.md)
- [LIBERO-90 one-file data audit](R2_LIBERO90_SINGLE_FILE_DATA_AUDIT_20261202.md)
- [LIBERO-90 pinned sample receipt](../../manifests/pretrained_reuse/libero90-single-file-data-audit-20261202.json)
- [AVCC metadata-only source preflight](R2_AVCC_SOURCE_PREFLIGHT_20261202.md)
- [AVCC source receipt](../../manifests/pretrained_reuse/avcc-source-preflight-20261202.json)

No model, GPU, cloud, or paid compute was used. No existing run, checkpoint,
dataset, user worktree, or sealed evaluation was modified or opened.
