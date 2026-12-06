# DROID source screen for shared multi-output Decision learning

**Status for the new `droid_100` debug bundle: `METADATA_ONLY; NOT_ADMITTED_FOR_NEW_FIT`.**
DROID is a relevant natural video/language/proprioception/action source for
narrow robot tasks, but it is not an Omni benchmark and has no audio input.
Prior DROID task experiments already exist, as detailed below. No dataset
payload, checkpoint, or robot media was downloaded in this screen.

This status applies to the **newly inspected 100-episode debug release and a
prospective new task**, not to all prior DROID work. A separate existing
worktree already ran group-held-out DROID readouts on selected official train
shards. Those results are reconciled below; do not repeat the download, feature
extraction, or readout experiments described there.

## Pinned source evidence

- Official source repository head observed 2026-12-07:
  `droid-dataset/droid@33ae6a67274f36d2e29525b86f23a56616ef43a7`.
- The official paper states that the full DROID dataset is released under
  CC BY 4.0. It reports 76,000 successful demonstrations, roughly 16,000
  additional collector-labeled unsuccessful attempts, 564 scenes, 52 buildings,
  13 institutions, 50 data collectors, and 86 instruction verbs. The paper's
  scene count is a manually merged estimate, not a substitute for a fresh split
  audit.
- At the pinned official code, `droid/postprocessing/schema.py` exposes
  episode UUID, lab, collector/user ID, date, building, scene ID, robot serial,
  success flag, current task, trajectory length, camera paths, and calibration.
  The success flag is nullable and copied from episode attributes.
- The official dataset guide documents synchronized image observations,
  language instructions, robot state, actions, and terminal/reward signals.
  It lists 76K scale as 1.7 TB RLDS and offers a 100-episode debugging subset.
- The Hugging Face LeRobot conversion's card currently declares Apache-2.0,
  while the DROID paper declares CC BY 4.0 for the full dataset. This mismatch
  is unresolved; do not substitute the converted copy. Any later acquisition
  must use the official DROID bucket and preserve its source terms and notices.

## Exact storage preflight

A metadata-only Google Cloud Storage listing returned 33 objects under the
official `robotics/droid_100/1.0.0/` prefix: 31 `r2d2_faceblur-train` TFRecord
shards and two small metadata files. The listed objects total 2,192,615,094
bytes. The smallest shard is 9,541,347 bytes; individual shard size is not
evidence that a shard contains enough independent scenes for an experiment.
The metadata listing is preserved externally at
`C:\CodexArtifacts\pretrained-reuse-r2-local\droid-source-screen-20261207-attempt-01\gcs-droid100-object-listing.json`
(SHA-256
`7d3568021dc05864f273d75b7cac6f5e43a7ed3449e68cf43cdee4579f13e967`).

The exact official `dataset_info.json` and `features.json` were also fetched
without fetching a media shard (SHA-256
`58646aa75fd054a0d8670edd676620267adb32550dc228545d70a3418abb1834` and
`4c556e2e38e179e41089e07cf54273b1540d67d3c78a420898370329813c9a25`,
respectively). The pinned debug release has 31 shards totaling 100 episodes;
three shards contain only one episode each. Critically, its declared
`episode_metadata` schema exposes only `file_path` and
`recording_folderpath`. It does not expose the raw source's scene, building,
collector, or nullable success fields. The step schema exposes observations,
instructions, actions, and reward, but reward is not established here as an
independent episode-success label. Therefore the two small metadata files
cannot establish the required group-held-out split or target support. A future
bounded audit would first need to parse episode paths and join them to the
official per-episode source metadata, then verify the join, missingness,
success balance, scene/building/collector overlap, and privacy before fitting.
Those payload records have not been fetched or inspected.

At the local disk check recorded 2026-12-07, C: had 2,205,417,472 bytes free.
Acquiring the entire 100-episode debug subset would leave 12,802,378 bytes,
violating the preserved 2 GiB free-space reserve. No shard was fetched. To
acquire the full debug subset while retaining that reserve requires at least
4,340,098,742 free bytes before any extraction, cache, or output space.

The official guide notes face-blurring in the raw-release process and says a
subset was initially missed during face-blur/copying. The debug shard names
include `faceblur`, but privacy/consent scope, the precise applied blur version,
and residual personally identifying content have not been independently
verified. License permission alone does not close this gate.

## Candidate task if the gates pass

The task below was already tested in the separate DROID fresh-shard worktree;
the result does not support repeating that experiment. See
[`R2_DROID_FRESH_SHARD_RECONCILIATION_20261207.md`](R2_DROID_FRESH_SHARD_RECONCILIATION_20261207.md).
Any future use would need a materially different, independently justified
target and new source groups, not a new seed or a re-fit on exposed validation.

The most defensible first task is **collector-marked episode outcome
forecasting** at a fixed, pre-registered observation cutoff. Inputs would be a
causal prefix of one camera stream, the original instruction, and optionally
robot proprioception. The primary Decision output is a calibrated binary
probability for the episode-level collector success label. A separate
auxiliary output can predict the next short-horizon robot action from the
demonstration, using a continuous action loss. Both heads can read a shared
frozen/pretrained representation; the comparison should isolate a shared
readout from separate task heads and only then test gated/cross-attention
fusion.

Required baselines and controls:

- instruction-only, video-only, proprioception-only, and video+instruction+
  proprioception;
- elapsed-time and trajectory-length shortcut baselines;
- missing, shuffled, or temporally reversed input controls;
- fixed causal cut points, with no post-outcome frames or terminal reward fed
  to the outcome predictor;
- calibration and balanced/per-task metrics, paired by held-out building;
- group separation by building and scene, then collector/date/task overlap
  audits. All cameras and annotations for an episode stay in one split.

The target is the collector's retrospective success mark, not an independent
assessment of task success or the best corrective action. It can support a
narrow outcome-forecasting test. It does not justify claims about general
reasoning or natural audio. Before fitting, audit per-task positive/negative
support, missing labels, source-group counts, instruction-template leakage,
video/state synchronization, and privacy. Do not treat the paper's total
episode or scene counts as evidence that the planned held-out groups pass.

## Gate disposition and next work

1. The official GCS source is the only source considered: its release record
   states CC BY 4.0. The Apache-2.0 label seen on a derivative Hub conversion
   does not grant rights to the official data or override its terms. Privacy
   and residual-identification scope for the exact official payload remain
   unverified.
2. Preserve at least 2 GiB free on C:; do not acquire the 2.19 GB debug subset
   with current headroom. The previously selected 8.57 GB official shard set
   and its feature/readout artifacts already exist; do not download them again.
3. Treat the existing DROID next-action and early-outcome results as completed
   negative/mixed development evidence, not as a reason to repeat DROID fusion.
4. If a distinct DROID task is proposed later, first resolve the exact-source
   metadata join, privacy/use scope, target validity, and held-out building/
   scene support; require a new target that answers a specific open question.
5. Keep the broad text/image/audio/video Decision objective open.

## Data-quality implication

The current blocker is evidential data quality, not a demonstrated shortage of
model branches. PrepareCoffee has only 60 fresh scene groups after local
overlap removal and its target is simulator stage progress; its elapsed-time
and privileged-duration baselines show that apparent accuracy can come from
episode timing rather than visual understanding. DROID has stronger natural
task diversity in its full release, but the available 100-episode debug
metadata does not itself provide the source groups or verified outcome labels
needed for a trustworthy split. Do not infer that adding speech/drawing/action
heads, cross-attention, or an LSTM will solve this data gate. First obtain a
rights/privacy-cleared source slice with reliable labels, enough independent
held-out scenes/buildings/people, and aligned causal inputs; only then compare
the smallest path that answers a pre-registered question.

## Primary sources

- [Official DROID RSS 2024 paper](https://autolab.berkeley.edu/assets/publications/media/2024-RSS-DROID.pdf)
- [Pinned episode metadata schema](https://github.com/droid-dataset/droid/blob/33ae6a67274f36d2e29525b86f23a56616ef43a7/droid/postprocessing/schema.py)
- [Pinned official dataset guide and transfer sizes](https://github.com/droid-dataset/droid/blob/33ae6a67274f36d2e29525b86f23a56616ef43a7/docs/the-droid-dataset.md)
- [Official project/data description](https://droid-dataset.github.io/)
- [LeRobot converted dataset card declaring Apache-2.0](https://huggingface.co/datasets/lerobot/droid_1.0.1)

No model training, GPU access, data conversion, checkpoint selection, or sealed
evaluation was done. Existing runs and artifacts remain unchanged.
