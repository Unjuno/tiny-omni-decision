# DROID debug sample source and data-fit screen (2026-12-02)

## Disposition

`SOURCE_LEAD_ONLY; DEBUG_SAMPLE_NOT_ADMITTED_FOR_FIT_OR_QUALITY_SELECTION`.

DROID is a technically relevant source for a narrow video-plus-robot-state
temporal study: the official schema aligns video, proprioception, language
instructions, and demonstrated actions within episodes. The independent
metadata audit confirms that the official `droid_100` object is a 100-episode
debug sample, not a representative evaluation cohort. No episode records,
images, video, actions, or checkpoint were acquired or read in this screen.

The study did not train or evaluate a model. DROID could support action
imitation and future-state auxiliary targets, but it does not provide
calibrated supplied-option labels. Its reward is documented as 1 on the final
step of demonstrations, which is not an independently adjudicated success
label. It has no audio or drawing target. Therefore it cannot validate the
full product objective or establish a general Decision accuracy target.

## Pinned source evidence

- Official project: <https://droid-dataset.github.io/>. The project reports
  76,000 trajectories, about 350 hours, 564 scenes, 86 tasks, 50 collectors,
  and collection across multiple regions. The official paper states the data
  are released under CC BY 4.0; preserve attribution and review the scope of
  the license against intended product use before any fitting.
- Official schema documentation at repository revision
  `33ae6a67274f36d2e29525b86f23a56616ef43a7`:
  <https://github.com/droid-dataset/droid/blob/33ae6a67274f36d2e29525b86f23a56616ef43a7/docs/the-droid-dataset.md>.
  Each step includes instructions, three camera views, gripper/cartesian/joint
  observations, commanded actions, and a reward; the source describes reward
  as 1 on the last step for demonstrations. The RLDS documentation says the
  full data is 1.7 TB and the `droid_100` debug sample is 2 GB.
- Official paper (license statement, collection and task details):
  <https://arxiv.org/abs/2403.12945>.

The screen pinned the public GCS metadata object generations and MD5 values.
The `droid_100/1.0.0` dataset metadata reports one `train` split with exactly
100 episodes over 31 TFRecord shards and 2,192,594,069 bytes of TFRecords.
The paginated object listing contains 33 objects totaling 2,192,615,094
bytes. These are publisher metadata claims, not an independently measured
episode-content audit.

## Local metadata-only check

Only `dataset_info.json` (760 bytes) and `features.json` (18,665 bytes) were
downloaded from generation-pinned GCS objects. Their observed SHA-256 values
are recorded in the machine receipt. The object inventory contains 31
TFRecord objects; none of their payloads was downloaded. No paid compute,
GPU, model, evaluation split, or private access was used.

Local artifacts are under
`D:\CodexArtifacts\pretrained-reuse-r2-local\droid-source-metadata-audit-20261202-attempt-01\`.
The inventory and two small metadata files are bound by
`manifests/pretrained_reuse/droid-debug-sample-source-screen-20261202.json`.

## Data-quality and experiment implications

The source supports a real temporal learning question better than a static
label-only dataset: compare an action-only Decision/control target with an
action-plus-future-proprioception target on identical episodes and groups,
and compare future-state prediction against persistence. However, `droid_100`
is explicitly intended for debugging. It is too small and not documented as
representative or split by scene, collector, or task. Training and selecting
on this sample would risk memorizing a few trajectories and cannot support a
quality claim. Full RLDS is too large for the current local storage budget, and
the metadata screen did not establish a smaller, group-balanced, authoritatively
indexed cohort that can be independently held out.

The prior RoboCasa multi-output experiment remains the relevant measured
baseline: its additional output losses did not beat the matched action-only
control, and future-video prediction lost to persistence on three of four
tasks. The next architecture comparison therefore still requires a better
source-grouped cohort and independently meaningful targets. Do not infer that
more branches or cross-attention will improve Decision quality from DROID's
schema alone.

## Next gate

Before any DROID payload acquisition or fit, require a source-backed manifest
for a sufficiently large subset with task/building/collector grouping,
verified license attribution, episode-level action/state integrity, explicit
outcome/option semantics, and a frozen group-disjoint development split. If
that subset cannot be obtained without pulling the 1.7 TB corpus, keep DROID as
a source lead and use an already materialized, higher-quality cohort instead.
