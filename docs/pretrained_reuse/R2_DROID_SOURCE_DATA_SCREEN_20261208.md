# DROID source and data screen — 2026-12-08

## Disposition

`PROMISING_VIDEO_STATE_LANGUAGE_ACTION_SOURCE; NOT_ADMITTED_FOR_QUALITY_FIT`.
DROID is a stronger next data candidate than adding more RoboCasa task names
for the user's shared temporal representation idea: one demonstration aligns
video, robot state, natural-language instructions, and action trajectories.
The official paper reports 76k demonstrations across 564 consolidated scenes,
52 buildings, and 50 data collectors, and releases the dataset under CC BY 4.0. The official
RLDS schema documents three camera views, state, action, language, reward, and
terminal fields. It has no audio, and these labels measure robot imitation,
not general supplied-option Decision quality.

The data is **not admitted for model selection or a quality claim yet**. The
public 100-episode subset is TRAIN-only and explicitly intended for debugging.
Its RLDS metadata exposes source file and recording-folder paths, but not the
scene, building, or person IDs needed to prove a group-disjoint split. The
paper distinguishes 564 manually consolidated workspace scenes from 2,080
collection-time scene IDs. Those IDs can repeat the same workspace; the
paper's procedure groups by robot serial, lab, and building, orders records
by timestamp, then merges repeated workspace locations. Scene-ID inequality
alone is therefore not sufficient evidence of independence. The pinned
official preprocessing schema extracts `scene_id`, `building`, `user_id`,
`lab`, `uuid`, and robot serial from raw metadata. Before using a larger RLDS
cohort, a metadata-only join from episode paths to raw identity metadata must
be demonstrated and the scene grouping reproduced or conservatively
approximated. A bounded join probe now matched 3 of 4 already-downloaded TRAIN
episodes to generation-pinned raw metadata JSON in the 1.0.1 release; the
fourth had no metadata object in either checked raw release prefix. For all
three matches, the HDF5 path suffix agreed and the scene, robot, building,
lab, and user fields were present. The metadata payloads totaled 5,396 bytes
and passed GCS MD5 checks. Among the three, there were three collection scene
ID keys but only two lab/robot/building groups. This validates a small part of
the join path, not full-cohort coverage or workspace deduplication: repeated
workspaces can still have different scene IDs. Do not treat the debug subset
as validation or holdout data.

## Pinned source evidence

- Official project documentation/code commit:
  `droid-dataset/droid@33ae6a67274f36d2e29525b86f23a56616ef43a7`.
- Official paper: Khazatsky et al., *DROID: A Large-Scale In-the-Wild Robot
  Manipulation Dataset*, RSS 2024. The paper states CC BY 4.0 and describes
  the scene/building/task/collector coverage.
- Official dataset documentation states that RLDS 1.0.0 is 1.7 TB, that the
  `droid_100` debug subset contains 100 episodes and is about 2 GB, and that
  the complete RLDS release is present. The raw stereo release is 8.7 TB and
  the project notes that about 20% of raw episodes were missed during the
  face-blurring/copy step. This screen uses neither the raw payload nor the
  unofficial LeRobot conversion; its separate MIT/Apache labels are not taken
  as the DROID source license.
- The pinned official DROID preprocessing schema lists `scene_id`, `building`,
  `user_id`, `lab`, and `uuid` as extractable metadata attributes. The public
  `droid_100` RLDS `features.json` only declares `episode_metadata/file_path`
  and `recording_folderpath`; this does not provide enough identity evidence
  to infer scene-level independence.

## Bounded TRAIN sample check

The GCS generation-pinned `droid_100/1.0.0` inventory contains 31 shards,
100 TRAIN episodes, and 2,192,615,094 bytes total. Three small TRAIN shards
were fetched for source/schema verification only: four episodes totaling
36,777,295 bytes. All three matched the GCS-reported size and MD5, and each
local SHA-256 is in the external receipt. The mean of three sequential
downloads was 7.05 MB/s (individual measurements 5.41, 6.56, and 9.16 MB/s).

The four decoded records expose the same aligned fields: language instructions
(three variants), three RGB camera streams, state, 7D action, action details,
reward, and terminal flags. This verifies the source shape in these four
TRAIN records only; it does not estimate corpus-wide label quality, scene
coverage, or model performance. No instruction text, image/video pixels,
action values, reward values, or evaluation labels were used in the report.

## Decision about the proposed multi-output architecture

DROID can support a narrow experiment with visual/state/language conditioning
and separate typed action losses, for example continuous arm command plus a
separately normalized gripper target. A future-state or success head would
need its own TRAIN-only support audit; the terminal/demo-completion field is
not automatically an independent task-success judgment. There is no audio
target. This source could test whether aligned temporal data teaches useful
robot action representations, but cannot prove four-modality performance or
95–98% Decision accuracy.

Before any fit, establish an immutable scene-group mapping, include the
appropriate cross-scene/person/building disjointness check, size a bounded
TRAIN/validation subset, verify actual task/action support, and freeze a task
contract with unimodal, fused, shuffled, and missing-input controls. The
100-episode debug subset is too small and has no validation split, so it is
not a substitute. The local RTX 3080 was left untouched; no training,
evaluation, paid compute, or sealed-split access occurred.

## Reproduction and artifacts

- Official pinned repository commit:
  <https://github.com/droid-dataset/droid/tree/33ae6a67274f36d2e29525b86f23a56616ef43a7>
- Official dataset documentation:
  <https://droid-dataset.github.io/droid/the-droid-dataset>
- Official paper and license statement:
  <https://autolab.berkeley.edu/assets/publications/media/2024-RSS-DROID.pdf>
- Scene-count definitions: the paper reports 564 consolidated scenes in the
  abstract/main text and documents 2,080 collection-time scene IDs plus its
  grouping/deduplication procedure in Appendix D.
- External source metadata, shard files, and receipt:
  `C:/CodexArtifacts/pretrained-reuse-r2-local/droid-100-train-shards-20261208-attempt-01/`
- GCS dataset-info SHA-256:
  `58646aa75fd054a0d8670edd676620267adb32550dc228545d70a3418abb1834`.
- GCS feature-schema SHA-256:
  `4c556e2e38e179e41089e07cf54273b1540d67d3c78a420898370329813c9a25`.
- Bounded raw identity-join receipt (metadata payloads only):
  `C:/CodexArtifacts/pretrained-reuse-r2-local/droid-raw-metadata-join-20261208.json`
  (SHA-256 `1697dfc9958c6840f23987fbaefd3b1d5f1d4f50ac6a07c2b9e6e1f6fde46650`).
- No dataset payload other than the four cited TRAIN episodes was acquired;
  no model, checkpoint, evaluation, or GPU was used.
