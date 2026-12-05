# Wake Egocentric 100h source preflight — 2026-12-02

## Disposition

`CANDIDATE_NOT_ADMITTED_GATE_AND_TASK_PENDING`. This is a promising metadata
lead for a narrow **video + IMU** task: the publisher reports 448 contributors,
926 episodes, 160 tasks, and a stable contributor ID that could support an
identity-grouped split. It is not an audio/video source. The release contains
no measured robot actions, no hand tracking, and zero-filled `action` and
`observation.state` fields. Task title/instruction classification might be
possible, but those text fields can reveal the target and do not establish a
useful Decision target. No concrete option-based task or benefit from using
both video and IMU is established.

The Hugging Face repository is marked `gated: auto`. Its landing page says
users must agree to share their Hugging Face information to access files.
Although the publisher card also describes the dataset as free/public, this
audit did not accept the gate, submit personal data, or request access. No
Parquet, metadata payload, video, checksum file, or sample data was downloaded.
The publisher-declared Apache-2.0 license is recorded as a claim, not as
independent confirmation of every contributor's underlying rights or the gate
terms.

The full export is about 492 GiB, more than the last observed 214.50 GiB free
on D: (C: had about 0.23 GiB free). The card offers a metadata-only path of
about 1.6 GB, but its files are behind the automatic gate. Do not stage even
that subset until access is authorized and the task/label plan passes review.

## Pinned public metadata

- Dataset card: [Wake Egocentric 100h](https://huggingface.co/datasets/wake-inc/egocentric-100h), viewed 2026-12-02.
- Hugging Face repository API: `https://huggingface.co/api/datasets/wake-inc/egocentric-100h?blobs=true`.
- API revision: `b4d2fe6bab57e83fce2edb3a1178f0660428057e`.
- Repository API reported `private: false`, `gated: auto`, and card license
  `apache-2.0`.
- Pinned README Git blob ID: `8dc5f47808e0b0953bc6e9d9e7d95978f2659a71`;
  size 28,132 bytes. It was not fetched as a raw file. The landing-page card
  text and repository API listing were read.
- Publisher card claims: 100.31 hours, 926 episodes, 10,832,086 frames, 160
  tasks, 448 contributors, 44 countries, 54 capture devices. All episodes are
  in a single `train` split; the source does not provide a reserved validation
  or test split in the card.
- Modalities: head-mounted RGB video and time-aligned IMU (linear acceleration,
  gyroscope, orientation); **no audio**. The card reports 10,659,857 frames
  with IMU samples out of 10,832,086. The balance is zero-filled in the table.
- The card says no episode has hand tracking and `observation.state` and
  `action` are zero-filled. No robot action stream or task success labels are
  supplied in this export.
- The publisher says episodes were recorded by contributors on their own
  devices under a contributor agreement, and the declared license is Apache
  2.0. The actual access gate and underlying rights scope remain unreviewed.

## Listing and resource consistency

The repository API listed 1,860 files totaling 528,232,585,970 bytes. The
card's `wake-delivery.json`-based packaged-export claim is 1,857 files and
528,232,035,486 bytes, a difference of 3 files and 550,484 bytes. The API
listing separates into 926 video files (526,659,807,332 bytes), 926 Parquet
data shards (1,570,853,328 bytes), and metadata/sums/card files. These pointer
sizes are API metadata only, not verified downloaded payloads. The card says
most video is HEVC/H.265 (824 episodes) and warns that LeRobot's default random
access timestamp tolerance fails for many frames; it recommends ordered
decoding or exact frame-index seeking. Runtime compatibility has not been
tested.

The published scale and storage format make a full download infeasible under
current local free space. Selecting a small handful of videos would not be a
defensible quality experiment: the new source has one official split, long-tail
tasks, and no supplied decision-success labels. Contributor IDs could support
a group split only after authorized metadata review and balance checks.

## Gates before any use

1. Obtain user authorization before accepting the Hugging Face auto gate, which
   asks to share account information. No access was accepted here.
2. Resolve the 1,857/1,860 file and byte-count discrepancy using authorized
   pinned files and checksums.
3. Review the access conditions and rights scope for contributors and content;
   the card's Apache-2.0 declaration alone is not a full rights audit.
4. Define a Decision target that is not leaked by task title/instructions and
   has checkable supplied options. Require text-only, video-only, IMU-only, and
   joint controls to demonstrate that the proposed sensors add information.
5. Use contributor-disjoint groups and audit task, country, and device balance;
   the repository currently exposes only one official split.
6. Prove decoder/frame-index alignment under the available runtime before
   acquiring even a bounded media cohort. The card documents known random-seek
   timestamp failures and mixed H.264/HEVC codecs.
7. Estimate an authorized, grouped train/validation subset and storage budget;
   do not assume that the 1.6 GB metadata-only path is accessible or sufficient
   for model quality work.

## Access and compute record

Read only the public dataset landing-page card and Hugging Face repository API
metadata/file listing. Did not accept the automatic access gate, provide
account/personal information, fetch any data file/checksum/payload, or use
video, Parquet rows, models, features, or sealed audits. No training,
evaluation, GPU, cloud, or paid compute. No existing data, artifact, run,
worktree, or PR was changed.

Machine-readable receipt:
[wake-egocentric-100h-source-preflight-20261202.json](../../manifests/pretrained_reuse/wake-egocentric-100h-source-preflight-20261202.json).
