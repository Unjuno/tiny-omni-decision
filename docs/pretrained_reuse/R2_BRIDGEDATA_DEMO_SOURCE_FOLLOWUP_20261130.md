# BridgeData V2 demonstration-source follow-up — 2026-11-30

## Decision

Keep the official BridgeData V2 demonstrations as a **review candidate for a
narrow video + robot-state + instruction → recorded-action task**. Do not treat
this source as evidence for audio understanding, successful/optimal behavior,
general Decision quality, or the full Omni target. No model was fitted from this
screen.

This is a more relevant motion-output source than the saturated Perception Test
corpus, but it is not ready for a quality experiment until a session-grouped
subset and validation design are frozen. The complete teleoperated archive is
far larger than the current D: free space; only small indexed samples were
retrieved.

## Why inspect this source

The previous three-arm pilot exhausted its 7,392 unique Perception Test train
rows by its selected checkpoint and then repeated them. It did not provide a
strong motion-action target. BridgeData could supervise the user's proposed
motion branch using an image, proprioceptive state, language instruction, and
the recorded next action. The [official project page](https://rail-berkeley.github.io/bridgedata/)
describes 60,096 trajectories, 24 environments, 13 skills, language
instructions, and a CC BY 4.0 data license. The [official download index](https://rail.eecs.berkeley.edu/datasets/bridge_release/data/)
lists `demos_8_17.zip` at about 411.1 GB and `scripted_6_18.zip` at about 30
GB. The D: drive had about 188.7 GB free at the time of this screen.

The full demo archive supports byte ranges. Its HEAD evidence was:

- URL: `https://rail.eecs.berkeley.edu/datasets/bridge_release/data/demos_8_17.zip`
- Size: `441,422,383,515` bytes
- Last-Modified: `Sun, 20 Aug 2023 18:10:14 GMT`
- ETag: `"66c6d3099b-6035eac6028cc"` (server validator, **not** a verified content hash)
- Range responses: HTTP 206 confirmed

No full archive was fetched. Twelve 1 MiB windows distributed across its ZIP
central directory were inspected; they showed trajectories carrying
`lang.txt`, `obs_dict.pkl`, `policy_out.pkl`, and image files across RSS, ICRA,
BridgeData v1/v2, and FLAP directory families.

## Sample-level checks

For the schema preview, one path-sorted example was extracted from each eligible
central-directory window, while keeping collection sessions distinct. Eleven
sample trajectories were obtained. A restricted NumPy-only unpickler read the
state/action fields; arbitrary pickle globals were rejected. Every sample
passed these structural checks:

- finite 7D robot state and 7D action values;
- strictly increasing timestamps;
- action count exactly one shorter than observation count;
- a fixed-view `images0/im_0.jpg` frame and a non-empty language instruction.

The sampled episodes ranged from 18 to 98 action rows. Instruction styles varied
(`put pear in bowl`, multi-line relative placement requests, and “sweep into
pile”); some `lang.txt` examples include `confidence:` metadata. The
[official raw-to-NumPy converter](https://github.com/rail-berkeley/bridge_data_v2/blob/bc60a35b701a12021c8c95e9d8601274d3acd928/data_processing/bridgedata_raw_to_numpy.py)
removes lines containing `confidence` before use. Three of the eleven sampled
images were visually checked; none showed a person. This small visual check
does not establish that the entire archive is free of people.

This is demonstration alignment, not outcome adjudication. The sample does not
prove that each action is successful, optimal, or the only valid action for the
instruction. It also does not measure generalization, input necessity, or
probability calibration.

## Split-integrity finding

The official converter's `process_dc` function shuffles trajectories inside
each dated collection directory, then assigns them to train or validation by a
trajectory ratio. A split produced this way can put trajectories from the same
recording session on both sides. Any project evaluation must instead keep each
complete collection session in one split. Task and environment balance must be
measured after that grouping; the current screen has not established how many
independent sessions support each task.

## Scripted subset is a different and weaker candidate

`scripted_6_18.zip` has an official archive index size of `32,458,128,057`
bytes. Its complete central directory was fetched by HTTP range into the
external screen artifact and hashed as
`fcfd1c026790771447a9ec5a09665a900fa2eeffb57d3120c3fe8cb0b9938cd0`. Parsing
the index found 9,701 `obs_dict.pkl` trajectories across 126 collection
sessions and 18 task directories, with about 33.05 GB of uncompressed entries.
This is 30 fewer trajectory records than the official page's 9,731-rollout
figure. No language files were present. All eleven indexed `collection_metadata.json`
files describe `policy_desc: "human demo"`, despite this being the scripted
archive and the official page describing 9,731 scripted rollouts. The action
and observation samples were finite and aligned, but this provenance
discrepancy remains unresolved. Do not use that subset for language-conditioned
training.

The full metadata evidence and sample hashes are in
[`bridgedata-demo-sample-20261130.json`](../../manifests/pretrained_reuse/bridgedata-demo-sample-20261130.json).
External artifacts are preserved under:

`D:\CodexArtifacts\pretrained-reuse-r2-local\bridge-demo-metadata-sample-20261130-attempt-02`

An earlier `attempt-01` sample parser selected one session repeatedly because
the ZIP contains both a top-level and an inner `raw/` directory. Its output is
preserved but excluded from this evidence. The corrected attempt uses the last
`raw` path segment.

## Next gate

If this source is used later, the task must remain explicit: predict the
recorded next action from the current visual and state history plus the
instruction. Before training, build a new immutable subset manifest from the
official archive using full session IDs; record actual selected bytes, action
coverage, instruction quality, task mix, and unique scene/session counts; then
prove zero session overlap. Compare state-only, video-only, and video+state
controls. A separate next-state loss may be compared against action-only under
the same frozen split. Report it only as narrow robot demonstration prediction,
never as overall Omni or success-rate quality.

Source revision, per-file hashes, exact paths, structural findings, licensing
evidence, and limits are recorded in the machine-readable manifest. No source
weights, frozen corpora, previous runs, or checkpoints were changed.
