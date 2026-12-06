# EgoSight-Sample-500H source and quality screen — 2026-12-07

## Decision

Keep this source as **`REVIEW_NOT_ADMITTED`**. Its advertised synchronized
video, IMU, hand-pose and language streams make it a potentially relevant
dataset for the shared-latent / multiple-output-loss hypothesis. The public
source evidence is not enough to establish reliable labels, independent
groups, participant-use scope, or a usable subset. No data payload was
downloaded or opened, no license was exercised, and no model or GPU was used.

## What the publisher advertises

The publisher's dataset card describes a 500-hour release of egocentric
bimanual activities. It lists six synchronized H.264 camera streams, head and
camera poses, 21-keypoint hand pose streams, approximately 400 Hz
accelerometer/gyroscope topics, episode task descriptions, and time-bounded
subtask descriptions. The card marks the release CC BY 4.0 and describes
`operator_uuid`, `scene`, `task_id`, and `episode_uuid` metadata.

This could support a narrow multi-output study: a frozen visual/temporal
representation with distinct heads for subtask choice, hand-pose prediction,
and future IMU/pose state. Such a study would test a specific temporal
sensorimotor task, not the full text/image/audio/video product objective. The
card explicitly lists no audio topic, no populated skill taxonomy, and no
episode-success/reward labels. It says subtask text is not a per-frame action
class. Those targets cannot be silently reinterpreted as high-confidence
Decision labels.

## Data-quality and access gates

- A metadata API request to the publisher's Hugging Face repository returned
  HTTP 401 (`Authentication required`). We could not enumerate files, read a
  pinned dataset card from the API, inspect schemas in actual MCAP records,
  count independent operators/scenes/tasks, or verify any split. This is an
  access limitation, not proof that the source is private or unusable.
- The indexed publisher card reports CC BY 4.0. The materials inspected here
  do not establish the scope of participant consent/releases for model
  training, nor whether all embedded human video and derived pose data are
  covered. Treat both as **UNKNOWN** pending the publisher's actual data terms
  and collection/use statement.
- The card does not provide a measured annotation agreement, adjudication
  process, per-segment reviewer provenance, or error audit. Task/subtask
  descriptions are useful supervision candidates, but their quality is not
  yet established.
- The card exposes plausible grouping fields but no declared train/validation
  partition. A future split must group by operator and recording session at
  minimum, then check nested scene/task identities and exact/near-duplicate
  episode or media reuse. The counts and overlap are **UNKNOWN** until the
  metadata inventory is available.
- One file page at the observed revision reports a 456 MB MCAP and gives a
  SHA-256. This proves only that one large item is listed; total release size,
  file count and a publisher-supported bounded subset are **UNKNOWN**. Do not
  infer a convenient subset from the filename or download arbitrary samples.
- The observed revision is `868ca352206bcdb95207e345e948e864a9267a4b`.
  The publisher page has been indexed with updated content, so pinning a
  single file does not freeze the full release. A complete commit/tree
  inventory and file hashes are required before any acquisition.

## Admission requirements

Before fitting or evaluation, obtain authorized access and record the exact
terms, revision and tree hash; inventory all files and sizes; inspect the
embedded schemas and a predeclared small subset; verify consent/use scope;
audit label provenance and segment consistency; count unique operators,
sessions, scenes, tasks and groups; construct a deterministic operator/session
group split; and scan for cross-split media/content overlap. Then freeze a task
contract with matched text-only, video-only, IMU-only and joint controls,
missing/shuffled/stale-stream tests, and separate losses for explicitly
defined targets. If those gates fail, retain this as a source-quality
reference and do not train on it.

## Reproducible public references

- [Publisher dataset card](https://huggingface.co/datasets/BodenAI/EgoSight-Sample-500H)
- [Observed pinned file page](https://huggingface.co/datasets/BodenAI/EgoSight-Sample-500H/blob/868ca352206bcdb95207e345e948e864a9267a4b/Warehouse/0dbda20d-1e5e-4bb4-9558-40598ccc1406.mcap)
- [Machine-readable screen manifest](../../manifests/pretrained_reuse/egosight-sample-500h-source-screen-20261207.json)
