# xPhi-Ego-100 video + IMU source screen — 2026-12-01

## Disposition

`CANDIDATE_PENDING_ACCESS_APPROVAL_AND_GROUP_AUDIT`. This is a smaller,
balanced-task alternative to HubEgo for a video + head-IMU temporal pilot. The
public card reports 152 workers, eight sites, eight work categories, and
approximately 100 hours. It does not meet the repository's provisional 200
independent-group planning floor even before per-task counts are known. Do not
fit or score it as a quality benchmark unless a task-specific group analysis
and the access gate pass.

Only the public Hugging Face dataset card and repository API metadata were
read. The `metadata/clips.parquet`, WebDataset shards, annotations, video,
IMU, and any held-out data were not accessed. No account form was submitted,
model was run, or GPU/cloud compute used.

## Pinned public source and declared terms

- Dataset: `xphirobotics/xPhi-Ego-100` at revision
  `ad5f2bfb9e126c4bc451186ca701d11e7ddec353` (observed 2026-12-01).
- Hugging Face API metadata reports `gated=auto`, `private=false`, and
  `license=apache-2.0`.
- The public card reports 100.1 hours, 2,012 clips, 10,815,632 frames, 152
  participants, eight sites, and eight trade/task categories with 12.5 hours
  each. Video is 1080p/30 fps HEVC; the card says there is no audio. A head
  IMU supplies 3-axis accelerometer and gyroscope data at about 29.4 Hz.
- The card lists a total size of 195.5 GB, divided into 100 mixed-task shards
  of about 2 GB. The local D: free space at inspection was
  235,936,747,520 bytes. No media is needed for initial metadata screening.
- The access page requires accepting conditions and asks for a real work email
  and phone number. Do not submit personal information without the account
  owner's explicit approval.

Source: [pinned official dataset card](https://huggingface.co/datasets/xphirobotics/xPhi-Ego-100/tree/ad5f2bfb9e126c4bc451186ca701d11e7ddec353),
[Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0).

## Data quality and task fit

The collection has stable anonymous participant and site IDs, clip/task
metadata, synchronized head-IMU, and model-generated action, scene, unusable
span, and hand-pose labels. This could support a bounded video + IMU task with
an action/step target and a separate future-IMU or hand-motion objective, but
these annotations are not automatically ground truth. Audit each task's label
support, generated-label coverage, usable footage, sensor coverage, and
video/IMU alignment before use.

The task categories are reportedly balanced by hours, not by independent
workers. There are 152 workers total and eight collection sites; per-task
participant counts and cross-task worker overlap are unknown until the gated
metadata are available. A random clip split would leak people and worksites.
Any eventual split must group by participant, keep a second site-held analysis
separate, and check recording/media duplicates. Because there are fewer than
200 total participants, this is presently under the provisional group floor
for the goal's primary quality evaluation.

Privacy is better specified than in some alternatives: the card says adults
gave recorded consent, audio was removed, and worker/site IDs are anonymous.
However, participant/site distribution is concentrated by design, annotations
are model-generated, and the dataset remains access-gated. No privacy claim was
independently verified from raw media.

## Decision and next gates

Keep this as a secondary candidate, not an admitted training source. It may be
useful for an engineering check of frame/IMU synchronization after the account
owner approves access, but such a check would not demonstrate broad task
quality. The more scalable HubEgo-100K candidate remains preferable for
independent contributor coverage if its access is approved and its annotation
quality passes. Neither source contains audio.

After access approval, first fetch only the pinned metadata and annotation
tables, then report contributors/sites per task, participant overlap across
tasks, label coverage and agreement/review strata, sensor/video timing checks,
and exact file sizes. If per-task independent support remains below the
predeclared gate, reject for primary quality evaluation instead of weakening
the group rule. Do not acquire full shards or video until that audit passes.

## Provenance

- Screen date: 2026-12-01 (JST); source repository revision pinned above.
- C: 0 bytes free; D: 235,936,747,520 bytes free.
- No dataset payload, model, media, or experiment artifact was added or
  modified.
