# RoboCasa365 AddIceCubes data-quality audit — 2026-12-07

## Decision

`REJECT_FOR_MULTI_OUTPUT_DECISION_FIT`. The pinned archive is usable as a
rights-cleared, single-skill action-demonstration source, but it does not
provide distinct task-stage labels for separate output branches. All 70,752
rows have the same `annotation.human.task_name` value (`AddIceCubes`). The
only variation in task-description labels is the instruction to put two or
three ice cubes in a blender. The action field is a 12-dimensional continuous
vector, not a supplied-option Decision label. Do not claim this archive tests
branch specialization or calibrated Decision quality.

The screen is still useful for data planning: after conservatively excluding
every `(layout_id, style_id)` scene pair present in the 12 RoboCasa tar
archives already in the local artifact root, 64 of 107 scene pairs remain
unseen relative to those local archives. No train/validation split was made,
because the available labels do not support the intended multi-output task.
This does not establish independence from all model pretraining or from any
artifact outside that inventoried root.

## Pinned source and local artifact

- Official upstream: [`robocasa/robocasa` at
  `8471065f52d088a0070d310c0d6ed599d099089e`](https://github.com/robocasa/robocasa/tree/8471065f52d088a0070d310c0d6ed599d099089e).
- Dataset source key: `pretrain/composite/AddIceCubes/20250829/lerobot.tar`.
- The official repository states that its assets and datasets are CC BY 4.0;
  preserve attribution and asset notices.
- Publisher Range response: 254,197,760 bytes (`application/x-tar`).
- Local archive SHA-256:
  `11007a89fde56d67ca6b19886dfa243c4a81636d521137a92ce497fd245a57f8`.
- External attempt:
  `C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa365-add-ice-cubes-data-quality-screen-20261207-attempt-01\`.
- Audit script SHA-256:
  `d357349e6be7204143522660cd280901f1292c785ade685fbbdb9dc27b04602e`.
- Machine audit SHA-256:
  `508b93eea31eac7420dc9898f1080c943f0a692220522b258329ae4d55ec5e95`.
- The audit scanned 12 previously downloaded RoboCasa tar archives from
  `C:\CodexArtifacts\pretrained-reuse-r2-local\`. This included duplicate
  archive copies and the previously downloaded OpenDrawer target archive;
  excluding any scene pair found in any of them is conservative.

## Dataset checks

| Check | Result |
|---|---:|
| Tar members / summed member bytes | 899 / 253,530,143 |
| Episode metadata / parquet / video presence | 110 / 110 / 110 |
| Parquet rows | 70,752 |
| Scene pairs (`layout_id:style_id`) | 107 |
| Scene pairs in prior local RoboCasa archives | 43 |
| Scene pairs remaining after that exclusion | 64 |
| Episodes for “two ice cubes” / “three ice cubes” | 49 / 61 |
| Scene pairs carrying those instructions | 47 / 61 |
| Frame rows by task name | `AddIceCubes`: 70,752 |
| Action vector | 12 dimensions; all finite |
| Timestamp and frame-index checks | finite, strictly increasing timestamps; contiguous indices |
| Video files | 330: 110 each for left, right, and eye-in-hand views |
| Video member bytes | 172,452,218 |

Three scene pairs have two episodes each; one scene pair occurs with both
instruction variants. Thus episodes and frame rows must not be treated as
independent groups, and the two instructions must remain together by scene in
any later split.

## Reproducibility, storage, and scope

The audit read `info.json`, `modality.json`, task and episode JSONL metadata,
per-episode `ep_meta.json`, and parquet state/action/annotation columns
directly from the tar. It compared scene IDs with the 12 local RoboCasa
archives. The archive bytes were read for SHA-256. A later six-clip visual
spot check decoded selected MP4 members in memory; no full archive extraction
or feature extraction occurred. No model fit, validation scoring, or GPU use
occurred. No existing dataset, run, checkpoint, or artifact was changed. The
archive and audit files were added only to the new attempt directory.

C: had 2,459,721,728 bytes free after the archive and audit were written,
about 2.29 GiB. The file was not extracted. Keep the 2 GiB free-space reserve;
the next archive is not safe to acquire until its full working footprint is
known and enough additional space is available.

## Next data gate

Prioritize a fresh composite task with genuinely varying per-frame subtask
labels and a task-valid output contract. Before another acquisition, verify
its exact archive size and extraction/feature-cache budget, label support by
scene, missingness, repeated instructions, and scene overlap with all prior
local archives. The sampled complex RoboCasa365 composite archives checked by
Range were 439–908 MB, which does not fit the current storage headroom while
preserving the 2 GiB reserve. Do not compensate by deleting retained runs or
by weakening the reserve.

This source screen does not close R2 or any four-modality quality gate.

## Video content spot check

To check that metadata-level validity corresponded to actual temporal visual
content, decoded one episode from each instruction variant (`episode_000000`,
2 cubes; `episode_000002`, 3 cubes) in each of the three registered cameras.
PyAV decoded all 524 and 886 frames, respectively, at 20 fps and 256×256.
Five evenly spaced frames per episode/camera were reviewed in a contact sheet.
The clips contain non-static robot/environment interaction and different
scene layouts; videos are present and decodable. This six-clip spot check is
not a label-accuracy audit, pixel-level cube-count verification, or evidence
that vision is necessary to answer a task. The instruction itself names the
requested count, while the archive's per-frame task label remains constant.

The contact sheet and its metadata are external, non-training QA artifacts:

- `C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa365-add-ice-cubes-video-sample-qa-20261207-attempt-01\sampled_frames_contact_sheet.jpg`
  SHA-256 `de311c0fa1f5dfdbf51af0e34182876f0e2358b502601f47a1b4d5264183bb05`
- `sampled_frames_metadata.json` SHA-256
  `dd03c037fcc015c2ce05f5daae14aa3df775b87a556109a85868a5cbde3608ac`

No archive, frames, or media were added to Git. No model was fit and no GPU
was used.

## Data-first next candidate

The next stronger candidate is the pinned RoboCasa365 `GetToastedBread`
composite-task pretraining archive (`pretrain/composite/GetToastedBread/20250731/lerobot.tar`,
450,590,720 bytes). Its task description includes starting a toaster,
waiting for the lever to pop, and moving the bread, which yields a more
meaningful temporal-state target than a constant skill name. The official
[subtask-label pipeline](https://robocasa.ai/docs/build/html/use_cases/subtask_annotations.html)
can regenerate per-frame subtask labels from each episode's simulator states
and model XML; these are privileged labels and are not valid for RoboCasa365
leaderboard training. The [composite-task catalog](https://robocasa.ai/docs/build/html/tasks/composite_tasks.html)
describes the task sequence. Before fitting, screen this task's label balance,
scene-group support, split disjointness, and media alignment. The current C:
free space is 2,451,464,192 bytes (about 2.28 GiB). The archive alone would
reduce free space to about 1.86 GiB, roughly 140 MiB below the existing 2 GiB
reserve; extraction and feature-cache costs are still unknown. Therefore this
archive has not been downloaded or admitted, and the data-quality gate remains
open.

The public Box share page was read without retrieving archive bytes. It reports
item ID `2142285676361`, ETag `3`, two stored versions, filename `lerobot.tar`,
size `450590720`, and `canDownload=true`. ETag/version metadata is not a
content hash, so it does not pin an immutable archive version. The observed
fields are preserved at
`C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa365-get-toasted-bread-source-screen-20261207-attempt-01\source-metadata.json`
(SHA-256 `449b1a142b688bc1cdc6ac620c995099a325c4f2e30aeadca279c6c58b583778`).
The archive hash remains `UNKNOWN_NOT_DOWNLOADED`.

### Target semantics checked against the pinned labeler

The pinned source includes `GetToastedBreadLabeler`, which expands its four
documented subtasks into five frame-level stages: `press`, `wait`, `pick`,
`navigate`, and `place`. Its stage boundaries are derived by replaying
privileged simulator state, not by independent human judgment. This gives a
more varied temporal target than AddIceCubes' constant task-name label, but
does not prove the archive contains balanced, observable, or scene-independent
examples. Exact per-episode support remains unknown until the archive is
audited. A future train-only screen must compare task-instruction-only and
normalized-progress-only baselines with video-only, proprioception-only, and
joint readouts; otherwise the fixed task sequence can make apparent temporal
accuracy misleading. Treat the generated stage label as a simulator behavior
target, not a general-world correctness label.

The labeler source at the same upstream commit is
[`get_toasted_bread.py`](https://github.com/robocasa/robocasa/blob/8471065f52d088a0070d310c0d6ed599d099089e/robocasa/utils/subtask_labeling/toasting_bread/get_toasted_bread.py),
SHA-256 `f0b68a83579e71496c1d227edeaa327d503f41079da20257150d6a874fbd903f`.
Its observed stage vocabulary and source hash are recorded in the external
`labeler-metadata.json` (SHA-256
`3f97fbd698ae6c665e49a80091380931c4821b5d35a30f8073b93b8566c4dcfe`).
No RoboCasa package, simulator assets, archive labels, or stage counts were
loaded in this check.
