# RoboCasa365 decision-task cohort screen — 2026-12-07

## Decision

`REVIEW_NOT_ADMITTED_FOR_FIT`. I selected four previously unacquired
pretraining-task archives with instruction-conditioned object selection,
size-ordering, and temporal manipulation targets. All four are pinned to one
official NVIDIA dataset revision and their local archive SHA-256 values match
the publisher's LFS hashes. The cohort is useful for designing a narrow
video/state/language-to-action study, but it is not a trustworthy quality
benchmark for the requested multimodal Decision model:

- The four archives contain 421 episodes and 408,962 frame rows, but only 197
  scene groups remain after excluding the 14 prior local RoboCasa archives.
  This is below the roadmap's provisional 200-group screen before splitting
  into train and validation.
- Scene reuse is substantial: the four archives contain 386 unique scene
  groups; 189 overlap a prior local archive, and 24 task memberships duplicate
  scene groups across the new tasks. All six task pairs share at least two
  scene groups.
- `MultistepSteaming` has 64 instruction variants across 101 episodes. Of
  these, 17 have no scene group fresh relative to prior local data, and 37
  have only one fresh scene group. That support cannot provide a useful
  held-out estimate per instruction.
- The labels are task instructions, demonstrated continuous actions, sparse
  reward, and terminal `done`. The archives contain no supplied-option
  probability target and no audio. `annotation.human` field names do not by
  themselves establish an independent annotation audit.

No split or fitting was performed. More rows or more output branches would not
repair the missing independent task support and target-contract limitations.

## Pinned source and acquired files

- Publisher: [NVIDIA PhysicalAI Robotics Manipulation Kitchen Demos](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Manipulation-Kitchen-Demos/tree/522e4ffa3bb9d9729f79b241c65fc9e589f2659c).
- Exact dataset revision: `522e4ffa3bb9d9729f79b241c65fc9e589f2659c`.
- Dataset card declares CC BY 4.0. Pinned README SHA-256:
  `cca8c1790b36f1c0be28d74ae2e02f64487bc29abd281dffc9e1da073a793b87`.
- The four immutable source archives and verified SHA-256 values are recorded
  in the [machine-readable cohort manifest](../../manifests/pretrained_reuse/robocasa365-decision-task-cohort-screen-20261207.json).
- Total archive bytes: 1,623,592,960. Files are under the new external attempt
  directory:
  `D:\CodexArtifacts\pretrained-reuse-r2-local\robocasa365-decision-task-quality-screen-20261207-attempt-01\`.
- Download receipt SHA-256:
  `5f195ff3ae4ff4bdcaed65ca887db6215c0abb64f248b78ce0e0fef2395125f8`.
- Full machine audit SHA-256:
  `8fdcbd84d7315b6b119dc2bb17e93fa039373e4c5c0e4086437987774a8f4cd4`.
- Reusable auditor:
  [`audit_robocasa_task_archive_collection.py`](../../scripts/audit_robocasa_task_archive_collection.py).

Reproduction command (choose an unused output path; existing evidence is
never overwritten):

```powershell
python scripts/audit_robocasa_task_archive_collection.py `
  --receipt D:\CodexArtifacts\pretrained-reuse-r2-local\robocasa365-decision-task-quality-screen-20261207-attempt-01\download-receipt.json `
  --prior-root C:\CodexArtifacts\pretrained-reuse-r2-local `
  --revision 522e4ffa3bb9d9729f79b241c65fc9e589f2659c `
  --output D:\CodexArtifacts\pretrained-reuse-r2-local\robocasa365-decision-task-quality-screen-20261207-attempt-01\quality-audit-reproduced.json
```

The dataset metadata describes 16-dimensional proprioceptive state, 12-D
continuous action targets, and three 256×256 RGB H.264 camera streams at 20
fps, with no audio. Camera payloads were hashed but not decoded, so this audit
does not claim exact frame-level cross-camera/state synchronization.

## Task and label support

| Task | Episodes / frames | Raw scene groups | Fresh scene groups | Instructions | Fresh per-instruction support |
|---|---:|---:|---:|---:|---|
| ChooseRipeFruit | 108 / 45,992 | 106 | 50 | 8 | 7 present in fresh groups; one absent; present variants span 4–13 groups |
| MultistepSteaming | 101 / 174,569 | 98 | 56 | 64 | 17 absent; 37 variants have one group; present variants span 1–3 groups |
| PortionOnSize | 106 / 127,077 | 103 | 54 | 1 | 54 groups for its repeated instruction |
| SizeSorting | 106 / 61,324 | 103 | 49 | 2 | 10 groups for one instruction and 40 for the other |

The fields are well-formed at the archive level: episode manifests, metadata,
Parquet rows, and all three camera file paths align; total frame rows match
`info.json`; state/action/reward values are finite; timestamps increase
strictly; frame indices are contiguous. There are 1,263 unique video hashes
and no exact video-hash duplicates either within the candidate cohort or
against the 14 prior local tar archives.

Reward is sparse across the cohort (7,398 positive frames / 408,962 rows), and
`done=true` appears once per episode (421 rows). These can be auxiliary
success/termination signals, but their sparse support and relationship to the
demonstrated task sequence need explicit baselines before they become model
targets. The source task name is constant within each archive; instruction
variants are not 64 independent task families.

## What this evidence permits

The archives could support a future narrow robot-control study with distinct
action and sparse outcome heads over a shared representation. They do not
support speech, drawing, audio/video fusion, or a general option-probability
benchmark. The action labels are demonstrations, not adjudicated optimal
decisions. The simulator/task may make action labels predictable from task
progress or state alone; a future protocol would need frozen instruction-only,
state-only, video-only, and joint controls, plus temporal shuffling and
progress baselines. The previous expanded RoboCasa four-loss comparison was
already worse than action-only, so this screen does not justify repeating that
architecture on the same exposed four-family cohort.

I did not generate new subtask labels from privileged simulator state, decode
video, create train/validation splits, load a model, fit a readout, score
validation, access sealed audit data, or use the GPU. The 1.62 GB archives and
all existing runs/checkpoints remain outside Git and unchanged. The machine
auditor and tests are the only code changes; focused CPU tests and Ruff pass.
The post-download disk check showed about 2.40 GB free on C: and 47.70 GB on
D:; the new archives were stored on D: and did not consume the 2 GiB C: reserve.

## Next data gate

Continue source discovery for an independently labeled task set that matches
the product's actual probability-output contract. If this simulator source is
revisited, first add enough *fresh scene groups per task* to create a
predeclared group-held-out split, then establish per-option/action support and
shortcut baselines. Do not fill the remaining three-group gap to 200 by
adding an arbitrary task: even 200 total groups would not fix the weak
instruction-level support or provide audio. Keep this cohort `REVIEW` and do
not use it to claim general, cross-modal Decision quality.
