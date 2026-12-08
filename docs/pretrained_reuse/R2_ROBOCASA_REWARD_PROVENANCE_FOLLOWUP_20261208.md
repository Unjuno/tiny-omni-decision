# RoboCasa reward provenance follow-up — 2026-12-08

## Finding

The current local TRAIN audit did not establish the semantics of
`next.reward` in NVIDIA's pinned 40-task derivative. A separate, primary-source
report from the RoboCasa repository provides stronger but narrowly scoped
evidence: for the first 50 complete episodes in each of 18 official RoboCasa365
v1.0 `pretrain/atomic` atomic-seen tasks (900 demonstrations total), an upstream
issue commenter reports that all 900 released demonstrations had successful
reward labels. State-based replay with the original checker passed 843/900; after
synchronizing restored fixture geometry, it passed 900/900 without changing
recorded states, actions, reward labels, or success thresholds.

This is useful provenance evidence for that official v1.0 sample. It does not
verify the `next.reward` values in the separate NVIDIA
`PhysicalAI-Robotics-Manipulation-Kitchen-Demos` revision used by this project,
does not establish coverage of the project's selected 40 tasks, and does not
show that open-loop action execution succeeds. The upstream discussion
explicitly treats state-based replay and action replay as different problems;
reported action-replay results on five tasks range from 70% to 96% and are not
measurements of this project's cohort.

## Evidence and scope

- Primary source: [RoboCasa issue #209](https://github.com/robocasa/robocasa/issues/209),
  especially the September 15, 2026 report and later comments. The author's
  organizational role is not asserted here.
- The state-restore correction is proposed in [PR #225](https://github.com/robocasa/robocasa/pull/225),
  which was still open when checked on 2026-12-08. Its correction addresses
  fixture-pose / task-target synchronization during state restoration; it does
  not fix open-loop action replay.
- The official RoboCasa dataset overview reports Human pretraining at 300
  tasks / 2,500 scenes and distinguishes it from target task data. The issue's
  cited 900-episode sample is specifically `pretrain/atomic`, not a verified
  row-level match to the project's NVIDIA derivative.
- This follow-up read no local dataset payload, validation or reserved labels,
  model, checkpoint, or GPU. It did not change any source data or prior result.

## Decision

- Retain the earlier local conclusion as written: the shape and timing of
  `next.reward` in the NVIDIA cohort alone do not independently prove task
  success.
- Do not apply the 900/900 result or the five-task action replay rates to the
  NVIDIA cohort. Do not filter, relabel, or reweight its episodes from this
  external evidence.
- For any future outcome-quality claim, establish exact dataset/revision/task
  provenance and evaluate the NVIDIA cohort with a pinned success-check path
  on scene-group-held-out episodes. Report recorded-label agreement separately
  from open-loop action execution and action imitation error.
- Treat RoboCasa as a narrow robotics video/state/instruction/action source; it
  has no audio and cannot establish four-modality Omni Decision quality.

## References

- Official [dataset overview](https://github.com/robocasa/robocasa/blob/main/docs/datasets/datasets_overview.md)
- Project's local [reward/done support audit](R2_ROBOCASA365_REWARD_DONE_SUPPORT_AUDIT_20261208.md)
- Project's local [action/outcome semantics recheck](R2_ROBOCASA365_ACTION_TARGET_SEMANTICS_RECHECK_20261208.md)
