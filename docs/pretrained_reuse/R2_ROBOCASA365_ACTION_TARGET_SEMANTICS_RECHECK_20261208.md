# RoboCasa365 action / outcome target semantics recheck — 2026-12-08

## Finding

The local TRAIN audit establishes that the chosen trajectories are aligned and
that action/reward/done fields are present; it does **not** establish that
recorded actions are reliably executable or that low action error implies task
success. The upstream RoboCasa discussion separates three issues that must
not be collapsed:

1. Recorded reward reflects the source scene in which the demonstration was
   made; replaying state into a freshly sampled scene can make a success checker
   disagree. The upstream PR author says the shipped reward remains consistent
   with the recorded scene after this reconstruction issue is corrected.
2. The separate open-loop action replay can still fail because of controller,
   contact, or state-initialization divergence. Upstream reports 70–96% replay
   success on five tasks, and a separate four-episode diagnostic found failures
   caused by first-step controller-frame initialization.
3. These external reports are not measurements of this project's exact 40
   selected tasks. None of the five named tasks in the initial replay report is
   in the frozen 40-task cohort. Do not copy their rates onto this cohort.

This weakens the case for using action MAE or a reward head as a proxy for
successful decision behavior. It does not invalidate RoboCasa action labels
for behavior-cloning research. If that narrow path is pursued, distinguish
offline imitation error from verified task success, and predeclare replay
version, controller initialization, success checks, and per-task evaluation.

## Evidence examined

- Upstream issue [robocasa/robocasa#209](https://github.com/robocasa/robocasa/issues/209)
  was opened July 2026. A contributor reported open-loop demonstration replay
  success of 96%, 94%, 94%, 70%, and 91% on `OpenDrawer`,
  `TurnOnMicroWave`, `PickPlaceCounterToStove`, `CloseBlenderLid`, and
  `CoffeeSetupMug`, respectively. The maintainer explicitly described
  open-loop replay as fragile and not expected to always succeed.
- A later 900-episode state-replay check reported 843/900 successes with the
  original checker and 900/900 after synchronizing restored fixture geometry.
  The author says the change did not modify recorded states, actions, or reward
  labels. This addresses the state-replay checker discrepancy in that sample,
  not whether recorded action playback reaches success.
- The linked fix remains in [PR #225](https://github.com/robocasa/robocasa/pull/225),
  which was still open on 2026-12-08. The PR states that `ep_meta` pins layout
  and style but not every placement; restoring recorded state after a fresh
  reset can leave Python fixture poses stale. It also says the recorded reward
  is consistent with the scene in which it was collected, while open-loop
  action replay is a separate controller/contact-determinism question.
- The five task names above have zero exact task-name overlap with the current
  selected 40-task cohort. The upstream issue cites different code/runtime
  versions and its own selected tasks, so this is a data-quality warning, not a
  prevalence estimate for the project's corpus.

## Decision for this project

- Keep the prior frozen split and its TRAIN/validation separation unchanged.
- Do not filter, relabel, or reweight the selected demonstrations based on the
  external replay reports.
- Do not call `next.reward` an independently verified success target based
  only on its shape or its final-frame pattern. The local measured pattern is
  in the [reward/done support report](R2_ROBOCASA365_REWARD_DONE_SUPPORT_AUDIT_20261208.md).
- Do not claim task-success quality from action regression or from the earlier
  small action probe. The prior future-state auxiliary loss already worsened
  action error; no new multi-head training is justified by this evidence.
- Before any new RoboCasa fit, first freeze an action-output contract and an
  executable success evaluation on group-held-out episodes. Report replay
  failures and environment/controller version explicitly. The task-wise
  validation support remains only 5–15 groups per task.

No dataset payload, validation label, model, or checkpoint was opened for this
recheck; no local or upstream process was changed and no GPU work was run.
