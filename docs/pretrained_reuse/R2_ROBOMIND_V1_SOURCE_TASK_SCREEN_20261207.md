# RoboMIND 1.x source/task screen — 2026-12-07

## Disposition

**`PROMISING_ROBOTICS_DATA_NOT_ADMITTED_FOR_PATH_A_FIT`.** RoboMIND 1.x is a
large real-robot resource with synchronized camera and proprioceptive streams,
task descriptions, and reported failure demonstrations. It may support a
narrow physical-action Decision study, but public evidence does not yet
establish a project-compatible supplied-option target, independent group
counts/splits, or an affordable local subset. The Hugging Face dataset is
access-gated and requires agreeing to share account information. No access
terms were accepted and no account information was submitted.

This source has no audio, so it cannot answer the project's audio/video fusion
question or serve as evidence for the full four-modality objective. It remains
a data lead, not an admitted corpus or quality result.

## Pinned public metadata and declared terms

- Official dataset card: [x-humanoid-robomind/RoboMIND](https://huggingface.co/datasets/x-humanoid-robomind/RoboMIND).
- Hub revision observed 2026-12-07: `e7ffe31d1fe983a42c3d7b79d192f554fc05b86e`.
- Pinned README SHA-256: `84f510133a9b3ba372a41e45dcca9637a7a1e17c1e7c0df1e2c2e80361376c271`.
- Hub metadata declares `apache-2.0`, size category `n>1T`, and gate `auto`.
  The page requires a logged-in user to agree to share Hugging Face account
  information before file access. This screen did not accept that condition.
- The public repository card lists task/embodiment descriptions and directory
  examples. The actual gated file list, HDF5 payloads, annotations, and their
  component-level rights were not opened. The publisher's RSS paper is under
  CC BY-NC-ND for the article; that article license is not treated as the
  dataset license. Reuse of the public code utilities is not assumed.

## Data quality and scope

The publisher describes 107k trajectories across 479 tasks and 96 object
classes, with four robot embodiments, multi-view RGB, robot state/action data,
and language. The paper says its collection includes 30,035 simulated
trajectories, while the current Hub card calls its 107k trajectories
real-world and lists per-embodiment counts summing to 107,877. These appear to
refer to different release/version accounting, but the relationship has not
been reconciled. Do not use the headline count as an audited count of unique
real-world episodes.

The Hub page shows a train/validation directory example for one task only; it
does not publish audited split totals or map trajectories to independent
operator, collection-session, room, or object groups. The 479 task names are
not 479 independent groups. The number of usable groups and cross-split group
overlap are **UNKNOWN** until a permitted metadata audit can establish them.

The project page reports detailed language descriptions for 10,000 successful
trajectories, initially proposed by Gemini and manually revised. It does not
report reviewer counts or inter-rater reliability. The paper reports about
5,000 failure demonstrations with causes, but exact cause support and
annotation provenance were not audited. The card also records practical
heterogeneity: 675 Franka three-camera trajectories lack the front view,
simulation camera/state cadence is about 1:4, depth is temporarily absent in
simulation, and image channel order differs by embodiment. These need to be
accounted for before constructing any task.

There is no confirmed fixed Decision target. Possible policy-learning labels
or task names do not automatically form a calibrated supplied-option task.
Deriving distractor options from task names would risk measuring a shortcut
rather than a meaningful decision. A future candidate would need a
predeclared, source-supported target (for example, an audited failure-cause
decision only if label provenance and coverage pass), along with prompt-only,
video-only, state-only, and joint controls. No such task is admitted here.

## Feasibility and acquisition boundary

The Hub reports more than 1 TB total. The current read-only storage check on
2026-12-07 found about 1.83 GiB free on C: and 40.77 GiB on D:, so the full
release does not fit. A future compact subset would need to be selected by
metadata only after independent group IDs, label support, exact stream
availability, and split overlap are verified. Do not fetch the archive or
attempt to bypass the access gate to find such a subset.

| Gate | Evidence now available | Result |
|---|---|---|
| Declared data license | Hub card declares Apache-2.0; gated files/components not reviewed | Open pending scope audit after authorized access |
| Product modalities | Video, robot state/action, task language; no audio | Narrow candidate only |
| Label provenance | 10k language descriptions reportedly Gemini-proposed then manually revised; no reliability statistics | Open |
| Independent group support | 107k headline episodes and 479 tasks; operator/session/site IDs and exact splits not public in the inspected card | UNKNOWN / fail closed |
| Option-based Decision target | No validated supplied-option label contract | Open |
| Modality necessity | No paired unimodal-vs-joint evaluation on an admitted Decision task | Open |
| Local storage | >1 TB stated versus about 42.6 GiB free on C: and D: combined | Full acquisition infeasible; subset not yet justified |

## Access and integrity record

- Metadata-only Hub API and public card inspected at the revision above.
- No Hugging Face account information submitted; no access condition accepted.
- No repository payload, trajectory file, video, annotation, model weight, or
  source archive downloaded or opened.
- No new split, feature cache, model run, or evaluation created.
- No existing branch, worktree, PR, dataset, corpus, checkpoint, or result was
  modified. No GPU or paid compute was used.

## Next gate

Do not request or accept the gated content yet. First select a concrete
robot-action decision task that is useful to the product and can be scored
without generating arbitrary distractors. If it survives that screen, obtain
explicit user approval before any account-information sharing, then perform a
read-only pinned metadata audit of exact split/group IDs, task/label support,
stream coverage, and compact-subset size. Keep this candidate separate from
the audio/video fusion objective and do not promote any result to general
multimodal quality.

## Primary references

- [Pinned Hub card](https://huggingface.co/datasets/x-humanoid-robomind/RoboMIND/tree/e7ffe31d1fe983a42c3d7b79d192f554fc05b86e)
- [Official RoboMIND project page](https://x-humanoid-robomind.github.io/)
- [RSS 2025 paper](https://www.roboticsproceedings.org/rss21/p152.pdf)
- [Hub API metadata](https://huggingface.co/api/datasets/x-humanoid-robomind/RoboMIND)
