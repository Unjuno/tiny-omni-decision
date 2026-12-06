# HapTile vision–tactile–language–action source screen — 2026-12-07

## Decision

`PROMISING_NARROW_CANDIDATE_PENDING_GROUP_AND_PRIVACY_GATES`; not yet admitted
for fitting. This is a much closer data match to the proposed heterogeneous
loss experiment than the single-task synthetic PhysicalAI augmented set:
video, tactile images and derived tactile motion, robot state, language
instructions, haptic feedback, and demonstrated actions are aligned by
trajectory. However, this is a physical manipulation dataset, not a general
four-modality Decision benchmark. It has no audio recording stream and does
not define calibrated option probabilities. Action, next-state, and haptic
targets could support a narrow shared-representation experiment, but such a
result would not validate the product Decision interface or text/image/audio/
video quality targets.

Do not download or train yet. The publisher's metadata permits an exact source
pin, but several gates still require resolving: (1) the paper reports 1,726
demonstrations while the secondary Voxel51 conversion reports 1,699; (2) the
paper reports nine human operators but the published episode-level split is
not operator-disjoint and the archive metadata has not been inspected to see
whether operator IDs are available; (3) the paper and publisher card do not
state participant consent/privacy scope; (4) the dataset's single lab scene
limits deployment generalization; and (5) the compressed release is too large
for the current C: free-space budget. These unknowns must not be filled by
assuming the episode split is group-independent.

## Pinned publisher inventory (metadata only)

- Publisher dataset: `HapTile2026/HapTile`
- Hugging Face revision: `54887384f1fe9e93b799e104194a582f9d8840b8`
- Revision last modified: `2026-06-18T17:54:32Z`
- Publisher card license field: `cc-by-4.0`
- Files: 40 total, including 38 task archives, `README.md` (27 bytes), and
  `.gitattributes`; compressed task archives total 16,001,478,139 bytes
  (about 14.90 GiB). The README contains no substantive dataset description;
  the Hugging Face viewer fails to parse its HDF5 archives as tabular splits.
- Pinned file sizes and LFS SHA-256 OIDs are recorded in
  [`R2_HAPTILE_PINNED_TREE_20261207.json`](R2_HAPTILE_PINNED_TREE_20261207.json),
  SHA-256 `81c157532b396fac5f5db16bb26684c18735e7f837e5d35bcc846ebaa5c1e42a`.

## Evidence and limits

The paper reports 1,726 demonstrations across 38 tasks, nine human operators,
nine manipulation skills, and 750.33 minutes recorded at 15 Hz. Each trajectory
contains aligned language instruction, third-person and wrist RGB, bilateral
visual-tactile observations, robot state, haptic feedback, and 7D end-effector
delta actions. It says demonstrations per task range from 30 to 60, and each
task includes two language-specified target states. The paper describes an
episode-level split to prevent temporal leakage, but does not establish that
operators or task instances are isolated across splits. Collection took place
in one lab scene, with randomized object poses and one or two clutter objects.

The paper's small policy ablation reports that tactile input helps some
contact-rich tasks and hurts others. For example, its π0 peg-insertion success
is reported as 0% with vision-only and 90% with vision plus raw tactile, while
some other tactile conditions regress. The policy evaluation uses only ten
demonstrations per task, so those percentages are noisy and are source context,
not evidence that a compact Decision model will reach high accuracy.

The original publisher card has a CC BY 4.0 metadata field. The paper names
nine human operators, but searches of the paper text did not find an ethics,
consent, or privacy statement. This is an unresolved review item, not evidence
that permission was absent or granted. The archive streams have not been
opened, and human identifiers, faces, voices, or operator IDs have not been
inspected.

### Official preprocessing-code split audit

The author's public code repository was inspected at commit
`ed7c6b28e29fddbf2d40d0f935e5e8a868a5570d` (the repository labels its software
MIT; this is not the dataset license). In
[`workflow/split_data.py`](https://github.com/Sheagu/Haptile/blob/ed7c6b28e29fddbf2d40d0f935e5e8a868a5570d/workflow/split_data.py),
`get_train_test_paths` shuffles trajectory paths with a seed and places all but
the last trajectory in train and the last one in test. The task-level helper
does not read or group by operator, person, session, or scene identity. The
separate
[`workflow/create_eval.py`](https://github.com/Sheagu/Haptile/blob/ed7c6b28e29fddbf2d40d0f935e5e8a868a5570d/workflow/create_eval.py)
randomly moves a fixed number of trajectories from a directory after checking
only that the directory has at least 100 entries. Neither inspected function
establishes operator-held-out evaluation. Thus the paper's episode-level split
prevents frames from one episode being separated, but its source code does not
establish independence across the nine operators. Do not reuse its split as
evidence of operator-generalization.

At the pinned code revision, GitHub blob IDs are `e945359fcd4670e377ffca4b346d6ade121462be`
for `workflow/split_data.py` and `e5105d364b96bd95855cc6dc95d82c43b0018da3`
for `workflow/create_eval.py`.

The code README also warns against committing private robot logs and raw
participant data. This reinforces retaining the consent/privacy question as
open; it does not establish whether the public dataset release itself is
authorized for this project's use.

The third-party Voxel51 conversion reports 1,699 episodes, 38 tasks, 664,045
frames, and 6.32 GB. The publisher paper's 1,726 demonstrations differ by 27.
The conversion is not a substitute for the pinned publisher inventory; exact
episode counts and transformation losses need reconciliation before any split
or example accounting.

At this screen, C: had 2.56 GiB free, less than the compressed publisher
release alone. No media archive, model, annotation, or sealed audit was
downloaded or opened. No GPU, fit, or evaluation was run, and no existing
artifact or run was changed.

## How it could test the proposed architecture

If identity, privacy, and storage gates clear, a narrow experiment could use
the same trajectories to compare a frozen-feature shared action readout with
separate, explicitly defined action and next-state heads, optionally adding a
haptic/contact target only where the source label is verified. The primary
comparison must hold encoder, data, split, optimizer budget, and action target
fixed. Report each head's own held-out metric and gradient conflict; a lower
aggregate loss alone does not prove branch specialization. Include vision-only,
state-only, tactile-only, and fused controls, plus shuffled/stale sensor
controls. Split by operator if stable IDs exist; otherwise use an explicitly
limited episode/task-group claim and keep operator generalization unknown.

This can be a sensor-augmented temporal Path A probe. It cannot replace the
required calibrated Decision evaluation or count as audio coverage. Keep its
result separate from the four-modality product score.

## Sources

- [Pinned publisher dataset revision and file inventory](https://huggingface.co/datasets/HapTile2026/HapTile/tree/54887384f1fe9e93b799e104194a582f9d8840b8)
- [HapTile paper, arXiv:2606.04825](https://arxiv.org/abs/2606.04825)
- [Publisher project page and data schema](https://haptile-dataset.github.io/)
- [Voxel51 conversion card (secondary count only)](https://docs.voxel51.com/dataset_zoo/datasets_hf/haptile.html)
