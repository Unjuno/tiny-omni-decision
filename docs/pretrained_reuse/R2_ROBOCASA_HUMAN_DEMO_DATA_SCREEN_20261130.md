# RoboCasa human-demo data screen — 2026-11-30

## Disposition

**Candidate for a narrow video + proprioception + instruction action/stage
Decision task; not admitted for fitting or product evaluation.** This is a
pinned, metadata/code-only screen. No RoboCasa archive, media, label payload,
or model was downloaded or opened. No GPU or training was used.

## Pinned source and rights

- Official repository: `robocasa/robocasa`
- Main revision observed and pinned: `e1e5355827e76b937255d252d053017e9a225bbd`
  (2026-11-28; signed merge commit).
- At this revision, the upstream README states that assets and datasets are
  CC BY 4.0; the code is separately MIT. Attribute the dataset and inspect
  any third-party asset notices before redistributing derived media or a
  packaged model. This metadata screen does not establish every object's
  provenance.
- The registry distributes task archives through Box and does not provide
  per-archive cryptographic checksums in the inspected downloader. A future
  acquisition must retain the exact pinned registry/link manifest and
  independently hash the archive and extracted files.

Pinned source evidence:

- [README at pinned revision](https://github.com/robocasa/robocasa/blob/e1e5355827e76b937255d252d053017e9a225bbd/README.md)
- [dataset registry](https://github.com/robocasa/robocasa/blob/e1e5355827e76b937255d252d053017e9a225bbd/robocasa/utils/dataset_registry.py)
- [dataset registry utilities](https://github.com/robocasa/robocasa/blob/e1e5355827e76b937255d252d053017e9a225bbd/robocasa/utils/dataset_registry_utils.py)
- [official dataset overview](https://robocasa.ai/docs/build/html/datasets/datasets_overview.html)
- [LeRobot structure and fields](https://robocasa.ai/docs/build/html/datasets/using_datasets.html)
- [subtask annotation policy](https://robocasa.ai/docs/build/html/use_cases/subtask_annotations.html)

## Data and task fit

The official overview reports 482 hours of human pretraining demonstrations
for 300 tasks and 2,500 kitchens, with 100 human demonstrations per
pretraining task. The target collection has 50 tasks, 500 human demonstrations
per task, and 10 target kitchens described as distinct from pretraining
kitchens. There are 18 atomic-seen and 16 composite-seen tasks, so a same-task,
new-scene comparison is possible in principle. These are source-level counts;
the actual selected archive counts and scene identities have not been
verified.

The pinned conversion code stores three synchronized camera views, a 12-value
action vector, task-description/task-name fields, and low-dimensional state
fields. Per-episode `ep_meta.json` is preserved alongside the LeRobot files;
the environment code uses `layout_id` and `style_id` when available. This
suggests a usable scene-group key, but completeness and consistency across the
actual pretrain/target archives are UNKNOWN until the selected manifests are
audited.

Two plausible supervision contracts are narrow and distinct:

1. **Demonstrator next-action decision:** choose among a frozen, train-derived
   set of action candidates from video, proprioception, and task instruction.
   This directly uses human action targets, but the option-generation rule,
   ambiguity, and label reliability still need a train-only audit.
2. **Subtask-stage decision:** predict the annotated stage (`navigate`, `pick`,
   `place`, etc.) from the observation and task instruction. The upstream
   annotations are generated from privileged simulator state, so this is a
   precise simulator-derived target rather than an independent human judgment.
   The publisher explicitly forbids these additional annotations for
   RoboCasa365 leaderboard training. This project is not a leaderboard entry,
   but the scope restriction and privileged-label origin must remain explicit.

Neither contract demonstrates general-world understanding. The strongest
use would be a controlled study of whether pretrained visual features plus
proprioception and language improve held-out-scene decisions over each
single-modality control. The source has no audio stream.

## Admission gates before any model fit

1. Select a task that is officially present in both `pretrain/human` and
   `target/human`; do not mix MimicGen into the first data-quality study.
2. Use the smallest complete task archive(s) after recording Box metadata,
   archive size, SHA-256, extracted file hashes, and disk requirements.
3. Parse all chosen episodes before feature extraction. Verify valid task IDs,
   timestamps, synchronized camera frames/state/action lengths, duplicate
   demonstrations, `layout_id`/`style_id` coverage, and whether any scene or
   source identity crosses the proposed split.
4. Keep complete scenes together. A valid first comparison would train only
   on selected pretraining-human scenes and evaluate on the publisher's
   distinct target-human scene set for an overlapping task. Report the actual
   number of independent scenes, not the number of frames.
5. Freeze the task target and candidate-option construction before fitting.
   If action candidates are derived from the data, derive them from training
   only and include a majority/nearest-action baseline and state-only control.
6. Predeclare video-only, proprio-only, instruction-only, joint, missing-input,
   and shuffled-input controls. Evaluate at trajectory/scene level with
   Accuracy, macro-F1, NLL, Brier, ECE, and calibration/abstention behavior.
7. Keep publisher target data out of feature normalization, checkpoint
   selection, option construction, and training. If the target set is used for
   iterative selection, it becomes exposed and cannot be called a blind audit.

The next operation is a **manifest-only preflight after choosing a task and
archive path**. It must establish the true sample/group counts, size, and split
integrity before any media decode or feature extraction. Local artifact search
on 2026-11-30 found no RoboCasa dataset directory, so there is no already
acquired archive to inspect.

## Decision

RoboCasa is currently the best screened candidate for a data-rich,
human-demonstration video + proprioception + language Path A diagnostic, but
the source is **not yet admitted**: exact archive hashes, true scene-group
coverage, selected-task counts, target observability, and an unambiguous
supplied-option contract have not been verified. Do not start training from
this screen alone.
