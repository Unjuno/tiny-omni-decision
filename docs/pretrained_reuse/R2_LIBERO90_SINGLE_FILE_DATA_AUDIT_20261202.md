# LIBERO-90 single-file data audit — 2026-12-02

## Decision

`NOT_ADMITTED; NARROW_ACTION_AND_FUTURE_STATE_LEAD_ONLY`.

This is a one-file, metadata/numeric-array audit of a pinned `libero_90` task
archive. It is not a model evaluation and does not authorize fitting. The
verified sample is the 1,061,837,668-byte task file recorded in
[`libero90-single-file-data-audit-20261202.json`](../../manifests/pretrained_reuse/libero90-single-file-data-audit-20261202.json).
Its SHA-256 is
`a2c70d561c0a4e88528a97e8fe2d402add7e5d17a225cc7c877f883431c764ce`.

## What was inspected

- One file under the pinned `libero_90` directory; no `libero_10` files.
- HDF5 keys, attributes, array shapes/dtypes, and numeric action/state/reward/
  done arrays. RGB arrays were not decoded, shown, or used to train/evaluate a
  model.
- 50 demonstrations, 10,662 measured timesteps, matching the file's declared
  count. Demo lengths range from 179 to 322 steps (median 208).
- Each timestep has a 7D action, a 77D state, a 9D robot state, reward, done,
  and two 128x128 RGB views (`agentview_rgb`, `eye_in_hand_rgb`). Action, state,
  reward, and done sequence lengths match for all 50 demos; inspected numeric
  values are finite.
- All 50 demos have exactly one positive reward and one positive `done`, both
  on the final timestep. This is a sparse task-completion signal, not a dense
  per-frame semantic label.
- All demos share one task instruction: “close the top drawer of the cabinet
  and put the black bowl on top of it.” The task identity is present in the
  file path / BDDL path and instruction; `demo_N` is the trajectory identity.

## Data implications

This is plausible data for a narrow study of language + visual/state input to
robot action, with future-state prediction as a possible auxiliary objective.
It has no audio, speech, drawing, or supplied-option Decision labels. It cannot
test whether modality-specific output branches improve the four-modality
Decision objective.

Do not randomly split these 50 demos and call the result unseen-task
generalization: every split would contain the same instruction and task. A
group-safe split must hold out whole task files. The nominal LIBERO-90 suite
then provides at most 90 task groups, below the provisional 200-independent-
group screen; any eventual study would have to be explicitly labeled a
low-power, task-specific diagnostic.

There is also a terms/provenance discrepancy to resolve before admission. The
pinned [official LIBERO README](https://raw.githubusercontent.com/Lifelong-Robot-Learning/LIBERO/8f1084e3132a39270c3a13ebe37270a43ece2a01/README.md)
states CC BY 4.0 for the dataset, while the linked, pinned
[Hugging Face mirror card](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets/blob/f13aa24a3da8c43c7225569f28c562979fa0e35a/README.md)
declares Apache-2.0. Both are permissive licenses, but the rights statement and
attribution obligations for this exact mirror need reconciliation. The
official downloader's Box URLs returned 404 during metadata preflight, so this
sample came from the author-linked mirror.

## Follow-up gate

Before any fit, pin a complete manifest for all candidate training task files,
verify task-level group identities and label/trajectory quality across tasks,
resolve the mirror's license and attribution, and define a whole-task
train/validation split. Do not use the LIBERO-10 benchmark for iterative tuning.
No model, GPU, cloud compute, training, validation, or sealed audit was used.
