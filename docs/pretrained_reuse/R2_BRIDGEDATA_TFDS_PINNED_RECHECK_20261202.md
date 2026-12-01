# BridgeData V2 TFDS pinned recheck (2026-12-02)

## Decision

BridgeData V2 is a plausible **video + robot-state + language + action** source
for a task-specific shared-latent experiment, but the published split is
`NOT_ADMITTED_FOR_GROUPED_EVALUATION`. The current TFDS release is much smaller
than a prior ROADMAP estimate and fits the currently observed D: free space on
paper. However, the pinned raw converter confirms that trajectories from the
same dated collection attempt are randomly split between train and validation.
Episode identity and action/state schema also need reconciliation before
downloading large shards or fitting.

This source could support the user's proposed multiple-output architecture:
aligned observation sequences and action targets can supervise separate action
and future-state branches. It cannot test audio, speech, drawing, or a calibrated
supplied-option Decision, and the terminal demonstration reward is not
independent task success.

## Pinned sources and metadata

- Official project page: <https://rail-berkeley.github.io/bridgedata/>; it reports
  60,096 trajectories, 24 environments, 13 skills, per-trajectory language, and
  CC BY 4.0 data terms. It also states that camera availability varies
  substantially across collection.
- Official policy/training code:
  <https://github.com/rail-berkeley/bridge_data_v2> at
  `bc60a35b701a12021c8c95e9d8601274d3acd928` (MIT applies to code).
- TFDS metadata release: `bridge_dataset/1.0.0`, official index
  <https://rail.eecs.berkeley.edu/datasets/bridge_release/data/tfds/bridge_dataset/1.0.0/>.
- Builder inspected at
  <https://github.com/kpertsch/bridge_rlds_builder/blob/f0d16c5a8384c1476aa1c274a9aef3a5f76cbada/bridge_dataset/bridge_dataset_dataset_builder.py>
  (builder code commit `f0d16c5a8384c1476aa1c274a9aef3a5f76cbada`; MIT code
  license). This is the TFDS builder source, not the dataset license.
- Official raw converter inspected at
  <https://github.com/rail-berkeley/bridge_data_v2/blob/bc60a35b701a12021c8c95e9d8601274d3acd928/data_processing/bridgedata_raw_to_numpy.py>
  (SHA-256 `66b0320a8de7e2b1ee6121f6dd4e92438d50134bd2e3c9d070190c67d2610079`).
- `dataset_info.json` SHA-256:
  `977f2efb2a4be1d839b0b67b9cae8f2007568a1da689ad170f1b72846dc54653`.
- `features.json` SHA-256:
  `b1b139dc3d48bc71b1f01552f6ad267fc35527cb756dbea4b089a44d6d128c4f`.
- Local metadata-only audit directory:
  `D:\CodexArtifacts\pretrained-reuse-r2-local\bridgedata-v2-source-metadata-audit-20261202-attempt-01\`.

The TFDS metadata enumerates 53,192 train and 6,872 validation trajectories
(60,064 total; 1,024 and 128 shards respectively), totaling 132,485,965,557
bytes (123.4 GiB). This is 32 fewer than the project page's 60,096 headline;
the reason is unknown. At the audit time D: reported 231,606,145,024 bytes
free. No TFRecord, image, annotation payload, or checkpoint was downloaded.

## Integrity and target findings

1. **Composite episode identity is required.** The builder sets `episode_id`
   from an index `k` inside each `file_path` and yields the key
   `episode_path + str(k)`. The schema itself describes `episode_id` as the ID
   “in file_path.” A public issue reports that `episode_id` alone is not unique.
   Any audit/split key must use a normalized `(file_path, episode_id)` pair;
   episode ID alone is unsafe.
2. **The published conversion split leaks collection-attempt groups across
   train and validation.** The raw converter's `process_dc` enumerates
   trajectories under one dated collection-attempt directory, shuffles that
   list, takes `int(num_traj * train_ratio)` for train, and sends the rest to
   validation. It then writes both subsets to `train/out.npy` and `val/out.npy`
   under the same dated folder. The TFDS builder preserves those two file paths.
   Therefore file paths are disjoint, but the parent collection-attempt group
   appears on both sides by construction for each nonempty converted attempt.
   This split cannot be used as a session-disjoint validation. Rebuild the split
   by normalized parent collection-attempt identity from source trajectories,
   or conservatively discard overlapping parent groups. No media hashes were
   checked, so scene and near-duplicate overlap remain unknown.
3. **Action/state schema descriptions conflict with the declared tensors.**
   TFDS declares action and state vectors of shape `(7,)`, while their
   descriptions list 7 + 2 + 1 = 10 scalar components. The exact meaning and
   mapping of those seven values must be reconciled against the raw source
   schema before target extraction; do not silently expand or truncate.
4. **Reward is not a success label.** The builder sets reward to 1 on the final
   demonstration step. It marks the end of a demonstration and does not
   independently adjudicate whether an arbitrary candidate action succeeds.
5. **Supervision is narrow but multi-output capable.** Per-step RGB, robot
   state, action, and language are aligned. A valid future-state/action
   experiment is structurally possible. Audio and human labels for action
   quality or counterfactual options are absent. Four camera slots exist, but
   the official project page says most episodes do not have all four views.

Public primary-source corroboration includes [issue #47 on episode ID
uniqueness](https://github.com/rail-berkeley/bridge_data_v2/issues/47), [the
project's dataset description and license](https://rail-berkeley.github.io/bridgedata/),
the [pinned TFDS builder](https://github.com/kpertsch/bridge_rlds_builder/blob/f0d16c5a8384c1476aa1c274a9aef3a5f76cbada/bridge_dataset/bridge_dataset_dataset_builder.py),
and the [pinned official raw converter](https://github.com/rail-berkeley/bridge_data_v2/blob/bc60a35b701a12021c8c95e9d8601274d3acd928/data_processing/bridgedata_raw_to_numpy.py).

## Relationship to the requested shared-output architecture

The nearest completed test already exists in this repository. In the pinned
RoboCasa expanded study, one shared cross-attention representation fed separate
action, future-state, simulator-stage, and next-frame-feature losses. The
cross-attention multi-output action normalized MAE was 0.3249 versus 0.3189 for
the matched action-only control; its learned next-frame feature prediction
(MSE 0.6125) lost to simple persistence (0.3673) on three of four tasks. A
fixed 50:50 ensemble of two saved multi-output readouts improved continuous
validation point metrics, but it used the same already-selected validation
set and did not yield one unified calibrated Decision model. See
[`R2_ROBOCASA_EXPANDED_MULTIOUTPUT_RESULTS_20261201.md`](R2_ROBOCASA_EXPANDED_MULTIOUTPUT_RESULTS_20261201.md),
[`R2_ROBOCASA_SAVED_PREDICTION_ENSEMBLE_20261130.md`](R2_ROBOCASA_SAVED_PREDICTION_ENSEMBLE_20261130.md),
and [`R2_ROBOCASA_MULTITASK_GRADIENT_DIAGNOSTIC_20261201.md`](R2_ROBOCASA_MULTITASK_GRADIENT_DIAGNOSTIC_20261201.md).

Thus the architecture proposal has been tested at the readout level: distinct
output losses do reach a shared cross-attention latent, but they have not
consistently improved the primary action metric, and the auxiliary video target
was weaker than persistence. This is not evidence against all shared-output
models. It means the next useful comparison needs better verified targets and
grouped data before adding PCGrad, more branches, recurrent layers, or a larger
ensemble. Keep a small shared latent and task-specific heads as the baseline;
consider loss-balancing only after a new clean cohort shows a repeatable
trade-off.

## Gate and next action

Status: `NOT_ADMITTED_FOR_GROUPED_EVALUATION`; metadata and source code only,
no fit, no GPU, no paid compute.

Before any acquisition beyond small metadata/schema probes:

- establish the normalization and uniqueness contract for `file_path` and
  `(file_path, episode_id)`;
- reconstruct a new split grouped by the dated collection-attempt parent;
- audit duplicate/near-duplicate video identity after obtaining an approved
  bounded cohort;
- reconcile declared state/action shapes against the raw-source schema;
- predeclare a task that measures action or option quality, rather than using
  terminal demonstration reward as success;
- preserve source/license attribution and exact TFDS file generations/hashes.

Do not use the published validation for checkpoint selection, do not download
the 123.4 GiB TFDS payload, and do not start another model fit until these gates
are met. Do not interpret the existing RoboCasa result as general multimodal
quality.
