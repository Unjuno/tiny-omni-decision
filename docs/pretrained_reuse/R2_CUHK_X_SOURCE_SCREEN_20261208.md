# CUHK-X source/task screen — 2026-12-08

## Decision

`NOT_ADMITTED_FOR_PRODUCT_FITTING`. CUHK-X is technically relevant to the
shared-latent, multiple-output idea: its public project describes synchronized
video, depth, IR, thermal, IMU, mmWave radar, and skeleton, with action
recognition, activity understanding, and sequential next-action tasks. The
publisher states that dataset files are supplied separately under a Data Use
Agreement, for non-commercial research, and are not redistributable. CC BY 4.0
is stated for derived annotations/splits only; it does not grant rights to the
underlying data. The reported 30 participants are also below the repository's
provisional 200 independent-group validation floor. No access request or DUA
acceptance was made, and no dataset payload was accessed.

## Pinned public evidence

- Official project repository: <https://github.com/openaiotlab/CUHK-X>.
- Repository HEAD observed on 2026-12-08: `UNKNOWN` (the public page was read,
  but no Git object was fetched or pinned in this screen).
- The repository describes 64,267 annotated samples, 30 participants, two
  indoor environments, and seven synchronized modalities. It lists both
  single-action and sequential data, with separate HAR, HAU, and next-action
  reasoning benchmarks.
- The repository explicitly states: dataset files are distributed under a
  DUA; use is for non-commercial research; data are not redistributable; only
  derived annotations/splits are CC BY 4.0.

## Relevance to the proposed architecture

The benchmark is a useful research template for sharing a temporal
representation while applying distinct action, sequence-order, and
next-action losses. It does not establish that those losses improve a
product Decision model, and the published labels/benchmarks are not by
themselves calibrated probabilities over supplied options. A future
multi-output experiment must use aligned examples, preserve subject/scene
groups across splits, report each task separately, and test whether each
output is causally sensitive to its intended input modalities.

This architecture is not wholly untested in the repository. The frozen
RoboCasa pilot compared bidirectional video/state cross-attention plus an
LSTM with and without a separate future-gripper loss. On 15 validation groups,
the multi-loss variant had +2.49 percentage points accuracy and lower macro
NLL than the single-loss variant, but its 95% group-bootstrap interval for the
accuracy difference was [-0.73,+6.24] points and ECE worsened from 0.024 to
0.070. A later RoboCasa365 probe found the future-state auxiliary loss
slightly worse for action error. These are narrow robot-simulation results,
not evidence for broad multimodal Decision quality. The recurrent
output-to-input feedback loop in the proposal remains untested. See the
[pilot report](R2_ROBOCASA_STEAM_IN_MICROWAVE_FRESH_SPLIT_20261206.md) and
[RoboCasa365 probe](R2_ROBOCASA365_PATHA_ACTION_PROBE_20261208.md).

This source cannot be used for product-directed fitting under its stated
terms. The 30-participant count also does not meet the current provisional
validation-group floor. No model, code checkout, labels, media, sensor payload,
or GPU was accessed. No claim about model quality is made.

## Reconsideration gate

Reconsider only if the governing data terms explicitly authorize the intended
use, sufficient independent groups and a valid group split are available, and
a pre-registered Decision task with calibrated probability targets is defined.

## Evidence

- [Official CUHK-X repository and license statement](https://github.com/openaiotlab/CUHK-X)
