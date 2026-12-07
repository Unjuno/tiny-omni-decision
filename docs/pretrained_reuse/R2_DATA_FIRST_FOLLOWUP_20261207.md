# R2 data-first follow-up — 2026-12-07

## Decision

`NO_NEW_SOURCE_ADMITTED_FOR_FIT`. Data support remains the binding constraint;
do not add fusion branches, task losses, or model capacity to the existing small
cohorts as a substitute for independent, well-labeled data.

This follow-up adds a source-level independence clarification for Hoi! and
records how it affects the proposed shared-latent / modality-specific-loss
design. It also screens BridgeData V2 as a possible video/state/action/language
source. It did not download media, annotations, or model weights; perform
training/evaluation; access a sealed audit; or change any existing data, run,
checkpoint, or worktree.

## Hoi!: rich targets, narrow demonstrator population

The existing pinned source screen reports 3,048 sequences, 381 articulated
objects, and 38 environments under CC BY 4.0. It found 198 candidate
sensor-bearing `(environment, index)` keys, below the provisional 200-group
screen, and did not establish object identity across embodiments or a
project-controlled split. The full release is about 2,967 GiB; a matched UMI
video + telemetry sweep was estimated at about 43.6 GiB. See
[`R2_HOI_SOURCE_SCREEN_20261102.md`](R2_HOI_SOURCE_SCREEN_20261102.md).

The [CVPR 2026 paper](https://openaccess.thecvf.com/content/CVPR2026/html/Engelbracht_Hoi_-_A_Multimodal_Dataset_for_Force-Grounded_Cross-View_Articulated_Manipulation_CVPR_2026_paper.html)
adds a key group-structure fact: a team of **seven human demonstrators** performs
the interactions across the manipulation conditions. It describes recordings
primarily in one furniture-store exhibition area, with additional data in a
university lab and private apartments. Thus 381 objects and 3,048 sequences
must not be reported as 381 or 3,048 independent human sources. Object-held-out
generalization may still be testable if object identities and cross-embodiment
repeats are resolved, but person-held-out support is limited to seven clusters.
The paper text located in this screen did not establish participant consent
scope; the older source screen continues to mark that `UNKNOWN`.

Hoi! has several genuinely different target types: visual articulation
parameters, interaction-force prediction, and tactile-derived force targets.
The published challenge predicts force from RGB; it does not establish a task
that requires synchronized video and force as simultaneous inference inputs.
This makes Hoi! a possible future *narrow multi-output physical-interaction*
study, not evidence for general multimodal Decision quality or for a video +
sensor fusion benefit. Do not fit until group identities, a legal compact
subset, participant-use scope, and a group-disjoint split are all verified.

A follow-up join of publisher-listed confirmed interaction-window JSONs found
100 catalog entries, six with zero-byte payloads, and 94 nonempty files. Two
were byte-identical alternate-name copies, leaving 92 unique annotation sets.
These yielded 1,418 repeated `open`/`close` windows but only 187 observed
`(scene, index)` candidate groups; 55 labeled windows have zero recorded
duration and three lack a part index. The gripper subset has 187 groups, still below the
provisional 200-group screen. The six empty files and three unresolved
identities prevent treating 187 as complete corpus coverage. See the
[confirmed annotation audit](R2_HOI_CONFIRMED_INTERACTION_AUDIT_20261207.md)
and its external hash-pinned report. Joining the 20 scene-joint JSON files
matched 179 groups to typed articulation labels; eight remained unmatched, and
the 190 typed metadata entries do not reconcile with the publisher's 381-part
claim. No media or sensor payload was acquired.

## BridgeData V2: stronger motion-data coverage, not a current fit source

The official Berkeley page states 60,096 trajectories (50,365 teleoperated and
9,731 scripted), 24 environments, and 13 skills, with RGB/depth views, robot
state/actions, and natural-language instructions. The paper says collection
was at one institution, and the environment distribution is concentrated in
seven toy kitchens. The project page states CC BY 4.0 for the data. These facts
make it more relevant to movement and temporal prediction than the small
single-skill RoboCasa365 archives, but they do not establish independent
operator-held-out support or a calibrated supplied-option task. The source
does not provide audio.

The official TFDS release `bridge_dataset/1.0.0/dataset_info.json` was fetched
as a 17,009-byte metadata file only and SHA-256 checked as
`977f2efb2a4be1d839b0b67b9cae8f2007568a1da689ad170f1b72846dc54653`. It lists
53,192 train examples in 1,024 shards (117,084,911,456 bytes) and 6,872
validation examples in 128 shards (15,401,054,101 bytes). The TFDS total is
60,064, which is 32 below the paper's 60,096 trajectories; the reason for this
difference is unknown and must be resolved before coverage claims. The official
raw download index lists 411 GB of demonstrations plus 30 GB of scripted data.
The official TFDS catalog schema exposes `episode_metadata.file_path` and
`episode_id` but no explicit scene, operator, or collection-session ID; it also
contains language, four image views, state, actions, and reward. Thus the
published metadata alone cannot certify group independence.

For implementation context, the publicly available TFDS 1.0.0 builder at
`kpertsch/bridge_rlds_builder` commit
`f0d16c5a8384c1476aa1c274a9aef3a5f76cbada` (builder-file SHA-256
`c80f41302fcbc088058db5a3bd418f19fe4ec12c2f8dc015e991798eff047eba`) stores
the source path and episode index, then assigns files to train or validation
from `/train/out.npy` versus `/val/out.npy` paths. The code does not group or
assert operator/scene/session identity. This is a finding about that public
conversion implementation, not proof of how Berkeley created its underlying
split or that leakage necessarily occurs; without source-level identities,
group independence remains unknown.

At the current read-only storage check, C: has about 1.96 GiB free and D: about
44.4 GiB. That is below the 2 GiB C: reserve and far below the complete TFDS
shard footprint. A smaller subset may fit on D:, but the metadata does not yet
allow a justified group-disjoint sample. No BridgeData payload, annotation,
checkpoint, or model was accessed.

**Disposition:** retain as a future narrow movement/prediction candidate, not
as evidence for audio/video complementarity or the four-modality objective.
Before admission, pin and inspect the exact record schema, task/instruction
label provenance, environment/trajectory/collector identities, and train/val
group overlap. A valid task would need video/state-only and joint controls,
plus a well-defined option or action target and group-level uncertainty. Do
not treat the TFDS example count as the number of independent samples.

Primary sources: [Berkeley project page](https://rail-berkeley.github.io/bridgedata/),
[CoRL 2023 paper](https://proceedings.mlr.press/v229/walke23a/walke23a.pdf),
[official TFDS release metadata](https://rail.eecs.berkeley.edu/datasets/bridge_release/data/tfds/bridge_dataset/1.0.0/dataset_info.json),
the [official TFDS catalog schema](https://github.com/tensorflow/datasets/blob/master/docs/catalog/bridge.md),
the [pinned public TFDS conversion builder](https://github.com/kpertsch/bridge_rlds_builder/blob/f0d16c5a8384c1476aa1c274a9aef3a5f76cbada/bridge_dataset/bridge_dataset_dataset_builder.py),
and [official raw download index](https://rail.eecs.berkeley.edu/datasets/bridge_release/data/).

## What this means for the proposed architecture

Different output losses can encourage a shared representation to encode
different useful information, but only when the targets are reliable, have
adequate independent support, and correspond to a real task. Before choosing
an ensemble or cross-attention integration, a valid next source must establish:

1. Exact source revision, media and annotation terms, and use scope.
2. Independent units relevant to the intended claim (person, session, scene,
   object, site); report counts at each level, without substituting rows or
   clips for groups.
3. Label provenance, disagreement/ambiguity, and per-target/class support.
4. A frozen group-disjoint split and overlap scan before model selection.
5. A fixed target contract and matched prompt-only / each-single-input / fused
   controls, plus missing, shuffled, and stale-input controls where applicable.
6. Enough storage for the admitted subset and reproducible extraction; no
   media acquisition until metadata proves a feasible group-safe subset.

Only after these pass should Path A compare a simple shared readout to
task-specific heads or a gated/cross-attention integration on identical
examples. Auxiliary heads should first beat their own simple priors. Preserve
per-task losses, counts, and metrics; do not equate a higher branch count with
specialization or quality.

## Current action

Keep existing validation and sealed-audit material closed to new selection.
Continue metadata-first discovery for a rights-cleared task with independent
human-verified labels and modality-necessity controls. BridgeData V2 expands the
movement/task options but fails current group-identity, option-target and
storage gates; retain it for a narrow future temporal/robot-action study only.
The RoboCasa VideoPrism result remains a narrow temporal probe: its modest
observed gain and 15 validation layout/style groups do not justify another
architecture run. No new source clears admission in this follow-up, so no fit
or media acquisition is authorized by the evidence here.

The subsequent FAIR-Play split-index audit confirms clip-level partitions but
does not provide performer/session/scene identities; its cross-fold random
splits are not independent cohorts. AVMIT is a stronger label-quality lead
(three trained-rater judgments on 57,177 AV clips), but its raw Moments in Time
video access and rights scope are unresolved, source-video group independence
is unknown, and the curated test set is already published. Neither source is
admitted for fitting or model selection; see their individual pinned screens.

The product's four-modality 95–98% aspiration remains open and unproven.
