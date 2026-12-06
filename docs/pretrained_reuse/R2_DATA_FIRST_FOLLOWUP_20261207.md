# R2 data-first follow-up — 2026-12-07

## Decision

`NO_NEW_SOURCE_ADMITTED_FOR_FIT`. Data support remains the binding constraint;
do not add fusion branches, task losses, or model capacity to the existing small
cohorts as a substitute for independent, well-labeled data.

This follow-up adds a source-level independence clarification for Hoi! and
records how it affects the proposed shared-latent / modality-specific-loss
design. It inspected publisher and paper text only. It did not download media,
annotations, or model weights; perform training/evaluation; access a sealed
audit; or change any existing data, run, checkpoint, or worktree.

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
human-verified labels and modality-necessity controls. In parallel, retain the
RoboCasa VideoPrism result as a narrow temporal probe: its modest observed gain
and 15 validation layout/style groups do not justify another architecture run.
No new source clears admission in this follow-up, so no fit or media acquisition
is authorized by the evidence here.

The product's four-modality 95–98% aspiration remains open and unproven.
