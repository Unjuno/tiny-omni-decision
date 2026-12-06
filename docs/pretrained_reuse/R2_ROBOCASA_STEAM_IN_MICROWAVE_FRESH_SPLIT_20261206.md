# RoboCasa SteamInMicrowave fresh-group split audit — 2026-12-06

## Decision

Retain this as a **candidate development source** for a narrow video/state/text
temporal-decision experiment. The group-disjoint split is constructible, but
the source is not evidence for a general multimodal decision model: it is one
simulated kitchen task family, has no paired audio input, and its primary
transition target is a proxy derived from gripper action state. Do not use it
to claim broad modality quality or to justify a larger architecture by itself.

No model was trained, no video payload was opened or decoded, and no GPU was
used for this audit.

## Pinned source and local artifact

- Upstream: [`robocasa/robocasa` at `e1e5355827e76b937255d252d053017e9a225bbd`](https://github.com/robocasa/robocasa/tree/e1e5355827e76b937255d252d053017e9a225bbd)
- The pinned upstream README identifies assets and datasets as CC BY 4.0; the
  code is MIT licensed. Preserve attribution and any third-party asset notices.
- Downloaded only the `pretrain/composite/SteamInMicrowave/20250714` LeRobot
  archive, from the training split. The target/evaluation split was not
  requested or accessed.
- Archive SHA-256:
  `3cd50388e7f37a32806ac25d5b7bff1414033868db47d7bedadcfaf04edbe8f4`
- Archive size: 387,635,200 bytes.
- External artifact directory:
  `C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-steam-in-microwave-pretrain-20261206-attempt-01`
- Split manifest:
  `fresh-group-split-seed17.json` in that directory.
- The audit read metadata, parquet state/action arrays, and group identifiers;
  it did not read video bytes, decode frames, or access any sealed/target split.

## Integrity and provenance checks

The archive contains 102 episodes, 92,064 rows at 20 Hz, 17 exact instruction
strings, and 306 listed camera-video files. All 102 parquet row counts match
the episode manifest; frame indices are contiguous, timestamps are finite and
strictly increasing, and the audited action values are finite. The 306 video
files were listed only, not opened.

The source metadata maps action index 11 to `gripper_close`. For a descriptive
support check, the audit compared its sign at non-overlapping frame queries
`q` and `q+20` (a one-second horizon), excluding zero-valued endpoints. Across
all 99 layout/style groups this produced 4,548 valid query windows, 510 sign
changes, and 4,038 unchanged signs. This is only a deterministic label-support
count; it does not establish that the label is a useful or visually inferable
decision target.

## Leakage screen and fixed candidate split

Group identity is `layout_id:style_id`. The candidate archive has 99 such
groups (43 layout IDs and 45 style IDs). Comparing identity fields only with
the previous PickPlace source records found eight groups overlapping prior
training and eight overlapping prior validation. No old validation labels,
metrics, or predictions were read. All 16 overlapping groups were excluded.

The remaining 83 fresh groups contain all 17 exact instruction strings. Some
layout/style groups contain episodes with different ingredient instructions,
so independently stratifying rows by instruction would split a group. The
fixed seed-17 procedure therefore assigns whole groups: a deterministic greedy
set-cover puts every instruction in validation while retaining at least one
fresh training group for every instruction. It assigns 15 groups (17 episodes)
to validation and the remaining 68 groups to training. Cross-split group
overlap is zero.

| Split | Groups | Episodes | Query windows | Positive transitions | Unchanged |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 68 | 68 | 3,045 | 340 | 2,705 |
| Validation | 15 | 17 | 731 | 85 | 646 |

Sample-ID order hashes are recorded in the external split manifest. Since
this is a candidate development split assembled from a single source, it is
not a blind audit set and should not be repeatedly described as independent
from all prior model development without checking the full experiment ledger.

## Data-quality limits and next gate

- The source has many frames but only 83 fresh layout/style groups after the
  prior-split exclusion. Frames are not independent examples.
- All examples share one high-level task family; instruction variants mostly
  replace the food item. It tests within-family transfer, not broad reasoning.
- The same exact task instructions intentionally occur in both train and
  validation so temporal dynamics can be compared on held-out scene groups.
  This is not a prompt-held-out or language-generalization split; the
  instruction-ID baseline makes the effect visible rather than hiding it.
- The transition label comes from a low-level action channel. Before fitting,
  verify the sign convention against the upstream dataset implementation and
  manually inspect a small, predeclared set of decoded training clips only if
  the storage/GPU budget permits. Do not tune against validation by changing
  the target definition.
- The archive includes video paths and proprioception/action, plus language
  instructions, but there is no paired audio. It cannot test audio/video
  fusion, output-branch specialization across speech/drawing/motion, or
  multimodal complementarity.
- The 731 validation windows come from 15 groups. Report group-level
  uncertainty and keep every episode from a group on one side of the split.
- Before a model fit, finish the pinned checkpoint/license/runtime audit (R1),
  verify the actual visual/state feature path, and pre-register the task,
  losses, comparison baselines, and group-level metrics. If these checks fail,
  retain this as a data-screen result and continue source discovery rather than
  expanding the model.

## Annotation semantics and real-input feature smoke

The [official RoboCasa subtask documentation](https://robocasa.ai/docs/build/html/use_cases/subtask_annotations.html)
says `annotation.human.subtask_name`
marks the skill being performed at each frame; its segments are derived from
privileged simulator state and are reproducible. This supports using it as a
future-stage label for an internal representation probe, but it is not a
human-rated task-success outcome and is not an approved RoboCasa leaderboard
target. The task is defined as: given the previous 1.0 seconds of video and
proprioception ending at frame `q`, predict the `subtask_name` at `q+20` (20 Hz).
The auxiliary target is whether `action.gripper_close` changes sign between
`q` and `q+20`. Both are option-classification outputs with separate losses.

A train-only manual check of episode 0 found the first `58 -> 59` subtask label
change at frames 220/221. A contact sheet showed the robot still interacting
with the sink object around frame 240; the annotation identifies the active
next skill boundary, not completion of the entire high-level task. The sample
does not establish visual predictability or prove the annotation is erroneous.
The future endpoint is kept strictly out of the model input: the video history
ends at `q`, and state features are sampled only at those history frames.

The exact pinned VideoPrism-B implementation was run against one real,
training-only RoboCasa camera clip on CPU. At episode 0, query frame 220, the
input indices were `[200, 203, 206, 209, 211, 214, 217, 220]`; resize-short-side
and center-crop preprocessing produced `[1, 8, 288, 288, 3]`. The forward
returned finite `[1, 2048, 768]` tokens and a finite `[768]` spatially pooled
feature in 9.03 seconds including startup. The checkpoint hash and feature
hash are recorded in
`C:\CodexArtifacts\pretrained-reuse-r2-local\robocasa-videoprism-cpu-smoke-20261206-attempt-01\result.json`.
This verifies the actual frozen feature path for one input, not task quality or
full-corpus throughput.

The new extraction CLI
`scripts/extract_robocasa_frozen_videoprism_features.py` binds to the frozen
split and the pinned model/source hashes, verifies cross-split scene and media
identities, preserves temporal per-frame features `[N, 8, 768]`, stores
proprioception `[N, 8, 16]`, and writes targets for both outputs. CPU tests
cover causal frame selection, immutable group membership, sample ordering, and
future-target separation. Full feature extraction is running as a CPU-only
process in a separate attempt directory. It does not modify the RoboCasa
archive, model checkpoint, or earlier audit attempt. The extractor checks the
frozen train/validation sample order and source hashes before writing its own
cache.

## Registered shared-latent Decision comparison

To test the user's output-branch idea with targets this dataset can support,
the pre-registered CPU readout comparison has two branches from a shared
video/state latent: six-way next-subtask prediction and binary future gripper
transition prediction. Each branch has its own cross-entropy loss; the
multitask candidate sums them with equal weight. The run also records the cosine
between each loss gradient at the shared latent, so a negative value is direct
evidence of local gradient conflict on the fixed train diagnostic batch.

Fusion candidates keep the frozen VideoPrism encoder fixed and compare
VideoPrism-only and proprioception-only LSTMs, simple feature concatenation
plus LSTM, and bidirectional video-to-state/state-to-video cross-attention plus
LSTM. An instruction-ID-plus-progress model and a train class-prior predictor
measure how much the task and label distribution can solve without visual
features. Every readout uses the same validation macro-NLL selection rule;
these metrics are development evidence, not a blind audit.

An additional diagnostic extracts the annotated subtask at `q` and fits a
Laplace-smoothed train transition table to predict the label at `q+20`. This
uses a privileged annotation that a deployed model would not receive, so it is
explicitly excluded from the product-input candidates. Its purpose is to
measure how much of the validation score can be explained by label persistence
alone; the feature-based models must be interpreted against this reference.

This can test whether a distinct auxiliary movement objective changes a
shared representation for a simulated video-and-state task. It cannot test
speech, drawing, image inputs, natural-language generalization, real-world
movement, or broad multimodal decision quality because the admitted source has
no paired audio or human-rated task-success labels. A successful
cross-attention result would justify only this narrow temporal task, not the
full proposed multimodal architecture.

## Reproduction records

External audit scripts and outputs are in the artifact directory above:

- `audit_train_archive_v2.py` / `metadata-audit-v2.json`
- `build_fresh_split.py` / `fresh-group-split-seed17.json`
- `download-receipt.json`

The first split-builder attempt correctly failed when it discovered that some
groups contain multiple instructions. The final builder was changed to select
whole groups with instruction coverage; the resulting manifest asserts both
zero group overlap and train/validation support for every instruction.
