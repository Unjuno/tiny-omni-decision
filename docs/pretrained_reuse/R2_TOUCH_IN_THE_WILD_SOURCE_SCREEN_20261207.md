# Touch in the Wild visuo-tactile source screen — 2026-12-07

## Decision

`REVIEW_NOT_ADMITTED` for training or evaluation at this time. This source has
the right *kind* of aligned signals for a narrow shared-representation study:
visual observations, tactile images, and robot demonstrations. It may support
distinct future-action and contact/state prediction heads if those labels are
confirmed in the actual schema. It is not a calibrated-option Decision corpus,
contains no audio input, and cannot support the four-modality quality claim.

Data quality remains the deciding gate. The public metadata establishes scale
and packaging, but not yet label completeness, operator-disjoint independence,
or adequate task coverage for our intended evaluation. The paper reports more
than 2,700 demonstrations over 43 tasks and 12 indoor/outdoor environments;
the dataset card describes the data as visual-tactile and locates the in-the-
wild material under location folders. It also says some MP4 paths are split
into session folders, but says these folder names only indicate collection
sessions. Neither source establishes a participant-held-out split or a
general-purpose decision target.

## Pinned metadata inventory

- Publisher dataset: `binghaohuang-robot/touch_in_the_wild-dataset`
- Revision: `b518ef66eb46c416a0e9970c9f35533bf99503b1`
- Last modified: `2026-01-21T19:18:43Z`
- Hugging Face card license field: `MIT`
- Metadata inventory: 104 files, 177 tree entries, 576,340,523,085 bytes
  (about 576.34 GB decimal / 536.6 GiB).
- The pinned file paths, sizes, Git object IDs, and publisher LFS SHA-256 OIDs
  are recorded in [`R2_TOUCH_IN_THE_WILD_PINNED_TREE_20261207.json`](R2_TOUCH_IN_THE_WILD_PINNED_TREE_20261207.json).
  The inventory JSON itself has SHA-256
  `7c4a43619e9ce065f5404e614354d29c97131dae2a1e7313bbbef323078b4425`.
- The smallest `.zarr.zip` is the lawn location at 124,048,004 bytes. Its
  associated `demos.zip` is 625,277,004 bytes. This is only a metadata-sized
  acquisition candidate; it is not evidence that the pair contains a valid
  task, complete labels, or a permissible participant split.
- C: had approximately 2.55 GiB free during this screen. No payload was
  downloaded or opened.

The license field is an assertion by the dataset publisher and is useful
evidence, but does not on its own establish rights in every embedded recording
or the scope of participant consent. The paper describes handheld data
collection and the public pages we reviewed did not document consent/privacy
terms or identify an operator-held-out split. These are unresolved, not
assumptions of either permission or prohibition. The project code/license is
not being substituted for the dataset terms.

## Suitability for the proposed multi-output experiment

The concept under test is a shared latent with separate, semantically distinct
output losses. RoboCasa already provides narrow evidence that this is
measurable: a stage-classification head plus a future gripper-transition head
improved validation accuracy and macro NLL over the stage-only variant, while
ECE worsened and group-bootstrap intervals included zero. That experiment used
one simulated kitchen task family and does not establish the result on real
visuo-tactile data. See
[`R2_ROBOCASA_STEAM_IN_MICROWAVE_FRESH_SPLIT_20261206.md`](R2_ROBOCASA_STEAM_IN_MICROWAVE_FRESH_SPLIT_20261206.md).

Touch in the Wild could provide a useful real sensor/video follow-up only if
all of the following are resolved from a pinned schema and authorized access:

1. Verify the fields, alignment, missingness, and targets for each candidate
   sample; separate observations from action-derived labels and avoid
   future-information leakage.
2. Verify session/operator/scene identities and define a group-disjoint split
   before opening evaluation examples. If participant identity is unavailable,
   report that limit and do not claim operator generalization.
3. Resolve the rights and privacy scope for video and tactile recordings.
4. Pre-register a narrow target, such as next contact/state or action-choice
   among supplied options, and retain a calibrated choice metric. A generic
   action-regression score cannot stand in for Decision quality.
5. Confirm that the chosen file subset is complete and small enough for local
   storage, feature extraction, and reproducible reruns.

If admitted, compare the same frozen features and group split with a shared
trunk and (a) one readout versus (b) distinct task heads/losses. Include
vision-only, tactile-only, fused, and shuffled/mismatched tactile controls;
report each task metric, calibration, group-level uncertainty, and whether
each input actually changes predictions. Add cross-attention only if that
controlled data result demonstrates a reason to test it. Do not infer
specialization from different head names or a lower aggregate loss.

## Work performed and limits

This was a metadata-only screen of the pinned publisher card, README, tree,
paper abstract, and project page. No archive/media/sample, pretrained weight,
or evaluation label was accessed; no model was fit or scored; no GPU was used.
No existing run, checkpoint, dataset, or worktree was changed. This screen
does not close R1/R2, admit the source, or establish the quality of the
proposed architecture.

## Sources

- [Pinned publisher README and inventory](https://huggingface.co/datasets/binghaohuang-robot/touch_in_the_wild-dataset/tree/b518ef66eb46c416a0e9970c9f35533bf99503b1)
- [Dataset card and organization](https://huggingface.co/datasets/binghaohuang-robot/touch_in_the_wild-dataset)
- [Paper abstract and project links](https://arxiv.org/abs/2507.15062)
- [Project page](https://touchinthewild.github.io/)
