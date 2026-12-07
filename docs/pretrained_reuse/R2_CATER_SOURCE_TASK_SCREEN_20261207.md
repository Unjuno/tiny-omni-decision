# CATER source and task screen — 2026-12-07

## Decision

`REVIEW_NOT_ADMITTED_FOR_PATH_A_FIT`. CATER is a useful candidate for a
controlled **video temporal-reasoning diagnostic**, because it is synthetic,
fully observable, and intentionally includes compositional motion and long
occlusion. It is not a real-world video corpus and cannot by itself validate
the product's video quality, audio/video fusion, or general multimodal
Decision behavior. No data payload, labels, media, checkpoint, or model was
downloaded or opened; no training or evaluation was performed.

## Pinned source and claims

- Repository: [`rohitgirdhar/CATER`](https://github.com/rohitgirdhar/CATER/tree/13a19643f1a2fb24e931df25abd74353e4f2fdcb)
- Revision: `13a19643f1a2fb24e931df25abd74353e4f2fdcb` (`git ls-remote` HEAD at screen time).
- The pinned [README](https://github.com/rohitgirdhar/CATER/blob/13a19643f1a2fb24e931df25abd74353e4f2fdcb/README.md)
  says the benchmark is for compositional actions and temporal reasoning,
  provides a pre-generated dataset, and declares CATER Apache 2.0 licensed.
- The pinned [generation README](https://github.com/rohitgirdhar/CATER/blob/13a19643f1a2fb24e931df25abd74353e4f2fdcb/generate/README.md)
  describes four variants (`max2action`, `all_actions`, each with and without
  camera motion), separate video/scene/list archives, and `train.txt` / `val.txt`
  lists. It says the training list can be split into `train_subsetT` and
  `train_subsetV` (80/20) for hyperparameter work. Listed task families are
  atomic action presence, compositional action order, and localization.
- The pinned [project page](https://rohitgirdhar.github.io/CATER/) describes
  videos rendered from 3D objects and tasks designed to require temporal
  reasoning, including long-term occlusion. It explicitly frames CATER as a
  diagnostic tool, not a complete real-world video solution.
- The CATER README says the dataset is Apache-2.0 licensed. The underlying
  [CLEVR project page](https://cs.stanford.edu/people/jcjohns/clevr/) says
  CLEVR data is CC BY 4.0, and the [CLEVR generator license](https://github.com/facebookresearch/clevr-dataset-gen/blob/main/LICENSE)
  separately licenses the generator software under BSD. The exact rights and
  attribution notices attached to the pre-generated CATER archive and its
  rendered assets were not inspected. Treat the README declaration as a
  promising project-level signal, not a substitute for verifying the exact
  archive and included notices before acquisition or redistribution.

## Data-quality implications

Potential strengths:

- Programmatically generated scenes can provide exact task labels without
  human annotator disagreement, once the pinned scene metadata and label
  generator are checked.
- The source advertises explicit train/validation lists and a useful
  training-only validation subset.
- The task design probes temporal order and occlusion, which is relevant to
  testing whether a reused video representation preserves temporal evidence.

Limits and unresolved facts:

- The data are rendered synthetic objects and controlled scenes. A gain here
  would be evidence about this diagnostic task only, not real-world video
  understanding or product quality.
- The four variants and camera-motion versions may reuse underlying scenes.
  Their video/scene identity overlap and the exact independence unit have not
  been measured. Variant labels must not be treated as independent examples.
- The source describes classification lists rather than a supplied-options
  Decision contract. A conversion into candidate statements and probabilities
  needs a fixed, semantics-preserving mapping and tests before fitting.
- Row, video, and scene counts; class balance; archive sizes and hashes;
  within-split duplicates; and any overlap with existing project artifacts
  have not been established. No unique-group floor can yet be claimed.
- This is a video-only source and supplies no audio or sensor stream. It cannot
  test the user's multi-input complementarity proposal.

## Pinned label-generation code follow-up

The official `generate/gen_train_test.py` at the pinned source revision has
Git blob `9c3b77ee4758828f8abe3fd38304d331f438fbc3` (12,575 bytes). Its task
semantics are distinct but task coverage is not row-complete:

- `localize_dataset` labels the last position of the special `spl` object.
- `actions_or_not_dataset` emits a set of shape/action labels. When that set
  is empty, it writes an empty string.
- `get_ordering` maps event intervals to `before`, `after`, or `during`; the
  code defines partial overlap as `during`.
- The generator derives task lists separately and then drops rows whose label
  string is empty. A video missing from a task list must not be joined as a
  negative example for that task.
- The default split shuffles video entries; an alternate path uses publisher
  train/validation filename lists. Neither path verifies a canonical scene
  identity shared across task variants or camera-motion variants.

This makes CATER a possible video-only test of shared temporal features for
object-location and event-order heads. It does not test cross-modal losses or
establish real-world video quality. The exact underlying scene-unit split,
cross-variant duplication, label coverage counts, and task-asset license scope
remain unverified. In addition, metadata-only `HEAD` requests to the six
published static Box ZIP links for the `all_actions` and `max2action` videos,
scenes, and lists all returned HTTP 404 on 2026-12-07. No alternate route or
archive body was requested.

An end-to-end project/artifact exposure reconciliation was not performed in
this screen. Absence of an exposure finding here does not prove that CATER,
similar rendered scenes, source assets, or their content are absent from prior
experiments or pretrained-model exposure.

## Admission gates before any use

1. Obtain the exact archive inventory and verify hashes, source revision,
   license/NOTICE scope, and resulting storage footprint before fetching media.
2. Resolve the published archive links and exact asset provenance. Parse
   training metadata only; compute variant-aware canonical scene/video
   identities and deduplicate across camera-motion and task variants.
3. Freeze a group-disjoint train/validation split and a separately reserved
   evaluation set. Do not use publisher validation for repeated selection if
   it has already been exposed.
4. Verify label-generation code against metadata fixtures and establish a
   fixed supplied-option target mapping. Use the same candidate set and
   probability metrics across text-only, frame-only, and temporal video
   controls where applicable.
5. Keep results clearly labeled as synthetic temporal diagnostics. They do
   not replace a sufficiently independent real-world source for product
   claims.

## Resource and execution record

- Source metadata: pinned repository README, license, task list description,
  and project page only.
- Dataset download / archive inspection: no.
- Local CATER payload or labels accessed: no.
- Model, GPU, or sealed audit accessed: no.
- Local C: approximately 1.5 GiB free at the check; RTX 3080 remained occupied
  by a separate process. No compute or paid service was used.
- Disposition: do not acquire or fit yet. First resolve exact asset/license
  provenance, split/group identity, task conversion, and storage feasibility.
